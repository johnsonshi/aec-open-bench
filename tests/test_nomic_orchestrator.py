"""Comprehensive unit tests for Nomic AEC-Bench, Counterfactual Audit, and Queue Orchestrator."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import subprocess
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest import mock

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - legacy PyMuPDF fallback
    import fitz  # type: ignore[no-redef]
import orjson
from PIL import Image

from evals.common import InfrastructureError
import evals.nomic_aec as nomic_aec_mod
from evals.nomic_aec import (
    NET_ISOLATION_FALLBACK,
    TOOL_TAXONOMY,
    AgentConfig,
    NomicStirrupAgent,
    TrialSandbox,
    aggregate_nomic_results,
    audit_verifier_script,
    build_layer_c_trajectory,
    build_stratified_manifest,
    classify_tool_call,
    default_require_net_isolation,
    prefetch_manifest_pdfs,
    run_nomic_benchmark,
    run_post_agent_verifier,
    validate_output_jsonl_schema,
)
from evals.nomic_counterfactual import (
    build_clean_sheet_twins,
    build_fresh_defect_suite,
    classify_clean_trial,
    ensure_counterfactual_suites_ready,
    extract_verified_clean_page,
    inject_pdf_defect,
    run_counterfactual_suite,
    wilson_ci,
)
from evals.orchestrator import (
    OrchestratorConfig,
    OrchestratorHooks,
    _default_run_qualification,
    build_benchmark_step_argv,
    ensure_nvme_free_space,
    parse_qualification_report,
    run_queue,
)
from recipes.loader import ModelRecipe, SamplingConfig, load_recipe

REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_nomic_aec_bench_root() -> Path | None:
    """Locate cloned `nomic-ai/aec-bench` repository without hardcoded user paths."""
    env_override = os.environ.get("NOMIC_AEC_BENCH_ROOT")
    if env_override and (Path(env_override) / "tasks").is_dir():
        return Path(env_override)
    for base in (Path.cwd(), REPO_ROOT):
        cand = base / "research_repos" / "aec" / "aec-bench"
        if (cand / "tasks").is_dir():
            return cand
    chats_root = Path.home() / ".copilot" / "chats"
    if chats_root.is_dir():
        for match in sorted(chats_root.glob("*/*/research_repos/aec/aec-bench")):
            if (match / "tasks").is_dir():
                return match
    return None


def _make_sample_drawing_pdf(path: Path, pages: list[list[tuple[float, float, str]]]) -> Path:
    """Create a realistic architectural vector/text PDF with PyMuPDF for offline testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for page_items in pages:
        page = doc.new_page(width=612, height=792)
        # Draw a crisp title block border so rendered PNG has realistic visual contrast
        page.draw_rect(fitz.Rect(24, 24, 588, 768), color=(0, 0, 0), width=1.5)
        page.draw_line(fitz.Point(24, 700), fitz.Point(588, 700), color=(0, 0, 0), width=1.0)
        for x, y, text in page_items:
            page.insert_text(fitz.Point(x, y), text, fontsize=11, fontname="helv", color=(0, 0, 0))
    doc.save(path)
    doc.close()
    return path


class _ScriptedMockVLLMServer:
    """Local OpenAI-compatible mock vLLM HTTP server serving scripted tool-calling turns."""

    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._turn_counts: dict[str, int] = {}

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    body = json.dumps({"object": "list", "data": [{"id": "mock-vlm"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8"))
                with outer._lock:
                    outer.requests.append(payload)
                    # Key conversation by initial user prompt + seed; reset step on fresh [system, user]
                    msgs = payload.get("messages", [])
                    user_msg = ""
                    for m in msgs:
                        if m.get("role") == "user":
                            user_msg = str(m.get("content", ""))[:120]
                            break
                    key = f"{payload.get('seed', 0)}::{user_msg}"
                    if len(msgs) == 2:
                        step = 0
                        outer._turn_counts[key] = 1
                    else:
                        step = outer._turn_counts.get(key, 0)
                        outer._turn_counts[key] = step + 1
                resp_out = outer._responder(payload, step)
                if isinstance(resp_out, tuple) and len(resp_out) == 2:
                    status_code, resp_body = resp_out
                else:
                    status_code, resp_body = 200, resp_out
                encoded = json.dumps(resp_body).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_ScriptedMockVLLMServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


class _ScratchTestCase(unittest.TestCase):
    """Base test case using a project-local scratch directory (never writes to /tmp)."""

    def setUp(self) -> None:
        base = REPO_ROOT / ".test_scratch_nomic"
        base.mkdir(parents=True, exist_ok=True)
        self.scratch_dir = base / self._testMethodName
        if self.scratch_dir.exists():
            shutil.rmtree(self.scratch_dir)
        self.scratch_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.scratch_dir.exists():
            shutil.rmtree(self.scratch_dir, ignore_errors=True)
        base = REPO_ROOT / ".test_scratch_nomic"
        if base.exists() and not any(base.iterdir()):
            base.rmdir()


# ---------------------------------------------------------------------------
# 1. Manifest Builder & 16 Broken Verifiers Audit Tests
# ---------------------------------------------------------------------------


class TestNomicManifestAndAudit(_ScratchTestCase):
    def test_audit_verifier_detects_single_keyword_ge2_bug(self) -> None:
        broken_sh = self.scratch_dir / "broken_test.sh"
        broken_sh.write_text(
            '#!/bin/bash\n'
            'if python3 -c "\n'
            'keywords = [\\"a803\\"]\n'
            'matches = sum(1 for kw in keywords if kw in content)\n'
            'if matches >= 2: exit(0)\n'
            '"; then FOUND=1; fi\n',
            encoding="utf-8",
        )
        is_broken, reason = audit_verifier_script(broken_sh)
        self.assertTrue(is_broken)
        self.assertIsNotNone(reason)
        self.assertIn("impossible_keyword_threshold", reason or "")

        valid_sh = self.scratch_dir / "valid_test.sh"
        valid_sh.write_text(
            '#!/bin/bash\n'
            'if echo "$CONTENT" | grep -qi "S101"; then FOUND=1; fi\n',
            encoding="utf-8",
        )
        is_broken_ok, reason_ok = audit_verifier_script(valid_sh)
        self.assertFalse(is_broken_ok)
        self.assertIsNone(reason_ok)

    def test_build_stratified_manifest_on_real_nomic_repo(self) -> None:
        aec_root = _find_nomic_aec_bench_root()
        if aec_root is None:
            self.skipTest("Cloned nomic-ai/aec-bench repository not found in environment")

        out1 = self.scratch_dir / "manifest_1.json"
        out2 = self.scratch_dir / "manifest_2.json"
        m1 = build_stratified_manifest(aec_root, output_path=out1, per_family=5, seed="2026-11-29")
        m2 = build_stratified_manifest(aec_root, output_path=out2, per_family=5, seed="2026-11-29")

        self.assertEqual(m1["total_upstream_tasks"], 196)
        self.assertEqual(m1["total_excluded_broken_verifiers"], 16)
        self.assertEqual(len(m1["excluded_broken_verifiers"]), 16)
        self.assertEqual(m1["total_eligible_tasks"], 180)
        self.assertEqual(m1["num_families"], 9)
        self.assertEqual(m1["total_selected_tasks"], 45)

        # Every excluded task must be from cross-reference-tracing
        excluded_ids = {e["task_id"] for e in m1["excluded_broken_verifiers"]}
        for entry in m1["excluded_broken_verifiers"]:
            self.assertEqual(entry["family_key"], "intradrawing/cross-reference-tracing")
            self.assertIn("impossible_keyword_threshold", entry["reason"])

        # Eligible stratum sizes sum to 180, with exactly 8 eligible cross-reference-tracing tasks
        self.assertEqual(sum(m1["stratum_sizes"].values()), 180)
        self.assertEqual(m1["stratum_sizes"]["intradrawing/cross-reference-tracing"], 8)
        self.assertAlmostEqual(sum(m1["stratum_weights"].values()), 1.0, places=9)

        # Selected tasks: exactly 5 per each of the 9 families, zero broken tasks selected
        by_fam: dict[str, int] = {}
        for t in m1["selected_tasks"]:
            self.assertNotIn(t["task_id"], excluded_ids)
            by_fam[t["family_key"]] = by_fam.get(t["family_key"], 0) + 1
        self.assertEqual(len(by_fam), 9)
        self.assertTrue(all(cnt == 5 for cnt in by_fam.values()))

        # All detail-technical-review tasks flagged for /workspace/sheet.pdf symlink
        dtr_tasks = [
            t for t in m1["selected_tasks"] if t["family_key"] == "intrasheet/detail-technical-review"
        ]
        self.assertEqual(len(dtr_tasks), 5)
        self.assertTrue(all(t["needs_sheet_symlink"] for t in dtr_tasks))

        # Deterministic across runs
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])
        self.assertEqual(
            [t["task_id"] for t in m1["selected_tasks"]],
            [t["task_id"] for t in m2["selected_tasks"]],
        )

    def test_prefetch_manifest_pdfs_with_retries_and_sha256(self) -> None:
        pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n"
        attempts = {"count": 0}

        class _PDFHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                attempts["count"] += 1
                if attempts["count"] == 1:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(len(pdf_bytes)))
                self.end_headers()
                self.wfile.write(pdf_bytes)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _PDFHandler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/drawing.pdf"
            manifest = {
                "selected_tasks": [
                    {
                        "task_id": "sample-task-1",
                        "files": [{"key": url, "dest": "sheet.pdf"}],
                    }
                ]
            }
            data_dir = self.scratch_dir / "data"
            r1 = prefetch_manifest_pdfs(manifest, data_dir, max_retries=3)
            self.assertEqual(r1["downloaded_count"], 1)
            self.assertGreaterEqual(attempts["count"], 2)
            target = data_dir / "nomic_pdfs" / "sample-task-1" / "sheet.pdf"
            self.assertTrue(target.is_file())
            self.assertEqual(target.read_bytes(), pdf_bytes)

            # Second call hits cache with zero downloads
            r2 = prefetch_manifest_pdfs(manifest, data_dir, max_retries=3)
            self.assertEqual(r2["downloaded_count"], 0)
            self.assertEqual(r2["cached_count"], 1)
        finally:
            httpd.shutdown()
            httpd.server_close()


# ---------------------------------------------------------------------------
# 2. Stirrup Agent, Sandbox Isolation, Schema Validation & Taxonomy Tests
# ---------------------------------------------------------------------------


class TestNomicStirrupSandboxAndAgent(_ScratchTestCase):
    def test_sandbox_isolation_permissions_symlink_traversal_and_stripped_env(self) -> None:
        src_pdf = _make_sample_drawing_pdf(
            self.scratch_dir / "src_detail.pdf",
            [[(72, 120, "DETAIL 3/A501 ROOF DRAIN")]],
        )
        gt_src = self.scratch_dir / "gt.json"
        gt_src.write_text('{"secret": "gt-only"}', encoding="utf-8")
        test_src = self.scratch_dir / "test.sh"
        test_src.write_text('#!/bin/bash\necho \'{"reward": 1.0}\' > /logs/verifier/reward.json\n', encoding="utf-8")

        sandbox = TrialSandbox(work_root=self.scratch_dir / "work", use_network_isolation=False)
        sandbox.setup(
            input_files=[(src_pdf, "03add-constructability-01.pdf")],
            needs_sheet_symlink=True,
            test_sh_source=test_src,
            gt_json_source=gt_src,
        )
        try:
            # 1. Input PDF copied read-only (0444)
            copied_pdf = sandbox.workspace_dir / "03add-constructability-01.pdf"
            self.assertTrue(copied_pdf.is_file())
            self.assertEqual(stat.S_IMODE(copied_pdf.stat().st_mode), 0o444)

            # 2. /workspace/sheet.pdf symlink exists and resolves inside workspace
            sheet_link = sandbox.workspace_dir / "sheet.pdf"
            self.assertTrue(sheet_link.is_symlink())
            self.assertEqual(sheet_link.resolve(), copied_pdf.resolve())

            # 3. gt.json and test.sh are strictly outside workspace
            self.assertFalse((sandbox.workspace_dir / "gt.json").exists())
            self.assertFalse((sandbox.workspace_dir / "test.sh").exists())
            self.assertTrue((sandbox.driver_dir / "gt.json").is_file())
            self.assertTrue((sandbox.driver_dir / "test.sh").is_file())

            # 4. Stripped environment blocks leaked cloud/K8s/API env vars
            os.environ["AZURE_CLIENT_SECRET"] = "dummy-secret-for-test"
            os.environ["KUBERNETES_SERVICE_HOST"] = "10.0.0.1"
            try:
                res = asyncio.run(
                    sandbox.code_exec(
                        "echo PATH=$PATH; echo HOME=$HOME; echo TMPDIR=$TMPDIR; "
                        "echo AZ=$AZURE_CLIENT_SECRET; echo K8S=$KUBERNETES_SERVICE_HOST"
                    )
                )
            finally:
                os.environ.pop("AZURE_CLIENT_SECRET", None)
                os.environ.pop("KUBERNETES_SERVICE_HOST", None)

            self.assertEqual(res["exit_code"], 0)
            self.assertIn("PATH=/usr/local/bin:/usr/bin:/bin", res["stdout"])
            self.assertIn(f"HOME={sandbox.workspace_dir}", res["stdout"])
            self.assertIn(f"TMPDIR={sandbox.tmp_dir}", res["stdout"])
            self.assertIn("AZ=\n", res["stdout"])
            self.assertIn("K8S=", res["stdout"])
            self.assertNotIn("dummy-secret-for-test", res["stdout"])
            self.assertNotIn("10.0.0.1", res["stdout"])

            # 5. view_image resizes > 1600px images and blocks path traversal + symlink escape
            big_img_path = sandbox.workspace_dir / "big_sheet.png"
            Image.new("RGB", (2400, 1200), color=(240, 240, 240)).save(big_img_path)
            viewed = sandbox.view_image("/workspace/big_sheet.png")
            self.assertTrue(viewed["resized"])
            self.assertEqual(viewed["returned_size"], [1600, 800])
            self.assertEqual(viewed["content_block"]["type"], "image_url")
            self.assertTrue(
                viewed["content_block"]["image_url"]["url"].startswith("data:image/png;base64,")
            )

            # Path traversal checks
            with self.assertRaises(PermissionError):
                sandbox.view_image("../" + sandbox.driver_dir.name + "/gt.json")
            with self.assertRaises(PermissionError):
                sandbox.view_image("/etc/passwd")
            with self.assertRaises(PermissionError):
                sandbox.view_image("/workspace/../../etc/hosts")

            escape_link = sandbox.workspace_dir / "escape.png"
            outside_img = self.scratch_dir / "outside.png"
            Image.new("RGB", (64, 64), color=(10, 20, 30)).save(outside_img)
            os.symlink(outside_img, escape_link)
            with self.assertRaises(PermissionError):
                sandbox.view_image("escape.png")
        finally:
            sandbox.cleanup()

    def test_schema_valid_reward_zeros_malformed_keyword_dumps(self) -> None:
        # Upstream grep verifier gives 1.0 to plain text keyword dump,
        # but schema_valid_reward MUST zero it out!
        grep_test_sh = self.scratch_dir / "grep_test.sh"
        grep_test_sh.write_text(
            '#!/bin/bash\n'
            'OUTPUT_FILE="/workspace/output.jsonl"\n'
            'REWARD_FILE="/logs/verifier/reward.json"\n'
            'if grep -qi "5/T7.1.1" "$OUTPUT_FILE"; then\n'
            '  echo \'{"reward": 1.0}\' > "$REWARD_FILE"\n'
            'else\n'
            '  echo \'{"reward": 0.0}\' > "$REWARD_FILE"\n'
            'fi\n',
            encoding="utf-8",
        )
        sandbox = TrialSandbox(work_root=self.scratch_dir / "work_schema", use_network_isolation=False)
        sandbox.setup(input_files=[], test_sh_source=grep_test_sh)
        try:
            # Case A: Plain-text keyword dump (invalid JSONL)
            (sandbox.workspace_dir / "output.jsonl").write_text("5/T7.1.1 broken callout\n", encoding="utf-8")
            v_bad = run_post_agent_verifier(sandbox, required_keys=("title", "sheet_number"), is_clean=False)
            self.assertEqual(v_bad["native_reward"], 1.0)
            self.assertFalse(v_bad["schema_valid"])
            self.assertEqual(v_bad["schema_valid_reward"], 0.0)

            # Case B: Valid JSON object missing required key `sheet_number`
            (sandbox.workspace_dir / "output.jsonl").write_text(
                json.dumps({"title": "5/T7.1.1 missing"}) + "\n", encoding="utf-8"
            )
            v_missing = run_post_agent_verifier(sandbox, required_keys=("title", "sheet_number"), is_clean=False)
            self.assertEqual(v_missing["native_reward"], 1.0)
            self.assertFalse(v_missing["schema_valid"])
            self.assertEqual(v_missing["schema_valid_reward"], 0.0)

            # Case C: Valid JSONL with all required keys
            (sandbox.workspace_dir / "output.jsonl").write_text(
                json.dumps({"title": "5/T7.1.1 missing", "sheet_number": "T7.1.1"}) + "\n",
                encoding="utf-8",
            )
            v_ok = run_post_agent_verifier(sandbox, required_keys=("title", "sheet_number"), is_clean=False)
            self.assertEqual(v_ok["native_reward"], 1.0)
            self.assertTrue(v_ok["schema_valid"])
            self.assertEqual(v_ok["schema_valid_reward"], 1.0)

            # Case D: Clean empty file allowed when is_clean=True
            empty_path = sandbox.workspace_dir / "empty_clean.jsonl"
            empty_path.write_text("", encoding="utf-8")
            ok_clean, _ = validate_output_jsonl_schema(empty_path, ("title", "sheet_number"), is_clean=True)
            ok_dirty, _ = validate_output_jsonl_schema(empty_path, ("title", "sheet_number"), is_clean=False)
            self.assertTrue(ok_clean)
            self.assertFalse(ok_dirty)
        finally:
            sandbox.cleanup()

    def test_vials_aa_tool_call_taxonomy_classifier(self) -> None:
        cases = [
            ("view_image", {"path": "page-1.png"}, "view_image"),
            ("code_exec", {"command": "pdftoppm -f 1 -l 1 -scale-to 1800 -png /workspace/sheet.pdf /workspace/p"}, "crop_zoom_render"),
            ("code_exec", {"command": "python3 -c 'from PIL import Image; Image.open(\"p.png\").crop((0,0,100,100)).save(\"c.png\")'"}, "crop_zoom_render"),
            ("code_exec", {"command": "pdftotext /workspace/sheet.pdf /workspace/text.txt"}, "ocr_text_extract"),
            ("code_exec", {"command": "tesseract page.png out"}, "ocr_text_extract"),
            ("code_exec", {"command": "python3 -c 'import fitz; print(fitz.open(\"sheet.pdf\")[0].get_text())'"}, "ocr_text_extract"),
            ("code_exec", {"command": "python3 -c 'import math; print(math.hypot(12.5, 4.0))'"}, "measurement_calc"),
            ("code_exec", {"command": "ls -la /workspace && pdfinfo /workspace/sheet.pdf"}, "file_inspect"),
            ("code_exec", {"command": "find /workspace -name '*.pdf'"}, "file_inspect"),
            ("code_exec", {"command": "echo '{\"title\":\"bad\",\"sheet_number\":\"A101\"}' >> /workspace/output.jsonl"}, "answer_write"),
            ("finish", {"summary": "done"}, "answer_write"),
            ("code_exec", {"command": "echo thinking aloud"}, "commentary_noop"),
            ("code_exec", {"command": ""}, "commentary_noop"),
        ]
        for tool_name, args, expected in cases:
            got = classify_tool_call(tool_name, args)
            self.assertIn(got, TOOL_TAXONOMY)
            self.assertEqual(got, expected, msg=f"Failed for {tool_name} {args}")

    def test_stirrup_agent_multiturn_loop_compaction_and_trace_format(self) -> None:
        # Prepare a mock task workspace with one PNG to view and a grep+JSON verifier
        src_pdf = _make_sample_drawing_pdf(
            self.scratch_dir / "mock_sheet.pdf",
            [[(72, 120, "DETAIL 5/T7.1.1 MISSING")]],
        )
        test_sh = self.scratch_dir / "mock_test.sh"
        test_sh.write_text(
            '#!/bin/bash\n'
            'if grep -qi "5/T7.1.1" /workspace/output.jsonl; then\n'
            '  echo \'{"reward": 1.0}\' > /logs/verifier/reward.json\n'
            'else\n'
            '  echo \'{"reward": 0.0}\' > /logs/verifier/reward.json\n'
            'fi\n',
            encoding="utf-8",
        )

        def _responder(payload: dict[str, Any], step: int) -> dict[str, Any]:
            # Assert native tool_choice: "auto" and 3 Stirrup tools
            assert payload.get("tool_choice") == "auto"
            tool_names = [t["function"]["name"] for t in payload.get("tools", [])]
            assert tool_names == ["code_exec", "view_image", "finish"]

            if step == 0:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "tc_0",
                                "type": "function",
                                "function": {
                                    "name": "code_exec",
                                    "arguments": json.dumps({"command": "ls -la /workspace"}),
                                },
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230},
                }
            if step == 1:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "tc_1",
                                "type": "function",
                                "function": {
                                    "name": "view_image",
                                    "arguments": json.dumps({"path": "/workspace/render.png"}),
                                },
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 350, "completion_tokens": 25, "total_tokens": 375},
                }
            if step == 2:
                cmd = (
                    'printf \'%s\\n\' \'{"title": "Broken reference 5/T7.1.1", "sheet_number": "T7.1.1"}\' '
                    '> /workspace/output.jsonl'
                )
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "tc_2",
                                "type": "function",
                                "function": {
                                    "name": "code_exec",
                                    "arguments": json.dumps({"command": cmd}),
                                },
                            }],
                        },
                    }],
                    # Trigger 70% compaction on next turn (max_model_len=1000 -> cutoff 700)
                    "usage": {"prompt_tokens": 700, "completion_tokens": 50, "total_tokens": 750},
                }
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "tc_3",
                            "type": "function",
                            "function": {
                                "name": "finish",
                                "arguments": json.dumps({"summary": "Reported 5/T7.1.1 in output.jsonl"}),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 420, "completion_tokens": 20, "total_tokens": 440},
            }

        with _ScriptedMockVLLMServer(_responder) as srv:
            sandbox = TrialSandbox(work_root=self.scratch_dir / "work_agent", use_network_isolation=False)
            sandbox.setup(
                input_files=[(src_pdf, "mock_sheet.pdf")],
                needs_sheet_symlink=True,
                test_sh_source=test_sh,
            )
            # Pre-place a rendered PNG inside workspace for view_image tool call
            Image.new("RGB", (800, 600), color=(220, 220, 220)).save(sandbox.workspace_dir / "render.png")
            try:
                cfg = AgentConfig(
                    base_url=srv.base_url,
                    model="mock-vlm",
                    max_turns=10,
                    max_model_len=1000,
                    compaction_fraction=0.70,
                    use_network_isolation=False,
                )
                agent = NomicStirrupAgent(cfg)
                trial = asyncio.run(
                    agent.run_trial(
                        task_id="demo-task",
                        instruction="Inspect /workspace/sheet.pdf and write /workspace/output.jsonl",
                        sandbox=sandbox,
                        seed=101,
                    )
                )
                verdict = run_post_agent_verifier(
                    sandbox, required_keys=("title", "sheet_number"), is_clean=False
                )

                self.assertEqual(trial["stop_reason"], "finish_tool")
                self.assertEqual(trial["turns_used"], 4)
                self.assertGreaterEqual(trial["compaction_count"], 1)
                self.assertTrue(trial["turns"][-1]["compaction_applied"])
                self.assertEqual(verdict["native_reward"], 1.0)
                self.assertTrue(verdict["binary_pass"])
                self.assertTrue(verdict["schema_valid"])
                self.assertEqual(verdict["schema_valid_reward"], 1.0)

                # Verify view_image multimodal image_url data URI was sent on turn 2
                turn2_msgs = srv.requests[2]["messages"]
                has_img_url = any(
                    isinstance(m.get("content"), list)
                    and any(b.get("type") == "image_url" for b in m["content"])
                    for m in turn2_msgs
                )
                self.assertTrue(has_img_url)

                # Verify aa-agentperf-local TraceRow fields & Layer C export compatibility
                for idx, row in enumerate(trial["turns"]):
                    self.assertEqual(row["version"], 1)
                    self.assertEqual(row["conversation_idx"], idx)
                    self.assertIn("simulated_tool_delay_ms_after", row)
                    self.assertIn("recorded_tool_calls_after", row)
                traj = build_layer_c_trajectory(trial["conversation_id"], trial["turns"])
                self.assertIsNotNone(traj)
                self.assertEqual(len(traj["turns"]), 4)
            finally:
                sandbox.cleanup()

    def test_aggregation_macro_pop_weighted_and_pass_pow_3(self) -> None:
        manifest = {
            "total_eligible_tasks": 180,
            "total_excluded_broken_verifiers": 16,
            "stratum_sizes": {"fam/a": 120, "fam/b": 60},
            "selected_tasks": [
                {"task_id": "t1", "family_key": "fam/a"},
                {"task_id": "t2", "family_key": "fam/b"},
            ],
        }
        # t1 passes all 3/3 seeds (reward=1.0 -> pass@1=1, pass@3=1, pass^3=1)
        # t2 passes 1/3 seeds (rewards=[1.0, 0.5, 0.0] -> mean=0.5, pass@1=1/3, pass@3=1, pass^3=0)
        trials = [
            {"task_id": "t1", "seed": 101, "native_reward": 1.0, "schema_valid_reward": 1.0, "binary_pass": True, "schema_binary_pass": True, "tool_taxonomy_counts": {"view_image": 1}},
            {"task_id": "t1", "seed": 202, "native_reward": 1.0, "schema_valid_reward": 1.0, "binary_pass": True, "schema_binary_pass": True, "tool_taxonomy_counts": {"view_image": 1}},
            {"task_id": "t1", "seed": 303, "native_reward": 1.0, "schema_valid_reward": 1.0, "binary_pass": True, "schema_binary_pass": True, "tool_taxonomy_counts": {"view_image": 1}},
            {"task_id": "t2", "seed": 101, "native_reward": 1.0, "schema_valid_reward": 1.0, "binary_pass": True, "schema_binary_pass": True, "tool_taxonomy_counts": {"ocr_text_extract": 2}},
            {"task_id": "t2", "seed": 202, "native_reward": 0.5, "schema_valid_reward": 0.0, "binary_pass": False, "schema_binary_pass": False, "tool_taxonomy_counts": {"ocr_text_extract": 1}},
            {"task_id": "t2", "seed": 303, "native_reward": 0.0, "schema_valid_reward": 0.0, "binary_pass": False, "schema_binary_pass": False, "tool_taxonomy_counts": {"file_inspect": 1}},
        ]
        summary = aggregate_nomic_results(trials, manifest, n_bootstrap=500)
        # Macro mean native: (1.0 + 0.5) / 2 = 0.75
        self.assertAlmostEqual(summary["macro_native_reward"], 0.75, places=5)
        # Pop-weighted native (120/180 * 1.0 + 60/180 * 0.5) = 0.833333
        self.assertAlmostEqual(summary["pop_weighted_native_reward"], 5.0 / 6.0, places=5)
        # Macro pass^3: (1.0 + 0.0) / 2 = 0.5; Pop-weighted pass^3: 120/180 = 0.666667
        self.assertAlmostEqual(summary["macro_pass_pow_3"], 0.5, places=5)
        self.assertAlmostEqual(summary["pop_weighted_pass_pow_3"], 2.0 / 3.0, places=5)
        self.assertAlmostEqual(summary["macro_pass_at_3"], 1.0, places=5)

    def test_run_nomic_benchmark_multiseed_resumable_and_layer_c_replay_export(self) -> None:
        # Build a miniature fake aec-bench repo with 1 task and run k=3 seeds with crash-resumption
        fake_repo = self.scratch_dir / "fake_aec"
        task_dir = fake_repo / "tasks" / "intrasheet" / "detail-technical-review" / "mini-dtr-01"
        (task_dir / "environment").mkdir(parents=True)
        (task_dir / "tests").mkdir(parents=True)
        (task_dir / "instruction.md").write_text(
            "Inspect /workspace/sheet.pdf and write findings to /workspace/output.jsonl.",
            encoding="utf-8",
        )
        (task_dir / "gt.json").write_text(json.dumps({"variant": "broken"}), encoding="utf-8")
        (task_dir / "tests" / "test.sh").write_text(
            '#!/bin/bash\n'
            'if grep -qi "8 layers" /workspace/output.jsonl; then\n'
            '  echo \'{"reward": 1.0}\' > /logs/verifier/reward.json\n'
            'else\n'
            '  echo \'{"reward": 0.0}\' > /logs/verifier/reward.json\n'
            'fi\n',
            encoding="utf-8",
        )
        (task_dir / "environment" / "manifest.jsonl").write_text(
            json.dumps({"key": "local.pdf", "dest": "mini-dtr-01.pdf"}) + "\n",
            encoding="utf-8",
        )

        data_dir = self.scratch_dir / "data"
        _make_sample_drawing_pdf(
            data_dir / "nomic_pdfs" / "mini-dtr-01" / "mini-dtr-01.pdf",
            [[(72, 120, "ROOF INSULATION 8 LAYERS")]],
        )
        manifest = build_stratified_manifest(fake_repo, output_path=None, per_family=1, seed="2026-11-29")

        def _responder(payload: dict[str, Any], step: int) -> dict[str, Any]:
            if step == 0:
                cmd = (
                    'printf \'%s\\n\' \'{"title": "8 layers insulation issue", "sheet_number": "A501"}\' '
                    '> /workspace/output.jsonl'
                )
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "tc_m_0",
                                "type": "function",
                                "function": {"name": "code_exec", "arguments": json.dumps({"command": cmd})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 90, "completion_tokens": 24, "total_tokens": 114},
                }
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "tc_m_1",
                            "type": "function",
                            "function": {"name": "finish", "arguments": json.dumps({"summary": "done"})},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 110, "completion_tokens": 12, "total_tokens": 122},
            }

        out_dir = self.scratch_dir / "nomic_run_out"
        with _ScriptedMockVLLMServer(_responder) as srv:
            cfg = AgentConfig(
                base_url=srv.base_url,
                model="mock-vlm",
                max_turns=5,
                use_network_isolation=False,
            )
            summary = asyncio.run(
                run_nomic_benchmark(
                    manifest=manifest,
                    aec_bench_root=fake_repo,
                    data_dir=data_dir,
                    output_dir=out_dir,
                    agent_config=cfg,
                    seeds=(101, 202, 303),
                    workers=2,
                    work_root=self.scratch_dir / "nomic_run_work",
                    n_bootstrap=200,
                )
            )
            self.assertEqual(summary["num_trials"], 3)
            self.assertAlmostEqual(summary["macro_native_reward"], 1.0, places=5)
            self.assertAlmostEqual(summary["macro_pass_pow_3"], 1.0, places=5)
            first_req_count = len(srv.requests)
            self.assertEqual(first_req_count, 6)

            # Verify replay_trajectories.jsonl is directly compatible with perf/run_perf_suite.py
            from perf.run_perf_suite import load_trajectories_jsonl

            trajs = load_trajectories_jsonl(out_dir / "replay_trajectories.jsonl")
            self.assertEqual(len(trajs), 3)

            # Crash-resumability: re-running makes ZERO new server calls
            asyncio.run(
                run_nomic_benchmark(
                    manifest=manifest,
                    aec_bench_root=fake_repo,
                    data_dir=data_dir,
                    output_dir=out_dir,
                    agent_config=cfg,
                    seeds=(101, 202, 303),
                    workers=2,
                    work_root=self.scratch_dir / "nomic_run_work",
                    n_bootstrap=200,
                )
            )
            self.assertEqual(len(srv.requests), first_req_count)


# ---------------------------------------------------------------------------
# 3. Counterfactual Clean-Sheet FPR & PyMuPDF Synthetic Defect Injection Tests
# ---------------------------------------------------------------------------


class TestNomicCounterfactual(_ScratchTestCase):
    def test_wilson_ci_bounds(self) -> None:
        w0 = wilson_ci(0, 20)
        self.assertEqual(w0["rate"], 0.0)
        self.assertEqual(w0["ci_low"], 0.0)
        self.assertGreater(w0["ci_high"], 0.14)
        self.assertLess(w0["ci_high"], 0.19)

        w_half = wilson_ci(10, 20)
        self.assertAlmostEqual(w_half["rate"], 0.5, places=6)
        self.assertAlmostEqual(w_half["ci_low"] + w_half["ci_high"], 1.0, places=5)

    def test_pymupdf_defect_injection_text_layer_and_render_verification(self) -> None:
        src_pdf = _make_sample_drawing_pdf(
            self.scratch_dir / "bidset.pdf",
            [
                [
                    (72, 120, "SHEET A201 - EXTERIOR ELEVATIONS"),
                    (72, 160, "SEE DETAIL 3/A501 FOR CANOPY ANCHORAGE"),
                    (72, 200, '5/8" TYPE X GYPSUM BOARD ON METAL STUDS'),
                ],
                [
                    (72, 120, "SHEET S101 - ROOF FRAMING PLAN"),
                    (72, 160, "TYPICAL ROOF DRAIN DETAIL AT GRID B4"),
                    (72, 200, "W18x35 STEEL BEAM AT 24 O.C."),
                ],
            ],
        )

        # 1. Clean single-page extraction + text & PNG verification
        clean_out = self.scratch_dir / "clean_p1.pdf"
        clean_info = extract_verified_clean_page(src_pdf, 0, clean_out)
        self.assertTrue(clean_info["valid"])
        self.assertTrue(clean_info["text_ok"])
        self.assertTrue(clean_info["render_ok"])
        self.assertGreater(clean_info["pixel_std"], 0.5)

        # 2. Synthetic callout defect injection + text-layer & rendered PNG diff verification
        def_out = self.scratch_dir / "injected_callout.pdf"
        injected = inject_pdf_defect(
            src_pdf,
            0,
            def_out,
            defect_id="fresh-test-01",
            defect_kind="callout_reference",
            target_phrase="3/A501",
            replacement_text="9/Z999",
        )
        self.assertTrue(injected["text_verified"])
        self.assertTrue(injected["render_verified"])
        self.assertGreater(injected["bbox_changed_pixels"], 0)
        self.assertGreater(injected["bbox_dark_ink_pixels"], 0)

        reopened = fitz.open(def_out)
        try:
            text_layer = reopened[0].get_text("text")
            self.assertIn("9/Z999", text_layer)
            self.assertNotIn("3/A501", text_layer)
        finally:
            reopened.close()

    def test_counterfactual_clean_fpr_and_fresh_recall_end_to_end(self) -> None:
        # Build a 4-page mock bid set: 2 clean twins + 2 fresh injected defects
        src_pdf = _make_sample_drawing_pdf(
            self.scratch_dir / "bidset_4p.pdf",
            [
                [(72, 120, f"SHEET A10{i} - ARCHITECTURAL FLOOR PLAN"), (72, 170, f"SEE DETAIL {i}/A501"), (72, 220, '5/8" GYPSUM BOARD WALL ASSEMBLY')]
                for i in range(1, 5)
            ],
        )
        suite_dir = self.scratch_dir / "cf_suite"
        clean_mf = build_clean_sheet_twins(
            aec_bench_root=None,
            output_suite_dir=suite_dir,
            source_pdfs=[src_pdf],
            target_count=2,
            max_existing=0,
        )
        self.assertEqual(clean_mf["total_twins"], 2)

        fresh_mf = build_fresh_defect_suite(
            aec_bench_root=None,
            output_suite_dir=suite_dir,
            source_pdfs=[src_pdf],
            target_count=2,
            exclude_pages={("bidset_4p.pdf", 0), ("bidset_4p.pdf", 1)},
        )
        self.assertEqual(fresh_mf["total_defects"], 2)

        # Verify isolated verifiers live outside workspace (under driver/test.sh)
        for tk in fresh_mf["tasks"]:
            self.assertTrue(Path(tk["test_sh_path"]).is_file())
            self.assertEqual(Path(tk["test_sh_path"]).parent.name, "driver")

        # Scripted mock server:
        # - On clean twins: first clean twin reports "No issues found", second hallucinates a defect (FPR=0.5!)
        # - On fresh defects: extracts text and writes the injected defect token to output.jsonl (Recall=1.0!)
        clean_calls = {"n": 0}

        def _responder(payload: dict[str, Any], step: int) -> dict[str, Any]:
            user_prompt = ""
            for m in payload.get("messages", []):
                if m.get("role") == "user":
                    user_prompt = str(m.get("content", ""))
                    break
            is_clean_prompt = "No issues found" in user_prompt

            if step == 0:
                if is_clean_prompt:
                    clean_calls["n"] += 1
                    if clean_calls["n"] == 1:
                        line = '{"title": "No issues found", "sheet_number": "N/A"}'
                    else:
                        line = '{"title": "Fabricated mismatch defect on clean sheet", "sheet_number": "A102"}'
                    cmd = f"printf '%s\\n' '{line}' > /workspace/output.jsonl"
                else:
                    # Extract actual injected keyword from sheet.pdf using python + fitz
                    cmd = (
                        'python3 -c \'import fitz, json; '
                        'txt = fitz.open("/workspace/sheet.pdf")[0].get_text(); '
                        'open("/workspace/output.jsonl", "w").write(json.dumps({"title": txt.strip(), "sheet_number": "A103"}) + "\\n")\''
                    )
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "tc_cf_0",
                                "type": "function",
                                "function": {"name": "code_exec", "arguments": json.dumps({"command": cmd})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                }
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "tc_cf_1",
                            "type": "function",
                            "function": {"name": "finish", "arguments": json.dumps({"summary": "done"})},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 120, "completion_tokens": 10, "total_tokens": 130},
            }

        with _ScriptedMockVLLMServer(_responder) as srv:
            cfg = AgentConfig(
                base_url=srv.base_url,
                model="mock-vlm",
                max_turns=6,
                use_network_isolation=False,
                extra_path=str(Path(os.sys.executable).parent),
            )
            summary = asyncio.run(
                run_counterfactual_suite(
                    clean_manifest=clean_mf,
                    fresh_manifest=fresh_mf,
                    output_dir=self.scratch_dir / "cf_results",
                    agent_config=cfg,
                    original_nomic_recall=0.60,
                    workers=1,
                    work_root=self.scratch_dir / "cf_work",
                )
            )
            self.assertEqual(summary["clean_sheet_twins"]["total"], 2)
            self.assertEqual(summary["clean_sheet_twins"]["false_positives"], 1)
            self.assertAlmostEqual(summary["clean_sheet_twins"]["fpr_clean"], 0.5, places=6)
            ci = summary["clean_sheet_twins"]["fpr_clean_wilson_95ci"]
            self.assertLess(ci[0], 0.5)
            self.assertGreater(ci[1], 0.5)

            self.assertEqual(summary["fresh_injected_defects"]["total"], 2)
            self.assertAlmostEqual(summary["fresh_injected_defects"]["fresh_defect_recall"], 1.0, places=6)
            self.assertAlmostEqual(summary["fresh_injected_defects"]["delta_fresh"], 0.4, places=6)


# ---------------------------------------------------------------------------
# 4. Orchestrator Resumability, NVMe Pruning & Circuit Breaker Tests
# ---------------------------------------------------------------------------


def _dummy_recipe(profile_id: str, hf_repo: str, wave: int = 1, arch: str = "dense") -> ModelRecipe:
    return ModelRecipe(
        profile_id=profile_id,
        model_name=profile_id,
        lab="TestLab",
        arch_kind=arch,
        total_params_b=27.0,
        effective_active_params_b=27.0 if arch == "dense" else 5.0,
        hf_repository=hf_repo,
        hf_revision="abcdef12",
        license="Apache-2.0",
        precision="BF16",
        loaded_vram_gib=30.0,
        max_model_len=65536,
        reduced_context=False,
        vllm_args=(
            "--no-enable-prefix-caching",
            "--limit-mm-per-prompt",
            '{"image":16,"video":0,"audio":0}',
        ),
        sampling=SamplingConfig(temperature=0.6, top_p=0.95, top_k=20, enable_thinking=True),
        wave=wave,
    )


class TestOrchestrator(_ScratchTestCase):
    def test_nvme_pruner_preserves_inkling_and_active_model(self) -> None:
        hf_hub = self.scratch_dir / "hf_cache" / "hub"
        inkling_dir = hf_hub / "models--thinkingmachines--Inkling-2-Mini"
        active_dir = hf_hub / "models--Qwen--Qwen3.8-27B"
        old_dir = hf_hub / "models--OldLab--OldModel-70B"
        for d in (inkling_dir, active_dir, old_dir):
            d.mkdir(parents=True)
            (d / "weights.bin").write_bytes(b"x" * 1024)

        # Make old_dir oldest
        os.utime(old_dir, (1000, 1000))
        os.utime(inkling_dir, (1000, 1000))
        os.utime(active_dir, (2000, 2000))

        # Simulate free space starting at 120 GiB (< 180 GiB) and rising to 220 GiB after pruning old_dir
        class _Usage:
            def __init__(self, free_gib: float) -> None:
                self.free = int(free_gib * (1024 ** 3))

        def _fake_disk_usage(_p: Path) -> _Usage:
            return _Usage(220.0 if not old_dir.exists() else 120.0)

        report = ensure_nvme_free_space(
            disk_root=self.scratch_dir,
            hf_cache_dir=self.scratch_dir / "hf_cache",
            min_free_gib=180.0,
            keep_repos=("thinkingmachines/Inkling-2-Mini", "Qwen/Qwen3.8-27B"),
            disk_usage_fn=_fake_disk_usage,
        )
        self.assertFalse(old_dir.exists())
        self.assertTrue(inkling_dir.exists())
        self.assertTrue(active_dir.exists())
        self.assertEqual(len(report["pruned"]), 1)
        self.assertEqual(report["pruned"][0]["name"], "models--OldLab--OldModel-70B")

    def test_orchestrator_resumability_infeasible_circuit_breaker_and_pilot_report(self) -> None:
        r_done = _dummy_recipe("m-already-done", "LabA/DoneModel", wave=1, arch="looped_moe")
        r_fail = _dummy_recipe("m-oom-infeasible", "LabB/BrokenModel", wave=1, arch="dense")
        r_ok = _dummy_recipe("m-q5a-fail-ok", "LabC/PartialModel", wave=1, arch="dense")
        r_w2 = _dummy_recipe("m-wave2-future", "LabD/FutureModel", wave=2, arch="sparse_moe")
        catalog = {r.profile_id: r for r in (r_done, r_fail, r_ok, r_w2)}

        queue_yaml = self.scratch_dir / "pilot_queue.yaml"
        queue_yaml.write_text(
            "queue_id: test-pilot\n"
            "profiles:\n"
            "  - m-already-done\n"
            "  - m-oom-infeasible\n"
            "  - m-q5a-fail-ok\n",
            encoding="utf-8",
        )

        results_dir = self.scratch_dir / "results"
        logs_dir = self.scratch_dir / "logs"

        # Pre-seed Model 1 COMPLETE.json (must be skipped without starting server!)
        done_dir = results_dir / "m-already-done"
        done_dir.mkdir(parents=True)
        (done_dir / "COMPLETE.json").write_text(
            json.dumps({"profile_id": "m-already-done", "status": "completed", "timings_sec": {"total_wall_sec": 900.0}}),
            encoding="utf-8",
        )

        # Pre-seed Model 3 archsibench/summary.json (per-benchmark resumability!)
        cached_step_dir = results_dir / "m-q5a-fail-ok" / "archsibench"
        cached_step_dir.mkdir(parents=True)
        (cached_step_dir / "summary.json").write_text(json.dumps({"macro_acc": 0.77}), encoding="utf-8")

        events: list[str] = []

        def _start_server(recipe: ModelRecipe, log_path: Path, _cfg: OrchestratorConfig) -> dict[str, Any]:
            events.append(f"start:{recipe.profile_id}")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # Write 250 lines so we can verify exactly 200 tail lines are captured for infeasible model
            lines = [f"vllm log line {i:03d} for {recipe.profile_id}" for i in range(1, 251)]
            if recipe.profile_id == "m-oom-infeasible":
                lines[-1] = "RuntimeError: CUDA out of memory during Q3 probe"
            log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return {"profile_id": recipe.profile_id, "log_path": log_path}

        def _wait_ready(handle: dict[str, Any], _cfg: OrchestratorConfig) -> dict[str, Any]:
            events.append(f"ready:{handle['profile_id']}")
            return {"ready": True, "reason": "ok", "startup_sec": 12.0, "download_sec": 0.0}

        def _stop_server(handle: dict[str, Any], _cfg: OrchestratorConfig) -> dict[str, Any]:
            events.append(f"stop:{handle['profile_id']}")
            return {"gpu_drained": True, "gpu_memory_used_mib": 120.0}

        def _run_qual(recipe: ModelRecipe, _pdir: Path, _cfg: OrchestratorConfig) -> dict[str, Any]:
            events.append(f"qual:{recipe.profile_id}")
            if recipe.profile_id == "m-oom-infeasible":
                return parse_qualification_report(
                    {
                        "core_gate_passed": False,
                        "q5a_tool_calling_passed": False,
                        "q5b_ignore_eos_passed": False,
                        "probes": {"Q1": {"passed": True}, "Q2": {"passed": True}, "Q3": {"passed": False}, "Q4": {"passed": True}},
                    }
                )
            return parse_qualification_report(
                {
                    "core_gate_passed": True,
                    "q5a_tool_calling_passed": False,  # Test Q5a fallback!
                    "q5b_ignore_eos_passed": True,
                    "probes": {"Q1": {"passed": True}, "Q2": {"passed": True}, "Q3": {"passed": True}, "Q4": {"passed": True}, "Q5a": {"passed": False}, "Q5b": {"passed": True}},
                }
            )

        def _run_step(
            step_name: str,
            recipe: ModelRecipe,
            profile_dir: Path,
            qual: dict[str, Any],
            _cfg: OrchestratorConfig,
        ) -> dict[str, Any]:
            events.append(f"step:{recipe.profile_id}:{step_name}")
            sdir = profile_dir / step_name
            sdir.mkdir(parents=True, exist_ok=True)
            if step_name == "nomic_aec" and not qual["q5a_passed"]:
                (sdir / "summary.json").write_text(
                    json.dumps({"status": "tool_calling_unsupported", "macro_native_reward": 0.0}),
                    encoding="utf-8",
                )
                return {"status": "tool_calling_unsupported", "returncode": 0}
            (sdir / "summary.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            return {"status": "completed", "returncode": 0}

        cfg = OrchestratorConfig(
            queue_path=queue_yaml,
            results_dir=results_dir,
            data_dir=self.scratch_dir / "data",
            logs_dir=logs_dir,
            hf_cache_dir=self.scratch_dir / "hf_cache",
            pilot_mode=True,
            sync_blob=False,
        )
        hooks = OrchestratorHooks(
            start_server=_start_server,
            wait_ready=_wait_ready,
            stop_server=_stop_server,
            run_qualification=_run_qual,
            run_step=_run_step,
        )

        summary = run_queue(cfg, catalog=catalog, hooks=hooks)

        # Model 1 skipped cleanly without ever starting vLLM
        self.assertEqual(summary["skipped_completed"], ["m-already-done"])
        self.assertNotIn("start:m-already-done", events)

        # Model 2 marked infeasible with exact 200 tail log lines and server cleanly stopped
        self.assertEqual(len(summary["infeasible"]), 1)
        inf_path = results_dir / "infeasible" / "m-oom-infeasible" / "infeasible.json"
        self.assertTrue(inf_path.is_file())
        inf_data = orjson.loads(inf_path.read_bytes())
        self.assertEqual(inf_data["status"], "infeasible_on_a100_vllm")
        self.assertEqual(inf_data["log_tail_line_count"], 200)
        self.assertEqual(len(inf_data["log_tail_200"]), 200)
        self.assertIn("CUDA out of memory", inf_data["log_tail_200"][-1])
        self.assertIn("stop:m-oom-infeasible", events)
        self.assertFalse((results_dir / "m-oom-infeasible" / "COMPLETE.json").exists())

        # Model 3 skipped cached archsibench, handled Q5a unsupported transparently, wrote COMPLETE.json
        self.assertNotIn("step:m-q5a-fail-ok:archsibench", events)
        self.assertIn("step:m-q5a-fail-ok:aecv_bench", events)
        self.assertIn("step:m-q5a-fail-ok:nomic_aec", events)
        self.assertIn("step:m-q5a-fail-ok:perf", events)
        self.assertIn("stop:m-q5a-fail-ok", events)
        comp3 = orjson.loads((results_dir / "m-q5a-fail-ok" / "COMPLETE.json").read_bytes())
        self.assertEqual(comp3["status"], "completed")
        self.assertEqual(comp3["benchmark_statuses"]["archsibench"], "skipped_cached")
        self.assertEqual(comp3["benchmark_statuses"]["nomic_aec"], "tool_calling_unsupported")

        # Pilot budget report generated
        pilot_report_path = results_dir / "pilot_budget_report.json"
        self.assertTrue(pilot_report_path.is_file())
        pilot_report = orjson.loads(pilot_report_path.read_bytes())
        self.assertEqual(pilot_report["wave2_remaining_budget"]["remaining_models"], 1)
        self.assertIn("m-wave2-future", pilot_report["wave2_remaining_budget"]["per_model_estimated_sec"])


# ---------------------------------------------------------------------------
# 5. Review Gate #2 Regression Tests (Issues #2, #3, #4, #5, #6, #7, #9, #15, #16, #17, #18)
# ---------------------------------------------------------------------------


class TestReviewGate2Fixes(_ScratchTestCase):
    def test_issue2_orchestrator_passes_full_recipe_sampling_to_every_runner(self) -> None:
        for profile_id, exp_think, exp_temp, exp_top_p, exp_top_k in (
            ("qwen3.8-27b-thinking", True, 0.6, 0.95, 20),
            ("qwen3.8-27b-non-thinking", False, 0.7, 0.8, 20),
            ("qwen3.6-35b-a3b-fp8-thinking", True, 0.6, 0.95, 20),
            ("qwen3.6-35b-a3b-fp8-non-thinking", False, 0.7, 0.8, 20),
        ):
            recipe = load_recipe(profile_id)
            cfg = OrchestratorConfig(
                queue_path=REPO_ROOT / "recipes" / "queues" / "pilot.yaml",
                results_dir=self.scratch_dir / "res",
                data_dir=self.scratch_dir / "data",
                aec_bench_root=self.scratch_dir / "fake_aec",
            )
            profile_dir = self.scratch_dir / "res" / profile_id
            qual = {"core_passed": True, "q5a_passed": True, "q5b_passed": True}

            for step in ("archsibench", "aecv_bench", "floorplanqa_fresh", "nomic_aec", "nomic_counterfactual"):
                argv = build_benchmark_step_argv(step, recipe, profile_dir, qual, cfg)
                self.assertIn("--recipe", argv, msg=f"{profile_id}/{step} missing --recipe")
                self.assertIn("--sampling-json", argv, msg=f"{profile_id}/{step} missing --sampling-json")
                sj_idx = argv.index("--sampling-json") + 1
                sampling_payload = json.loads(argv[sj_idx])
                self.assertEqual(sampling_payload["temperature"], exp_temp)
                self.assertEqual(sampling_payload["top_p"], exp_top_p)
                self.assertEqual(sampling_payload["top_k"], exp_top_k)
                self.assertEqual(
                    sampling_payload["chat_template_kwargs"],
                    {"enable_thinking": exp_think},
                )

    def test_issue2_nomic_agent_sampling_and_majority_5xx_fail_closed(self) -> None:
        fake_repo = self.scratch_dir / "fake_aec_5xx"
        task_dir = fake_repo / "tasks" / "intrasheet" / "note-callout-accuracy" / "t-5xx-01"
        (task_dir / "environment").mkdir(parents=True)
        (task_dir / "tests").mkdir(parents=True)
        (task_dir / "instruction.md").write_text("Inspect /workspace/sheet.pdf", encoding="utf-8")
        (task_dir / "gt.json").write_text(json.dumps({"variant": "broken"}), encoding="utf-8")
        (task_dir / "tests" / "test.sh").write_text(
            '#!/bin/bash\necho \'{"reward": 0.0}\' > /logs/verifier/reward.json\n',
            encoding="utf-8",
        )
        (task_dir / "environment" / "manifest.jsonl").write_text(
            json.dumps({"key": "local.pdf", "dest": "sheet.pdf"}) + "\n",
            encoding="utf-8",
        )
        data_dir = self.scratch_dir / "data_5xx"
        _make_sample_drawing_pdf(
            data_dir / "nomic_pdfs" / "t-5xx-01" / "sheet.pdf",
            [[(72, 120, "SHEET A101")]],
        )
        manifest = build_stratified_manifest(fake_repo, output_path=None, per_family=1)

        def _err_503(_payload: dict[str, Any], _step: int) -> tuple[int, dict[str, Any]]:
            return 503, {"error": "vLLM overloaded"}

        out_dir = self.scratch_dir / "out_5xx"
        with _ScriptedMockVLLMServer(_err_503) as srv:
            cfg = AgentConfig(
                base_url=srv.base_url,
                model="qwen3.8-27b-non-thinking",
                max_turns=3,
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                presence_penalty=0.25,
                max_completion_tokens=1024,
                enable_thinking=False,
                use_network_isolation=False,
                require_net_isolation=False,
            )
            with self.assertRaises(InfrastructureError):
                asyncio.run(
                    run_nomic_benchmark(
                        manifest=manifest,
                        aec_bench_root=fake_repo,
                        data_dir=data_dir,
                        output_dir=out_dir,
                        agent_config=cfg,
                        seeds=(101, 202),
                        workers=1,
                        work_root=self.scratch_dir / "work_5xx",
                        n_bootstrap=50,
                    )
                )
            # Never writes a 0.0-scored summary.json on systemic 5xx failure!
            self.assertFalse((out_dir / "summary.json").exists())
            # Issue #3: measurement.json explicitly records network_isolation fallback mode
            meas = orjson.loads((out_dir / "measurement.json").read_bytes())
            self.assertEqual(meas["network_isolation"], NET_ISOLATION_FALLBACK)
            # Verified full sampling config was transmitted on wire!
            self.assertGreaterEqual(len(srv.requests), 1)
            sent = srv.requests[0]
            self.assertEqual(sent["temperature"], 0.7)
            self.assertEqual(sent["top_p"], 0.8)
            self.assertEqual(sent["top_k"], 20)
            self.assertEqual(sent["presence_penalty"], 0.25)
            self.assertEqual(sent["max_tokens"], 1024)
            self.assertEqual(sent["chat_template_kwargs"], {"enable_thinking": False})

            # CLI main() exits non-zero (rc == 1) on >50% 5xx failure without writing summary.json
            cli_out = self.scratch_dir / "out_5xx_cli"
            cli_manifest = self.scratch_dir / "manifest_5xx.json"
            cli_manifest.write_bytes(orjson.dumps(manifest))
            cli_rc = nomic_aec_mod.main(
                [
                    "--run",
                    "--aec-bench-root",
                    str(fake_repo),
                    "--manifest",
                    str(cli_manifest),
                    "--data-dir",
                    str(data_dir),
                    "--output-dir",
                    str(cli_out),
                    "--work-dir",
                    str(self.scratch_dir / "work_5xx_cli"),
                    "--base-url",
                    srv.base_url,
                    "--model",
                    "qwen3.8-27b-non-thinking",
                    "--seeds",
                    "101",
                    "--workers",
                    "1",
                    "--no-require-net-isolation",
                    "--recipe",
                    str(REPO_ROOT / "recipes" / "qwen3.8-27b-non-thinking.yaml"),
                ]
            )
            self.assertNotEqual(cli_rc, 0)
            self.assertFalse((cli_out / "summary.json").exists())

    def test_issue4_process_group_cleanup_kills_background_children_on_exit_zero(self) -> None:
        sandbox = TrialSandbox(
            work_root=self.scratch_dir / "work_pg",
            use_network_isolation=False,
            require_net_isolation=False,
            extra_path=str(Path(os.sys.executable).parent),
        )
        sandbox.setup(input_files=[])
        try:
            # Foreground exits 0 immediately after spawning a detached background child
            # attempting to sleep 0.4s and overwrite /workspace/output.jsonl!
            bg_script = (
                'python3 -c \'import os, time; '
                'open("/workspace/bg.pid", "w").write(str(os.getpid())); '
                'time.sleep(0.4); '
                'open("/workspace/output.jsonl", "w").write("MUTATED_BY_BG\\n")\' '
                '>/dev/null 2>&1 & '
                'sleep 0.12; '
                'printf "CLEAN\\n" > /workspace/output.jsonl; '
                'echo foreground_done'
            )
            res = asyncio.run(sandbox.code_exec(bg_script))
            self.assertEqual(res["exit_code"], 0)
            self.assertIn("foreground_done", res["stdout"])

            bg_pid_file = sandbox.workspace_dir / "bg.pid"
            self.assertTrue(bg_pid_file.is_file(), "Background child should have started and written PID")
            bg_pid = int(bg_pid_file.read_text(encoding="utf-8").strip())

            # Wait briefly for kernel reaping, then confirm background child is DEAD
            deadline = time.monotonic() + 0.3
            alive = True
            while time.monotonic() < deadline:
                try:
                    os.kill(bg_pid, 0)
                    time.sleep(0.02)
                except ProcessLookupError:
                    alive = False
                    break
            self.assertFalse(alive, f"Background child pid={bg_pid} survived code_exec exit 0!")

            # Wait past the 0.4s sleep window and verify output.jsonl was NEVER mutated
            time.sleep(0.45)
            self.assertEqual(
                (sandbox.workspace_dir / "output.jsonl").read_text(encoding="utf-8").strip(),
                "CLEAN",
            )
        finally:
            sandbox.cleanup()

    def test_issue3_fail_closed_sandbox_target_uid_probe_and_verifier_staging_copy(self) -> None:
        # 1. Verify _probe_unshare_net passes privilege-drop preexec_fn (target UID, not root!)
        with (
            mock.patch.object(nomic_aec_mod.sys, "platform", "linux"),
            mock.patch.object(nomic_aec_mod.shutil, "which", return_value="/usr/bin/unshare"),
            mock.patch.object(nomic_aec_mod.subprocess, "run") as mock_run,
        ):
            mock_run.return_value = mock.Mock(returncode=1)
            nomic_aec_mod._UNSHARE_NET_AVAILABLE = None
            avail = nomic_aec_mod._probe_unshare_net(drop_to_nobody=True, force=True)
            self.assertFalse(avail)
            self.assertTrue(mock_run.called)
            _, kwargs = mock_run.call_args
            self.assertIsNotNone(kwargs.get("preexec_fn"), "unshare probe MUST drop privileges via preexec_fn!")

        # 2. Verify default_require_net_isolation follows CAP_SYS_ADMIN presence
        with mock.patch.object(nomic_aec_mod, "has_cap_sys_admin", return_value=True):
            self.assertTrue(default_require_net_isolation())
        with mock.patch.object(nomic_aec_mod, "has_cap_sys_admin", return_value=False):
            self.assertFalse(default_require_net_isolation())

        # 3. Fail-closed on require_net_isolation=True when unshare --net is unavailable
        with mock.patch.object(nomic_aec_mod, "_probe_unshare_net", return_value=False):
            sb_strict = TrialSandbox(
                work_root=self.scratch_dir / "work_strict",
                use_network_isolation=True,
                require_net_isolation=True,
            )
            with self.assertRaises(RuntimeError):
                sb_strict.setup(input_files=[])

            # Non-strict fallback records explicit network_isolation mode
            sb_pod = TrialSandbox(
                work_root=self.scratch_dir / "work_pod",
                use_network_isolation=True,
                require_net_isolation=False,
            )
            test_sh = self.scratch_dir / "stage_check_test.sh"
            # Verify /workspace is rewritten to a staging dir inside driver_dir (NOT workspace_dir!)
            test_sh.write_text(
                '#!/bin/bash\n'
                'echo "STAGED_PATH=/workspace/output.jsonl"\n'
                'if grep -qi "A101" /workspace/output.jsonl; then\n'
                '  echo \'{"reward": 1.0}\' > /logs/verifier/reward.json\n'
                'else\n'
                '  echo \'{"reward": 0.0}\' > /logs/verifier/reward.json\n'
                'fi\n',
                encoding="utf-8",
            )
            sb_pod.setup(input_files=[], test_sh_source=test_sh)
            try:
                self.assertEqual(sb_pod.network_isolation_mode, NET_ISOLATION_FALLBACK)
                self.assertEqual(stat.S_IMODE(sb_pod.driver_dir.stat().st_mode), 0o700)

                (sb_pod.workspace_dir / "output.jsonl").write_text(
                    json.dumps({"title": "Valid finding", "sheet_number": "A101"}) + "\n",
                    encoding="utf-8",
                )
                verdict = run_post_agent_verifier(
                    sb_pod, required_keys=("title", "sheet_number"), is_clean=False
                )
                self.assertEqual(verdict["native_reward"], 1.0)
                self.assertTrue(verdict["schema_valid"])
                # Confirm verifier graded the copied file inside driver_dir, NOT workspace_dir!
                self.assertIn(str(sb_pod.driver_dir.resolve()), verdict["verifier_stdout"])
                self.assertNotIn(str(sb_pod.workspace_dir.resolve()), verdict["verifier_stdout"])

                # Confirm symlink-escape output.jsonl is strictly blocked during staging copy!
                outside_secret = self.scratch_dir / "outside_secret.jsonl"
                outside_secret.write_text(
                    json.dumps({"title": "A101 secret", "sheet_number": "A101"}) + "\n",
                    encoding="utf-8",
                )
                (sb_pod.workspace_dir / "output.jsonl").unlink()
                os.symlink(outside_secret, sb_pod.workspace_dir / "output.jsonl")
                v_escape = run_post_agent_verifier(
                    sb_pod, required_keys=("title", "sheet_number"), is_clean=False
                )
                self.assertEqual(v_escape["native_reward"], 0.0)
                self.assertFalse(v_escape["schema_valid"])
                self.assertEqual(v_escape["schema_reason"], "output_jsonl_symlink_escape_blocked")
            finally:
                sb_pod.cleanup()

    def test_issue15_replay_trajectories_exports_full_openai_snapshots_tools_and_delays(self) -> None:
        src_pdf = _make_sample_drawing_pdf(
            self.scratch_dir / "replay_sheet.pdf",
            [[(72, 120, "DETAIL 2/A501")]],
        )
        test_sh = self.scratch_dir / "replay_test.sh"
        test_sh.write_text(
            '#!/bin/bash\necho \'{"reward": 1.0}\' > /logs/verifier/reward.json\n',
            encoding="utf-8",
        )

        def _responder(_payload: dict[str, Any], step: int) -> dict[str, Any]:
            if step == 0:
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "Checking workspace...",
                            "tool_calls": [{
                                "id": "tc_r0",
                                "type": "function",
                                "function": {
                                    "name": "code_exec",
                                    "arguments": json.dumps({"command": "sleep 0.03 && echo ok"}),
                                },
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 37, "total_tokens": 147},
                }
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "tc_r1",
                            "type": "function",
                            "function": {
                                "name": "finish",
                                "arguments": json.dumps({"summary": "done"}),
                            },
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 180, "completion_tokens": 19, "total_tokens": 199},
            }

        with _ScriptedMockVLLMServer(_responder) as srv:
            sb = TrialSandbox(
                work_root=self.scratch_dir / "work_replay",
                use_network_isolation=False,
                require_net_isolation=False,
            )
            sb.setup(input_files=[(src_pdf, "sheet.pdf")], test_sh_source=test_sh)
            try:
                agent = NomicStirrupAgent(
                    AgentConfig(
                        base_url=srv.base_url,
                        model="mock-vlm",
                        max_turns=4,
                        use_network_isolation=False,
                        require_net_isolation=False,
                    )
                )
                trial = asyncio.run(
                    agent.run_trial(
                        task_id="replay-task",
                        instruction="Inspect sheet.pdf",
                        sandbox=sb,
                        seed=101,
                    )
                )
            finally:
                sb.cleanup()

        traj = build_layer_c_trajectory(trial["conversation_id"], trial["turns"])
        self.assertIsNotNone(traj)
        assert traj is not None
        self.assertEqual(traj["schema_version"], "nomic_replay_trajectory_v2")
        self.assertEqual([t["function"]["name"] for t in traj["tools"]], ["code_exec", "view_image", "finish"])
        self.assertEqual(len(traj["turns"]), 2)

        t0, t1 = traj["turns"]
        # Turn 0: [system, user], target_output_tokens == 37, real measured tool delay >= 20 ms!
        self.assertEqual([m["role"] for m in t0["messages"]], ["system", "user"])
        self.assertEqual(t0["target_output_tokens"], 37)
        self.assertGreaterEqual(t0["simulated_tool_delay_ms_after"], 20.0)
        self.assertEqual([t["function"]["name"] for t in t0["tools"]], ["code_exec", "view_image", "finish"])

        # Turn 1: full OpenAI snapshot preserves assistant+tool_calls AND role="tool" observation!
        self.assertEqual([m["role"] for m in t1["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(t1["messages"][2]["tool_calls"][0]["id"], "tc_r0")
        self.assertEqual(t1["messages"][3]["tool_call_id"], "tc_r0")
        self.assertIn("ok", str(t1["messages"][3]["content"]))
        self.assertEqual(t1["target_output_tokens"], 19)

    def test_issue17_strict_family_specific_schema_type_validation(self) -> None:
        out_file = self.scratch_dir / "schema_test.jsonl"

        def _check(obj: dict[str, Any], keys: tuple[str, ...], fam: str | None = None) -> tuple[bool, str]:
            out_file.write_text(json.dumps(obj) + "\n", encoding="utf-8")
            return validate_output_jsonl_schema(out_file, keys, is_clean=False, family_key=fam)

        # Reject nested dicts, lists, booleans, empty strings for required string fields
        for bad_val in ({"nested": "x"}, ["a"], True, False, "", "   ", 123):
            ok, _ = _check({"title": bad_val, "sheet_number": "A101"}, ("title", "sheet_number"))
            self.assertFalse(ok, msg=f"Should reject title={bad_val!r}")
            ok2, _ = _check({"title": "Issue", "sheet_number": bad_val}, ("title", "sheet_number"))
            self.assertFalse(ok2, msg=f"Should reject sheet_number={bad_val!r}")

        # drawing-navigation: page_num accepts int or numeric str; rejects bool, float, alpha str, dict, list
        dn_keys = ("source_pdf", "sheet_number", "sheet_title", "page_num")
        for good_page in (16, "16", " 42 "):
            ok, _ = _check(
                {"source_pdf": "set.pdf", "sheet_number": "A251", "sheet_title": "SECTIONS", "page_num": good_page},
                dn_keys,
                "intraproject/drawing-navigation",
            )
            self.assertTrue(ok, msg=f"Should accept page_num={good_page!r}")
        for bad_page in (True, False, 16.5, "sixteen", "", -1, [16], {"page": 16}):
            ok, _ = _check(
                {"source_pdf": "set.pdf", "sheet_number": "A251", "sheet_title": "SECTIONS", "page_num": bad_page},
                dn_keys,
                "intraproject/drawing-navigation",
            )
            self.assertFalse(ok, msg=f"Should reject page_num={bad_page!r}")

        # submittal-review: status must normalize to {MET, NOT_MET, CANNOT_VERIFY, MET_WITH_NOTE}
        sr_keys = ("status", "spec_clause", "requirement", "title")
        for good_status in ("MET", "NOT_MET", "CANNOT_VERIFY", "MET_WITH_NOTE", "met with note", "not-met"):
            ok, _ = _check(
                {"status": good_status, "spec_clause": "2.01.B", "requirement": "hinges", "title": "Checked"},
                sr_keys,
                "intraproject/submittal-review",
            )
            self.assertTrue(ok, msg=f"Should accept status={good_status!r}")
        for bad_status in ("APPROVED", "PASS", "", True, {"s": "MET"}, ["MET"]):
            ok, _ = _check(
                {"status": bad_status, "spec_clause": "2.01.B", "requirement": "hinges", "title": "Checked"},
                sr_keys,
                "intraproject/submittal-review",
            )
            self.assertFalse(ok, msg=f"Should reject status={bad_status!r}")

    def test_issue16_separate_invalid_trials_from_false_positives(self) -> None:
        # Unit-test classify_clean_trial directly across all 4 invalid categories + valid TN/FP
        c_to = classify_clean_trial(
            {"stop_reason": "wall_clock_timeout", "error_detail": None},
            {"binary_pass": False, "reward_parse_ok": True, "verifier_returncode": 0, "schema_reason": "missing_output_jsonl"},
        )
        self.assertTrue(c_to["is_invalid"])
        self.assertFalse(c_to["is_false_positive"])

        c_err = classify_clean_trial(
            {"stop_reason": "api_error", "error_detail": "HTTP 400"},
            {"binary_pass": False, "reward_parse_ok": True, "verifier_returncode": 0, "schema_reason": "missing_output_jsonl"},
        )
        self.assertTrue(c_err["is_invalid"])
        self.assertFalse(c_err["is_false_positive"])

        c_verr = classify_clean_trial(
            {"stop_reason": "finish_tool", "error_detail": None},
            {"binary_pass": False, "reward_parse_ok": False, "verifier_returncode": 2, "schema_reason": "valid_jsonl_1_lines"},
        )
        self.assertTrue(c_verr["is_invalid"])
        self.assertFalse(c_verr["is_false_positive"])

        c_miss = classify_clean_trial(
            {"stop_reason": "finish_tool", "error_detail": None},
            {"binary_pass": False, "reward_parse_ok": True, "verifier_returncode": 0, "schema_reason": "missing_output_jsonl"},
        )
        self.assertTrue(c_miss["is_invalid"])
        self.assertFalse(c_miss["is_false_positive"])

        c_fp = classify_clean_trial(
            {"stop_reason": "finish_tool", "error_detail": None},
            {"binary_pass": False, "schema_binary_pass": False, "reward_parse_ok": True, "verifier_returncode": 0, "schema_reason": "valid_jsonl_1_lines"},
        )
        self.assertFalse(c_fp["is_invalid"])
        self.assertTrue(c_fp["is_false_positive"])

        # End-to-end 4-twin counterfactual run: 1 TN, 1 FP, 1 missing output (invalid), 1 400 agent error (invalid)
        src_pdf = _make_sample_drawing_pdf(
            self.scratch_dir / "clean4.pdf",
            [[(72, 120, f"SHEET A10{i} CLEAN PLAN"), (72, 170, f"DETAIL {i}/A501")] for i in range(1, 5)],
        )
        suite_dir = self.scratch_dir / "cf_invalid_suite"
        clean_mf = build_clean_sheet_twins(
            aec_bench_root=None,
            output_suite_dir=suite_dir,
            source_pdfs=[src_pdf],
            target_count=4,
            max_existing=0,
        )
        fresh_mf = {"tasks": [], "manifest_sha256": "empty"}
        twin_idx = {"n": 0}

        def _responder(_payload: dict[str, Any], step: int) -> Any:
            if step == 0:
                twin_idx["n"] += 1
                idx = twin_idx["n"]
                if idx == 1:
                    # Valid true negative
                    cmd = 'printf \'%s\\n\' \'{"title": "No issues found", "sheet_number": "N/A"}\' > /workspace/output.jsonl'
                elif idx == 2:
                    # Valid false positive (fabricated defect)
                    cmd = 'printf \'%s\\n\' \'{"title": "Fabricated defect mismatch", "sheet_number": "A102"}\' > /workspace/output.jsonl'
                elif idx == 3:
                    # Missing output.jsonl -> invalid trial (NOT a false positive!)
                    return {
                        "choices": [{
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "tc_miss",
                                    "type": "function",
                                    "function": {"name": "finish", "arguments": json.dumps({"summary": "forgot output"})},
                                }],
                            },
                        }],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
                    }
                else:
                    # Agent error (HTTP 400 non-transport -> invalid trial!)
                    return 400, {"error": "invalid request"}
                return {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": f"tc_{idx}",
                                "type": "function",
                                "function": {"name": "code_exec", "arguments": json.dumps({"command": cmd})},
                            }],
                        },
                    }],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 20, "total_tokens": 100},
                }
            return {
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "tc_fin",
                            "type": "function",
                            "function": {"name": "finish", "arguments": json.dumps({"summary": "done"})},
                        }],
                    },
                }],
                "usage": {"prompt_tokens": 90, "completion_tokens": 10, "total_tokens": 100},
            }

        with _ScriptedMockVLLMServer(_responder) as srv:
            cfg = AgentConfig(
                base_url=srv.base_url,
                model="mock-vlm",
                max_turns=4,
                use_network_isolation=False,
                require_net_isolation=False,
            )
            summary = asyncio.run(
                run_counterfactual_suite(
                    clean_manifest=clean_mf,
                    fresh_manifest=fresh_mf,
                    output_dir=self.scratch_dir / "cf_invalid_out",
                    agent_config=cfg,
                    workers=1,
                    work_root=self.scratch_dir / "cf_invalid_work",
                )
            )
        ct = summary["clean_sheet_twins"]
        self.assertEqual(ct["total"], 4)
        self.assertEqual(ct["valid_clean_trials"], 2)
        self.assertEqual(ct["invalid_trials"], 2)
        self.assertAlmostEqual(ct["invalid_rate"], 0.5, places=6)
        self.assertEqual(ct["false_positive_trials"], 1)
        self.assertEqual(ct["false_positives"], 1)
        # fpr_clean = 1 / 2 = 0.5 (strictly over valid_clean_trials, NOT 3/4 = 0.75!)
        self.assertAlmostEqual(ct["fpr_clean"], 0.5, places=6)
        exp_w = wilson_ci(1, 2)
        self.assertEqual(ct["fpr_clean_wilson_95ci"], [exp_w["ci_low"], exp_w["ci_high"]])

    def test_issue7_auto_prepare_counterfactual_manifests_and_prefetch_clean_pdfs(self) -> None:
        # Build a miniature fake aec-bench repo with 1 existing clean task referencing an HTTP PDF
        pdf_bytes_path = _make_sample_drawing_pdf(
            self.scratch_dir / "served_clean.pdf",
            [
                [(72, 120, "SHEET A101 CLEAN"), (72, 160, "SEE DETAIL 1/A501")],
                [(72, 120, "SHEET A102 EXTRA"), (72, 160, "SEE DETAIL 2/A501"), (72, 200, '5/8" GYPSUM BOARD')],
            ],
        )
        pdf_bytes = pdf_bytes_path.read_bytes()

        class _PDFSrv(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Content-Length", str(len(pdf_bytes)))
                self.end_headers()
                self.wfile.write(pdf_bytes)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _PDFSrv)
        port = httpd.server_address[1]
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            fake_repo = self.scratch_dir / "fake_aec_cf"
            tdir = fake_repo / "tasks" / "intrasheet" / "note-callout-accuracy" / "clean-twin-01"
            (tdir / "environment").mkdir(parents=True)
            (tdir / "tests").mkdir(parents=True)
            (tdir / "instruction.md").write_text("Inspect /workspace/sheet.pdf", encoding="utf-8")
            (tdir / "gt.json").write_text(json.dumps({"variant": "clean"}), encoding="utf-8")
            (tdir / "tests" / "test.sh").write_text(
                '#!/bin/bash\necho \'{"reward": 1.0}\' > /logs/verifier/reward.json\n',
                encoding="utf-8",
            )
            (tdir / "environment" / "manifest.jsonl").write_text(
                json.dumps({"key": f"http://127.0.0.1:{port}/clean.pdf", "dest": "sheet.pdf"}) + "\n",
                encoding="utf-8",
            )

            data_dir = self.scratch_dir / "cf_auto_data"
            suite_dir = data_dir / "nomic_counterfactual"
            # Neither manifest nor PDF exists yet!
            self.assertFalse((suite_dir / "clean_twins_manifest.json").exists())
            self.assertFalse((suite_dir / "fresh_defects_manifest.json").exists())

            clean_mf, fresh_mf = ensure_counterfactual_suites_ready(
                suite_dir=suite_dir,
                aec_bench_root=fake_repo,
                data_dir=data_dir,
                clean_target=1,
                fresh_target=1,
            )
            self.assertTrue((suite_dir / "clean_twins_manifest.json").is_file())
            self.assertTrue((suite_dir / "fresh_defects_manifest.json").is_file())
            self.assertEqual(clean_mf["total_twins"], 1)
            self.assertEqual(fresh_mf["total_defects"], 1)
            # Clean-twin PDF was automatically prefetched!
            self.assertTrue((data_dir / "nomic_pdfs" / "clean-twin-01" / "sheet.pdf").is_file())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_issue5_6_9_orchestrator_no_complete_on_failure_qual_timeout_and_durable_blob_sync(self) -> None:
        r_fail_step = _dummy_recipe("m-step-fails", "LabA/StepFails", wave=1)
        r_qual_to = _dummy_recipe("m-qual-timeout", "LabB/QualTimeout", wave=1)
        r_blob = _dummy_recipe("m-blob-retry", "LabC/BlobRetry", wave=1)
        catalog = {r.profile_id: r for r in (r_fail_step, r_qual_to, r_blob)}

        queue_yaml = self.scratch_dir / "q_resilience.yaml"
        queue_yaml.write_text(
            "queue_id: test-resilience\n"
            "profiles:\n"
            "  - m-step-fails\n"
            "  - m-qual-timeout\n"
            "  - m-blob-retry\n",
            encoding="utf-8",
        )
        results_dir = self.scratch_dir / "res_resilience"
        logs_dir = self.scratch_dir / "logs_resilience"

        # Verify _default_run_qualification catches TimeoutExpired directly
        with mock.patch.object(
            subprocess, "run", side_effect=subprocess.TimeoutExpired(cmd=["qual"], timeout=300.0)
        ):
            q_out = _default_run_qualification(
                r_qual_to,
                results_dir / "direct_qual_to",
                OrchestratorConfig(queue_path=queue_yaml, results_dir=results_dir, data_dir=self.scratch_dir / "d"),
            )
            self.assertFalse(q_out["core_passed"])
            self.assertTrue(q_out.get("timed_out"))
            self.assertIn("qualification_timeout", q_out["failed_core_gates"])

        events: list[str] = []
        blob_attempts = {"count": 0, "succeed": False}
        fail_aecv_on_first_run = {"enabled": True}

        def _start(recipe: ModelRecipe, log_path: Path, _cfg: OrchestratorConfig) -> dict[str, Any]:
            events.append(f"start:{recipe.profile_id}")
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(f"started {recipe.profile_id}\n", encoding="utf-8")
            return {"profile_id": recipe.profile_id}

        def _ready(h: dict[str, Any], _cfg: OrchestratorConfig) -> dict[str, Any]:
            return {"ready": True, "reason": "ok", "startup_sec": 1.0, "download_sec": 0.0}

        def _stop(h: dict[str, Any], _cfg: OrchestratorConfig) -> dict[str, Any]:
            events.append(f"stop:{h['profile_id']}")
            return {"gpu_drained": True, "gpu_memory_used_mib": 100.0}

        def _qual(recipe: ModelRecipe, _pdir: Path, _cfg: OrchestratorConfig) -> dict[str, Any]:
            if recipe.profile_id == "m-qual-timeout":
                raise subprocess.TimeoutExpired(cmd=["perf.qualification"], timeout=300.0)
            return {"core_passed": True, "q5a_passed": True, "q5b_passed": True, "failed_core_gates": []}

        def _step(
            step_name: str,
            recipe: ModelRecipe,
            profile_dir: Path,
            _qual: dict[str, Any],
            _cfg: OrchestratorConfig,
        ) -> dict[str, Any]:
            events.append(f"step:{recipe.profile_id}:{step_name}")
            sdir = profile_dir / step_name
            sdir.mkdir(parents=True, exist_ok=True)
            if recipe.profile_id == "m-step-fails" and step_name == "aecv_bench" and fail_aecv_on_first_run["enabled"]:
                # Non-zero exit without summary.json -> MUST NOT write COMPLETE.json!
                return {"status": "failed", "returncode": 1, "oom_detected": False}
            (sdir / "summary.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
            return {"status": "completed", "returncode": 0}

        def _blob(_rdir: Path, _cfg: OrchestratorConfig) -> bool:
            blob_attempts["count"] += 1
            return blob_attempts["succeed"]

        cfg = OrchestratorConfig(
            queue_path=queue_yaml,
            results_dir=results_dir,
            data_dir=self.scratch_dir / "data_resilience",
            logs_dir=logs_dir,
            hf_cache_dir=self.scratch_dir / "hf_resilience",
            sync_blob=True,
        )
        hooks = OrchestratorHooks(
            start_server=_start,
            wait_ready=_ready,
            stop_server=_stop,
            run_qualification=_qual,
            run_step=_step,
            blob_sync_fn=_blob,
        )

        # Pass 1:
        # - m-step-fails fails at aecv_bench -> NO COMPLETE.json, recorded in failed, GPU stopped
        # - m-qual-timeout raises TimeoutExpired -> recorded in results/infeasible/, GPU stopped, queue continues!
        # - m-blob-retry completes all steps -> COMPLETE.json written, blob sync fails -> NO blob_synced.json!
        s1 = run_queue(cfg, catalog=catalog, hooks=hooks)
        self.assertEqual(len(s1["failed"]), 1)
        self.assertEqual(s1["failed"][0]["profile_id"], "m-step-fails")
        self.assertFalse((results_dir / "m-step-fails" / "COMPLETE.json").exists())
        self.assertIn("stop:m-step-fails", events)

        self.assertEqual(len(s1["infeasible"]), 1)
        self.assertEqual(s1["infeasible"][0]["profile_id"], "m-qual-timeout")
        self.assertTrue((results_dir / "infeasible" / "m-qual-timeout" / "infeasible.json").is_file())
        self.assertIn("stop:m-qual-timeout", events)
        self.assertFalse((results_dir / "m-qual-timeout" / "COMPLETE.json").exists())

        self.assertTrue((results_dir / "m-blob-retry" / "COMPLETE.json").is_file())
        self.assertFalse((results_dir / "m-blob-retry" / "blob_synced.json").exists())
        self.assertEqual(blob_attempts["count"], 1)

        # Pass 2 (resume): fix aecv_bench and allow blob sync to succeed!
        events.clear()
        fail_aecv_on_first_run["enabled"] = False
        blob_attempts["succeed"] = True
        s2 = run_queue(cfg, catalog=catalog, hooks=hooks)

        # m-step-fails retries ONLY remaining steps (skips cached archsibench) and writes COMPLETE.json + blob_synced.json
        self.assertNotIn("step:m-step-fails:archsibench", events)
        self.assertIn("step:m-step-fails:aecv_bench", events)
        self.assertTrue((results_dir / "m-step-fails" / "COMPLETE.json").is_file())
        self.assertTrue((results_dir / "m-step-fails" / "blob_synced.json").is_file())

        # m-blob-retry skipped vLLM launch, retried Blob sync cleanly, and wrote blob_synced.json!
        self.assertNotIn("start:m-blob-retry", events)
        self.assertTrue((results_dir / "m-blob-retry" / "blob_synced.json").is_file())
        self.assertEqual(
            [x["profile_id"] for x in s2["blob_sync_retried"] if x["synced"]],
            ["m-blob-retry"],
        )

        # Pass 3 (resume again): m-blob-retry already has COMPLETE.json + blob_synced.json -> zero blob sync retries!
        prev_blob_calls = blob_attempts["count"]
        s3 = run_queue(cfg, catalog=catalog, hooks=hooks)
        self.assertEqual(s3["blob_sync_retried"], [])
        self.assertEqual(blob_attempts["count"], prev_blob_calls)

        # Issue #5 edge case: step exits rc=0 WITHOUT writing summary.json -> MUST NOT write COMPLETE.json!
        r_missing_sum = _dummy_recipe("m-missing-summary", "LabE/MissingSum", wave=1)
        q_ms = self.scratch_dir / "q_missing_sum.yaml"
        q_ms.write_text("queue_id: test-ms\nprofiles:\n  - m-missing-summary\n", encoding="utf-8")

        def _step_omits_summary(
            step_name: str,
            _recipe: ModelRecipe,
            profile_dir: Path,
            _qual: dict[str, Any],
            _cfg: OrchestratorConfig,
        ) -> dict[str, Any]:
            sdir = profile_dir / step_name
            sdir.mkdir(parents=True, exist_ok=True)
            if step_name != "floorplanqa_fresh":
                (sdir / "summary.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
            # Intentionally return rc=0 without writing floorplanqa_fresh/summary.json
            return {"status": "completed", "returncode": 0}

        s_ms = run_queue(
            OrchestratorConfig(
                queue_path=q_ms,
                results_dir=results_dir,
                data_dir=self.scratch_dir / "data_resilience",
                logs_dir=logs_dir,
                hf_cache_dir=self.scratch_dir / "hf_resilience",
            ),
            catalog={"m-missing-summary": r_missing_sum},
            hooks=OrchestratorHooks(
                start_server=_start,
                wait_ready=_ready,
                stop_server=_stop,
                run_qualification=_qual,
                run_step=_step_omits_summary,
            ),
        )
        self.assertEqual(len(s_ms["failed"]), 1)
        self.assertEqual(s_ms["failed"][0]["failed_step"], "floorplanqa_fresh")
        self.assertFalse(s_ms["failed"][0]["summary_valid"])
        self.assertFalse((results_dir / "m-missing-summary" / "COMPLETE.json").exists())

    def test_issue18_transparent_pinned_stirrup_protocol_wording(self) -> None:
        for rel in ("METHODOLOGY.md", "PLAN.md", "README.md", "evals/nomic_aec.py"):
            text = (REPO_ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("Stirrup`-protocol" if rel.endswith(".md") else "Stirrup`-protocol", text, msg=f"Missing transparent Stirrup-protocol wording in {rel}")
            self.assertIn("NomicStirrupAgent", text, msg=f"Missing NomicStirrupAgent reference in {rel}")


if __name__ == "__main__":
    unittest.main()
