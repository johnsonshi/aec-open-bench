"""Unit and local HTTP/1.1 mock integration tests for recipes/, infra/aks/, and perf/."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import yaml

from perf import json_loads
from perf.qualification import make_synthetic_floorplan_png, run_qualification
from perf.run_perf_suite import (
    DEFAULT_PRICING_PATH,
    PerfSuiteConfig,
    build_cost_tables,
    compute_cost_per_100_tasks,
    compute_cost_per_1m_output_tokens,
    compute_gpu_sec_per_task,
    compute_throughput_per_kw,
    load_azure_pricing,
    load_trajectories_jsonl,
    run_layer_c,
    run_perf_suite,
)
from perf.sse_client import CLIENT_ID, DirectSSEClient, analyze_sse_reads
from perf.telemetry import (
    LEGACY_POWER_FIELD,
    POWER_FIELD,
    NvidiaTelemetryCollector,
    TelemetrySample,
    load_telemetry_jsonl,
    parse_nvidia_csv_line,
    reduce_telemetry_samples,
)
from recipes.loader import (
    QUEUES_DIR,
    RecipeValidationError,
    build_vllm_command,
    load_catalog,
    load_queue,
    load_recipe,
    validate_recipe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_ROOT = REPO_ROOT / ".scratch" / "test_perf_runs"


class _MockOpenAIServer:
    """Local HTTP/1.1 OpenAI-compatible SSE mock server for deterministic tests."""

    def __init__(
        self,
        *,
        served_model_id: str = "qwen3.8-27b-thinking",
        max_model_len: int = 65536,
        q3_inline_tag: str | None = None,
        q3_structured_reasoning: bool = True,
        support_tool_calls: bool = True,
        support_ignore_eos: bool = True,
        chunk_delay_s: float = 0.005,
        reasoning_delay_s: float = 0.02,
        fail_after_concurrency: int | None = None,
    ) -> None:
        self.served_model_id = served_model_id
        self.max_model_len = max_model_len
        self.q3_inline_tag = q3_inline_tag
        self.q3_structured_reasoning = q3_structured_reasoning
        self.support_tool_calls = support_tool_calls
        self.support_ignore_eos = support_ignore_eos
        self.chunk_delay_s = chunk_delay_s
        self.reasoning_delay_s = reasoning_delay_s
        self.fail_after_concurrency = fail_after_concurrency
        self._lock = threading.Lock()
        self._inflight = 0
        self.received_payloads: list[dict[str, Any]] = []
        self.received_timestamps_ns: list[int] = []
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        assert self._httpd is not None
        host, port = self._httpd.server_address
        return f"http://{host}:{port}/v1"

    def start(self) -> _MockOpenAIServer:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, body: dict[str, Any]) -> None:
                raw = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def _write_sse_events(self, events: list[tuple[float, dict[str, Any]]]) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                for delay_s, payload in events:
                    if delay_s > 0:
                        time.sleep(delay_s)
                    frame = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": outer.served_model_id,
                                    "object": "model",
                                    "owned_by": "vllm",
                                    "max_model_len": outer.max_model_len,
                                }
                            ],
                        },
                    )
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length)
                req = json.loads(raw_body.decode("utf-8"))
                with outer._lock:
                    outer.received_payloads.append(req)
                    outer.received_timestamps_ns.append(time.monotonic_ns())
                    outer._inflight += 1
                    cur_inflight = outer._inflight

                try:
                    if outer.fail_after_concurrency is not None and cur_inflight > outer.fail_after_concurrency:
                        self._send_json(500, {"error": "simulated OOM"})
                        return

                    has_tools = bool(req.get("tools"))
                    ignore_eos = bool(req.get("ignore_eos"))
                    max_tokens = int(req.get("max_tokens", 64))

                    # Detect multimodal input (Q3 / Layer A / Layer B / Layer C)
                    has_image = False
                    for msg in req.get("messages", []):
                        content = msg.get("content")
                        if isinstance(content, list):
                            if any(isinstance(part, dict) and part.get("type") == "image_url" for part in content):
                                has_image = True

                    if has_tools and outer.support_tool_calls and not req.get("stream", True):
                        self._send_json(
                            200,
                            {
                                "id": "cmpl-tool",
                                "object": "chat.completion",
                                "model": outer.served_model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {
                                            "role": "assistant",
                                            "content": None,
                                            "tool_calls": [
                                                {
                                                    "id": "call_01",
                                                    "type": "function",
                                                    "function": {
                                                        "name": "measure_room_area",
                                                        "arguments": '{"room_id":"A-101","width_m":4.5,"length_m":6.0}',
                                                    },
                                                }
                                            ],
                                        },
                                        "finish_reason": "tool_calls",
                                    }
                                ],
                                "usage": {"prompt_tokens": 42, "completion_tokens": 18, "total_tokens": 60},
                            },
                        )
                        return

                    if has_tools and not outer.support_tool_calls and not req.get("stream", True):
                        self._send_json(
                            200,
                            {
                                "id": "cmpl-notool",
                                "object": "chat.completion",
                                "model": outer.served_model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": {"role": "assistant", "content": "I cannot call tools."},
                                        "finish_reason": "stop",
                                    }
                                ],
                                "usage": {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50},
                            },
                        )
                        return

                    if has_tools and outer.support_tool_calls:
                        events = [
                            (
                                outer.chunk_delay_s,
                                {
                                    "id": "cmpl-tool",
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "role": "assistant",
                                                "tool_calls": [
                                                    {
                                                        "index": 0,
                                                        "id": "call_01",
                                                        "type": "function",
                                                        "function": {
                                                            "name": "measure_room_area",
                                                            "arguments": '{"room_id":"A-101",',
                                                        },
                                                    }
                                                ],
                                            },
                                            "finish_reason": None,
                                        }
                                    ],
                                },
                            ),
                            (
                                outer.chunk_delay_s,
                                {
                                    "id": "cmpl-tool",
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {
                                                "tool_calls": [
                                                    {
                                                        "index": 0,
                                                        "function": {
                                                            "arguments": '"width_m":4.5,"length_m":6.0}',
                                                        },
                                                    }
                                                ]
                                            },
                                            "finish_reason": "tool_calls",
                                        }
                                    ],
                                },
                            ),
                            (
                                0.0,
                                {
                                    "id": "cmpl-tool",
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": 92,
                                        "completion_tokens": 18,
                                        "prompt_tokens_details": {"cached_tokens": 0},
                                    },
                                },
                            ),
                        ]
                        self._write_sse_events(events)
                        return

                    if ignore_eos:
                        if outer.support_ignore_eos:
                            comp_toks = max_tokens
                            fin = "length"
                        else:
                            comp_toks = 3
                            fin = "stop"
                        events = [
                            (
                                outer.chunk_delay_s,
                                {
                                    "id": "cmpl-eos",
                                    "choices": [{"index": 0, "delta": {"content": "OK "}, "finish_reason": None}],
                                },
                            ),
                            (
                                outer.chunk_delay_s,
                                {
                                    "id": "cmpl-eos",
                                    "choices": [{"index": 0, "delta": {"content": "continued."}, "finish_reason": fin}],
                                },
                            ),
                            (
                                0.0,
                                {
                                    "id": "cmpl-eos",
                                    "choices": [],
                                    "usage": {
                                        "prompt_tokens": 128,
                                        "completion_tokens": comp_toks,
                                        "prompt_tokens_details": {"cached_tokens": 16},
                                    },
                                },
                            ),
                        ]
                        self._write_sse_events(events)
                        return

                    events = []
                    if has_image and outer.q3_inline_tag == "kimi":
                        events.append(
                            (
                                outer.chunk_delay_s,
                                {
                                    "id": "cmpl-mm",
                                    "choices": [
                                        {"index": 0, "delta": {"content": "◁think▷checking walls"}, "finish_reason": None}
                                    ],
                                },
                            )
                        )
                        events.append(
                            (
                                outer.reasoning_delay_s,
                                {
                                    "id": "cmpl-mm",
                                    "choices": [
                                        {"index": 0, "delta": {"content": "◁/think▷2 rooms, 1 door."}, "finish_reason": "stop"}
                                    ],
                                },
                            )
                        )
                    elif outer.q3_structured_reasoning:
                        events.append(
                            (
                                outer.chunk_delay_s,
                                {
                                    "id": "cmpl-r",
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"reasoning_content": "Inspecting floorplan partitions..."},
                                            "finish_reason": None,
                                        }
                                    ],
                                },
                            )
                        )
                        events.append(
                            (
                                outer.reasoning_delay_s,
                                {
                                    "id": "cmpl-r",
                                    "choices": [
                                        {"index": 0, "delta": {"content": "Visible: 3 rooms and 1 door."}, "finish_reason": None}
                                    ],
                                },
                            )
                        )
                        events.append(
                            (
                                outer.chunk_delay_s,
                                {
                                    "id": "cmpl-r",
                                    "choices": [
                                        {"index": 0, "delta": {"content": " Compliant."}, "finish_reason": "stop"}
                                    ],
                                },
                            )
                        )
                    else:
                        events.append(
                            (
                                outer.chunk_delay_s,
                                {
                                    "id": "cmpl-plain",
                                    "choices": [
                                        {"index": 0, "delta": {"content": "A, S, M."}, "finish_reason": "stop"}
                                    ],
                                },
                            )
                        )

                    events.append(
                        (
                            0.0,
                            {
                                "id": "cmpl-u",
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": 256 if has_image else 48,
                                    "completion_tokens": min(max_tokens, 64),
                                    "prompt_tokens_details": {"cached_tokens": 32},
                                },
                            },
                        )
                    )
                    self._write_sse_events(events)
                finally:
                    with outer._lock:
                        outer._inflight -= 1

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


class TestRecipesAndQueues(unittest.TestCase):
    def test_catalog_loads_all_21_profiles_and_waves(self) -> None:
        catalog = load_catalog()
        self.assertEqual(len(catalog), 21)

        wave1 = [r for r in catalog.values() if r.wave == 1]
        wave2 = [r for r in catalog.values() if r.wave == 2]
        self.assertEqual(len(wave1), 12)
        self.assertEqual(len(wave2), 9)
        self.assertEqual(len({r.hf_repository for r in wave1}), 10)
        self.assertEqual(len({r.hf_repository for r in wave2}), 9)

        # Thinking + Non-Thinking paired profiles share exact pinned SHA
        self.assertTrue(catalog["qwen3.8-27b-thinking"].sampling.enable_thinking)
        self.assertFalse(catalog["qwen3.8-27b-non-thinking"].sampling.enable_thinking)
        self.assertEqual(
            catalog["qwen3.8-27b-thinking"].hf_revision,
            catalog["qwen3.8-27b-non-thinking"].hf_revision,
        )
        self.assertTrue(catalog["qwen3.6-35b-a3b-fp8-thinking"].sampling.enable_thinking)
        self.assertFalse(catalog["qwen3.6-35b-a3b-fp8-non-thinking"].sampling.enable_thinking)

        # Model-specific SM 8.0 flags
        self.assertIn("--generation-config", catalog["muse-glimmer-30b"].vllm_args)
        self.assertIn("--trust-remote-code", catalog["ernie-4.5-vl-28b-a3b-thinking"].vllm_args)
        self.assertIn("--enforce-eager", catalog["ernie-4.5-vl-28b-a3b-thinking"].vllm_args)
        self.assertIn('{"max_soft_tokens":1120}', catalog["gemma-4-31b-it"].vllm_args)
        self.assertIn('{"max_soft_tokens":1120}', catalog["gemma-4-26b-a4b-it"].vllm_args)
        self.assertIn('{"architectures":["DeepseekVLV2ForCausalLM"]}', catalog["deepseek-vl2"].vllm_args)
        self.assertTrue(catalog["llama-4-scout-w4a16"].reduced_context)
        self.assertEqual(catalog["llama-4-scout-w4a16"].max_model_len, 32768)
        self.assertTrue(catalog["glm-4.6v-awq-4bit"].reduced_context)
        self.assertEqual(catalog["glm-4.6v-awq-4bit"].max_model_len, 32768)

    def test_all_queues_cover_waves_and_pilot(self) -> None:
        catalog = load_catalog()
        pilot = load_queue("pilot", catalog=catalog)
        self.assertEqual(pilot.node_assignments["node0"], ("inkling-2-mini",))
        self.assertIn("qwen3.8-27b-thinking", pilot.node_assignments["node1"])

        w1_n0 = load_queue("wave1_node0", catalog=catalog)
        w1_n1 = load_queue("wave1_node1", catalog=catalog)
        w2_n0 = load_queue("wave2_node0", catalog=catalog)
        w2_n1 = load_queue("wave2_node1", catalog=catalog)

        expected_w1 = {pid for pid, r in catalog.items() if r.wave == 1}
        expected_w2 = {pid for pid, r in catalog.items() if r.wave == 2}
        self.assertEqual(set(w1_n0.profiles) | set(w1_n1.profiles), expected_w1)
        self.assertEqual(set(w1_n0.profiles) & set(w1_n1.profiles), set())
        self.assertEqual(set(w2_n0.profiles) | set(w2_n1.profiles), expected_w2)
        self.assertEqual(set(w2_n0.profiles) & set(w2_n1.profiles), set())
        self.assertEqual(len(list(QUEUES_DIR.glob("*.yaml"))), 5)

    def test_sm80_marlin_and_kv_enforcement(self) -> None:
        fp8_moe = load_recipe("qwen3.6-35b-a3b-fp8-thinking")
        minicpm = load_recipe("minicpm-v-4.7-35b-a3b-fp8")
        for rec in (fp8_moe, minicpm):
            argv, env = build_vllm_command(rec, base_env={})
            self.assertIn("--moe-backend", argv)
            self.assertEqual(argv[argv.index("--moe-backend") + 1], "marlin")
            self.assertEqual(env.get("VLLM_USE_DEEP_GEMM"), "0")
            self.assertIn("--no-enable-prefix-caching", argv)

        # Dropping --moe-backend marlin MUST fail validation
        stripped_args = tuple(a for a in fp8_moe.vllm_args if a not in ("--moe-backend", "marlin"))
        bad_moe = dataclasses.replace(fp8_moe, vllm_args=stripped_args)
        with self.assertRaises(RecipeValidationError):
            validate_recipe(bad_moe)

        # Dropping VLLM_USE_DEEP_GEMM=0 MUST fail validation
        bad_env = dataclasses.replace(fp8_moe, env={})
        with self.assertRaises(RecipeValidationError):
            validate_recipe(bad_env)

        # Enabling FP8 KV cache on SM 8.0 MUST fail validation
        bad_kv_args = tuple("fp8" if a == "auto" else a for a in fp8_moe.vllm_args)
        bad_kv = dataclasses.replace(fp8_moe, vllm_args=bad_kv_args)
        with self.assertRaises(RecipeValidationError):
            validate_recipe(bad_kv)

        # Enabling prefix caching on Inkling-2-Mini (apc_safe_sm80=False) MUST fail
        inkling = load_recipe("inkling-2-mini")
        with self.assertRaises(ValueError):
            build_vllm_command(inkling, enable_prefix_caching=True, base_env={})

        # Enabling prefix caching on APC-safe model switches flag cleanly
        qwen = load_recipe("qwen3.8-27b-thinking")
        argv_apc, _ = build_vllm_command(qwen, enable_prefix_caching=True, base_env={})
        self.assertIn("--enable-prefix-caching", argv_apc)
        self.assertNotIn("--no-enable-prefix-caching", argv_apc)

    def test_aks_pod_template_structure(self) -> None:
        pod = yaml.safe_load((REPO_ROOT / "infra" / "aks" / "pod_worker.tmpl.yaml").read_text(encoding="utf-8"))
        self.assertFalse(pod["spec"]["automountServiceAccountToken"])
        self.assertEqual(pod["metadata"]["labels"]["app.kubernetes.io/part-of"], "aec-open-bench")
        self.assertEqual(pod["spec"]["nodeSelector"]["kubernetes.io/hostname"], "__NODE__")
        self.assertEqual(pod["spec"]["imagePullSecrets"][0]["name"], "__PULL_SECRET__")
        container = pod["spec"]["containers"][0]
        self.assertEqual(container["resources"]["requests"]["cpu"], "16")
        self.assertEqual(container["resources"]["requests"]["memory"], "140Gi")
        self.assertEqual(container["resources"]["limits"]["memory"], "200Gi")
        self.assertEqual(container["resources"]["requests"]["nvidia.com/gpu"], "1")
        vols = {v["name"]: v for v in pod["spec"]["volumes"]}
        self.assertEqual(vols["dshm"]["emptyDir"]["sizeLimit"], "32Gi")
        self.assertEqual(vols["nvme"]["hostPath"]["path"], "/mnt/nvme")
        startup_cmd = container["args"][0]
        for token in (
            "poppler-utils",
            "jq",
            "pymupdf",
            "shapely",
            "--system-site-packages",
            "/mnt/nvme/aec-venv",
            "/mnt/nvme/results/cluster_image_digest.txt",
        ):
            self.assertIn(token, startup_cmd)
        self.assertEqual(container["imagePullPolicy"], "IfNotPresent")
        env_map = {e["name"]: e["value"] for e in container["env"]}
        self.assertEqual(env_map.get("BENCH_IMAGE_DIGEST"), "__IMAGE_DIGEST__")

    def test_inkling_and_tool_capable_recipes_have_valid_tool_parsers_and_safe_gemma4_template(self) -> None:
        catalog = load_catalog()

        # Inkling-2-Mini MUST enable native tool calling with the inkling parser for Q5a
        inkling = catalog["inkling-2-mini"]
        argv_inkling, _ = build_vllm_command(inkling, base_env={})
        self.assertIn("--enable-auto-tool-choice", argv_inkling)
        self.assertIn("--tool-call-parser", argv_inkling)
        self.assertEqual(argv_inkling[argv_inkling.index("--tool-call-parser") + 1], "inkling")
        self.assertIn("--reasoning-parser", argv_inkling)
        self.assertEqual(argv_inkling[argv_inkling.index("--reasoning-parser") + 1], "inkling")

        # Other tool-capable models verified from pinned HF chat templates
        expected_parsers = {
            "inkling-2-mini": "inkling",
            "minicpm-v-4.7-35b-a3b-fp8": "qwen3_coder",
            "step3-vl-10b": "hermes",
            "mimo-v2.6-distill-qwen-9b": "mimo",
            "gemma-4-31b-it": "gemma4",
            "gemma-4-26b-a4b-it": "gemma4",
            "qwen3.8-27b-thinking": "qwen3_coder",
            "qwen3.8-27b-non-thinking": "qwen3_coder",
            "qwen3.8-27b-fp8": "qwen3_coder",
            "qwen3.6-35b-a3b-fp8-thinking": "qwen3_coder",
            "qwen3.6-35b-a3b-fp8-non-thinking": "qwen3_coder",
            "qwen3.5-9b": "qwen3_coder",
            "muse-glimmer-30b": "muse_glimmer",
            "ernie-4.5-vl-28b-a3b-thinking": "ernie45",
            "glm-4.6v-flash": "glm45",
            "glm-4.6v-awq-4bit": "glm45",
            "llama-4-scout-w4a16": "llama4_pythonic",
            "ministral-3-14b-reasoning-2512": "mistral",
        }
        for pid, expected_parser in expected_parsers.items():
            rec = catalog[pid]
            self.assertIn("--enable-auto-tool-choice", rec.vllm_args, msg=f"{pid} missing --enable-auto-tool-choice")
            self.assertIn("--tool-call-parser", rec.vllm_args, msg=f"{pid} missing --tool-call-parser")
            self.assertEqual(
                rec.vllm_args[rec.vllm_args.index("--tool-call-parser") + 1],
                expected_parser,
                msg=f"{pid} unexpected tool-call-parser",
            )

        # Gemma 4 recipes must NOT rely on container-relative examples/tool_chat_template_gemma4.jinja
        for gemma_id in ("gemma-4-31b-it", "gemma-4-26b-a4b-it"):
            rec = catalog[gemma_id]
            self.assertNotIn("--chat-template", rec.vllm_args)

        # Validation rejects mismatched tool-call flags and fragile relative examples/*.jinja paths
        bad_missing_auto = dataclasses.replace(
            inkling,
            vllm_args=tuple(a for a in inkling.vllm_args if a != "--enable-auto-tool-choice"),
        )
        with self.assertRaises(RecipeValidationError):
            validate_recipe(bad_missing_auto)

        bad_gemma_template = dataclasses.replace(
            catalog["gemma-4-31b-it"],
            vllm_args=catalog["gemma-4-31b-it"].vllm_args
            + ("--chat-template", "examples/tool_chat_template_gemma4.jinja"),
        )
        with self.assertRaises(RecipeValidationError):
            validate_recipe(bad_gemma_template)


class TestAKSInfraScripts(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = SCRATCH_ROOT / f"aks_{self._testMethodName}"
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.fake_bin = self.work_dir / "bin"
        self.fake_bin.mkdir(parents=True, exist_ok=True)
        self.env_file = self.work_dir / "test.env"
        self.env_file.write_text(
            "\n".join(
                [
                    "BENCH_KUBE_CONTEXT=test-ctx",
                    "BENCH_NAMESPACE=default",
                    "BENCH_NODE_0=node-a100-0",
                    "BENCH_NODE_1=node-a100-1",
                    "BENCH_AZ_SUBSCRIPTION=00000000-0000-0000-0000-000000000000",
                    "BENCH_ACR_RG=test-acr-rg",
                    "BENCH_ACR_NAME=testacr",
                    "BENCH_ACR_LOGIN_SERVER=mypremiumacr.azurecr.io",
                    "BENCH_ACR_SCOPE_MAP=aec-open-bench-pull",
                    "BENCH_ACR_TOKEN=aec-open-bench-pull-tok",
                    "BENCH_PULL_SECRET=aec-open-bench-acr-pull",
                    "BENCH_VLLM_SOURCE_IMAGE=docker.io/vllm/vllm-openai:latest",
                    "BENCH_VLLM_IMAGE_REPO=vllm/vllm-openai",
                    "BENCH_VLLM_IMAGE_TAG=pinned-tag",
                ]
            )
            + "\n",
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)

    def _write_shim(self, name: str, script: str) -> Path:
        path = self.fake_bin / name
        path.write_text(script, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        return path

    def test_import_image_and_secret_checks_existing_secret_ownership_label_before_apply(self) -> None:
        script_path = REPO_ROOT / "infra" / "aks" / "import_image_and_secret.sh"
        script_text = script_path.read_text(encoding="utf-8")
        self.assertIn("app.kubernetes.io/part-of", script_text)

        digest = "sha256:" + ("a" * 64)
        log_file = self.work_dir / "calls.log"
        self._write_shim(
            "az",
            "#!/usr/bin/env bash\n"
            f'echo "az $*" >> "{log_file}"\n'
            'if [[ "$*" == *"repository show"* ]]; then\n'
            f'  echo "{digest}"\n'
            'elif [[ "$*" == *"token credential generate"* ]]; then\n'
            '  echo "fake-pull-token-pw"\n'
            "fi\n",
        )
        self._write_shim(
            "kubectl",
            "#!/usr/bin/env bash\n"
            f'echo "kubectl $*" >> "{log_file}"\n'
            'if [[ "$*" == *"get secret"* ]]; then\n'
            '  printf "%s" "${MOCK_EXISTING_SECRET_OUT:-}"\n'
            'elif [[ "$*" == *"create secret"* ]]; then\n'
            '  echo "apiVersion: v1\nkind: Secret\nmetadata:\n  name: aec-open-bench-acr-pull"\n'
            'elif [[ "$*" == *"apply -f -"* ]]; then\n'
            "  cat >/dev/null\n"
            "fi\n",
        )

        base_env = {
            **os.environ,
            "PATH": f"{self.fake_bin}:{os.environ.get('PATH', '')}",
            "ENV_FILE": str(self.env_file),
            "SKIP_IMPORT": "1",
        }

        # 1) Existing secret with NO part-of label MUST be refused non-zero BEFORE apply/az
        res_unlabeled = subprocess.run(
            ["bash", str(script_path)],
            env={**base_env, "MOCK_EXISTING_SECRET_OUT": "aec-open-bench-acr-pull|"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_unlabeled.returncode, 0)
        self.assertIn("app.kubernetes.io/part-of=aec-open-bench", res_unlabeled.stderr)
        calls_1 = log_file.read_text(encoding="utf-8")
        self.assertNotIn("apply -f -", calls_1)
        self.assertNotIn("az ", calls_1)

        # 2) Existing secret owned by ANOTHER app MUST also be refused non-zero
        log_file.write_text("", encoding="utf-8")
        res_other_owner = subprocess.run(
            ["bash", str(script_path)],
            env={**base_env, "MOCK_EXISTING_SECRET_OUT": "aec-open-bench-acr-pull|unrelated-app"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_other_owner.returncode, 0)
        self.assertNotIn("apply -f -", log_file.read_text(encoding="utf-8"))

        # 3) Existing secret owned by aec-open-bench succeeds and applies + labels
        log_file.write_text("", encoding="utf-8")
        res_owned = subprocess.run(
            ["bash", str(script_path)],
            env={**base_env, "MOCK_EXISTING_SECRET_OUT": "aec-open-bench-acr-pull|aec-open-bench"},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_owned.returncode, 0, msg=res_owned.stderr)
        calls_owned = log_file.read_text(encoding="utf-8")
        self.assertIn("apply -f -", calls_owned)
        self.assertIn("app.kubernetes.io/part-of=aec-open-bench", calls_owned)

        # 4) Secret does not exist yet -> succeeds and creates + labels
        log_file.write_text("", encoding="utf-8")
        res_new = subprocess.run(
            ["bash", str(script_path)],
            env={**base_env, "MOCK_EXISTING_SECRET_OUT": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_new.returncode, 0, msg=res_new.stderr)
        self.assertIn("apply -f -", log_file.read_text(encoding="utf-8"))

    def test_launch_pods_substitutes_immutable_sha256_digest_and_records_digest_file(self) -> None:
        script_path = REPO_ROOT / "infra" / "aks" / "launch_pods.sh"
        digest = "sha256:" + ("0123456789abcdef" * 4)
        az_log = self.work_dir / "az.log"
        applied_dir = self.work_dir / "applied"
        applied_dir.mkdir(parents=True, exist_ok=True)

        self._write_shim(
            "az",
            "#!/usr/bin/env bash\n"
            f'echo "$*" >> "{az_log}"\n'
            f'echo "{digest}"\n',
        )
        self._write_shim(
            "kubectl",
            "#!/usr/bin/env bash\n"
            'if [[ "$*" == *"apply -f -"* ]]; then\n'
            f'  idx=$(ls -1 "{applied_dir}" | wc -l | tr -d " ")\n'
            f'  cat > "{applied_dir}/pod_${{idx}}.yaml"\n'
            "fi\n",
        )

        env = {
            **os.environ,
            "PATH": f"{self.fake_bin}:{os.environ.get('PATH', '')}",
            "ENV_FILE": str(self.env_file),
        }
        res = subprocess.run(
            ["bash", str(script_path), "--no-wait"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

        # Verify ACR digest resolution command ran against repo:tag
        az_calls = az_log.read_text(encoding="utf-8")
        self.assertIn("acr repository show", az_calls)
        self.assertIn("vllm/vllm-openai:pinned-tag", az_calls)
        self.assertIn("--query digest", az_calls)

        # Verify BOTH applied pod manifests use immutable @sha256:... image, IfNotPresent, and record digest
        applied_files = sorted(applied_dir.glob("pod_*.yaml"))
        self.assertEqual(len(applied_files), 2)
        expected_image = f"mypremiumacr.azurecr.io/vllm/vllm-openai@{digest}"
        for manifest_path in applied_files:
            pod = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
            container = pod["spec"]["containers"][0]
            self.assertEqual(container["image"], expected_image)
            self.assertNotIn(":pinned-tag", container["image"])
            self.assertEqual(container["imagePullPolicy"], "IfNotPresent")
            env_map = {e["name"]: e["value"] for e in container["env"]}
            self.assertEqual(env_map["BENCH_IMAGE_DIGEST"], digest)
            self.assertIn("/mnt/nvme/results/cluster_image_digest.txt", container["args"][0])

        # Verify mutable --image override without @sha256: is rejected
        res_bad = subprocess.run(
            ["bash", str(script_path), "--no-wait", "--image", "mypremiumacr.azurecr.io/vllm/vllm-openai:latest"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(res_bad.returncode, 0)
        self.assertIn("@sha256:", res_bad.stderr)


class TestSSEClient(unittest.TestCase):
    def test_structured_reasoning_separates_ttft_and_ttfa_live_http(self) -> None:
        server = _MockOpenAIServer(chunk_delay_s=0.01, reasoning_delay_s=0.05).start()
        try:
            async def run() -> Any:
                async with DirectSSEClient(server.base_url) as client:
                    return await client.stream_chat_completion(
                        {
                            "model": server.served_model_id,
                            "messages": [{"role": "user", "content": "Count doors."}],
                            "max_tokens": 64,
                        }
                    )

            res = asyncio.run(run())
            self.assertIsNone(res.error)
            self.assertEqual(res.client_id, CLIENT_ID)
            self.assertTrue(res.structured_reasoning_present)
            self.assertIsNotNone(res.ttft_s)
            self.assertIsNotNone(res.ttfa_s)
            assert res.ttft_s is not None and res.ttfa_s is not None
            self.assertGreater(res.ttfa_s, res.ttft_s + 0.03)
            self.assertGreater(res.e2e_s, res.ttfa_s)
            self.assertEqual(res.finish_reason, "stop")
            self.assertEqual(res.prompt_tokens, 48)
            self.assertEqual(res.completion_tokens, 64)
            self.assertEqual(res.cached_tokens, 32)
            self.assertIn("Inspecting floorplan", res.reasoning_text)
            self.assertIn("Visible: 3 rooms", res.answer_text)
            self.assertIsNotNone(res.decode_tps)
            self.assertIsNotNone(res.output_tps)
        finally:
            server.stop()

    def test_inline_reasoning_tags_split_across_chunks(self) -> None:
        cases = [
            ("xml_think", ["<thi", "nk>plan step", "</thi", "nk>\n\n", "Final B"]),
            ("gemma4_channel", ["<|chan", "nel>thought check", "<chan", "nel|>", "Room 101"]),
            ("kimi_triangle_think", ["◁thi", "nk▷count", "◁/thi", "nk▷4 doors"]),
            ("inkling_content_thinking", ["<|content_think", "ing|>loop 3x", "<|end_mes", "sage|><|content_text|>", "Answer C"]),
            ("mistral_think", ["[THI", "NK]verify scale", "[/THI", "NK] 1:100"]),
        ]
        start_ns = 1_000_000_000
        for expected_style, pieces in cases:
            reads: list[tuple[int, bytes]] = []
            ts = start_ns
            for idx, piece in enumerate(pieces):
                ts += 100_000_000  # +0.1s per chunk
                chunk = {
                    "id": f"c-{idx}",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": piece},
                            "finish_reason": "stop" if idx == len(pieces) - 1 else None,
                        }
                    ],
                }
                # Mix CRLF and LF to verify line terminator normalization across reads
                sep = "\r\n\r\n" if idx % 2 == 0 else "\n\n"
                reads.append((ts, f"data: {json.dumps(chunk, ensure_ascii=False)}{sep}".encode("utf-8")))
            usage_chunk = {
                "id": "c-u",
                "choices": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            }
            reads.append((ts + 10_000_000, f"data: {json.dumps(usage_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8")))

            res = analyze_sse_reads(reads, request_start_ns=start_ns, request_end_ns=ts + 20_000_000)
            self.assertIn(expected_style, res.inline_reasoning_styles, msg=f"failed style {expected_style}")
            self.assertAlmostEqual(res.ttft_s or 0.0, 0.1, places=3)
            self.assertAlmostEqual(res.ttfa_s or 0.0, 0.1 * len(pieces), places=3)
            self.assertTrue(res.reasoning_text.strip(), msg=f"empty reasoning for {expected_style}")
            self.assertTrue(res.answer_text.strip(), msg=f"empty answer for {expected_style}")
            self.assertNotIn("<think>", res.answer_text)
            self.assertNotIn("◁think▷", res.answer_text)
            self.assertNotIn("[THINK]", res.answer_text)
            self.assertNotIn("<|content_text|>", res.answer_text)

    def test_delta_reasoning_alias_field_separates_ttft_and_ttfa(self) -> None:
        start_ns = 1_000_000_000
        reads = [
            (
                start_ns + 50_000_000,
                b'data: {"choices":[{"index":0,"delta":{"reasoning":"Step 1"},"finish_reason":null}]}\n\n',
            ),
            (
                start_ns + 250_000_000,
                b'data: {"choices":[{"index":0,"delta":{"content":"Door count: 2"},"finish_reason":"stop"}]}\n\n',
            ),
            (
                start_ns + 260_000_000,
                b'data: {"choices":[],"usage":{"prompt_tokens":40,"completion_tokens":12}}\n\ndata: [DONE]\n\n',
            ),
        ]
        res = analyze_sse_reads(reads, request_start_ns=start_ns, request_end_ns=start_ns + 270_000_000)
        self.assertTrue(res.structured_reasoning_present)
        self.assertAlmostEqual(res.ttft_s or 0.0, 0.05, places=3)
        self.assertAlmostEqual(res.ttfa_s or 0.0, 0.25, places=3)
        self.assertEqual(res.reasoning_text, "Step 1")
        self.assertEqual(res.answer_text, "Door count: 2")


def tearDownModule() -> None:
    if SCRATCH_ROOT.exists():
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
    parent = SCRATCH_ROOT.parent
    if parent.exists() and not any(parent.iterdir()):
        parent.rmdir()


class TestQualification(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = SCRATCH_ROOT / f"qual_{self._testMethodName}"
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)

    def test_synthetic_png_is_valid_png(self) -> None:
        png_bytes = make_synthetic_floorplan_png(128, 96, variant=3)
        self.assertTrue(png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn(b"IHDR", png_bytes)
        self.assertIn(b"IEND", png_bytes)

    def test_qualification_full_pass_and_kimi_markup_detection(self) -> None:
        recipe = load_recipe("kimi-vl-a3b-thinking-2506")
        server = _MockOpenAIServer(
            served_model_id=recipe.profile_id,
            max_model_len=65536,
            q3_inline_tag="kimi",
            support_tool_calls=True,
            support_ignore_eos=True,
        ).start()
        try:
            report = asyncio.run(
                run_qualification(recipe, base_url=server.base_url, out_dir=self.work_dir)
            )
            self.assertTrue(report.core_gate_passed)
            self.assertEqual(report.status, "qualified")
            self.assertTrue(report.q5a_tool_calling_passed)
            self.assertTrue(report.q5b_ignore_eos_passed)
            self.assertEqual(report.nomic_policy, "native_tool_calling")
            self.assertEqual(report.output_policy, "ignore_eos_exact")
            self.assertIn(
                "kimi_triangle_think",
                report.reasoning_markup_observation["inline_reasoning_styles_observed"],
            )
            self.assertEqual(
                report.reasoning_markup_observation["recommended_reasoning_handling"],
                "client_inline_normalizer",
            )
            for fname in ("deployment.json", "measurement.json", "qualification.json"):
                self.assertTrue((self.work_dir / fname).is_file())
            dep = json_loads((self.work_dir / "deployment.json").read_bytes())
            self.assertEqual(dep["hf_revision"], recipe.hf_revision)
        finally:
            server.stop()

    def test_qualification_failure_paths(self) -> None:
        recipe = load_recipe("qwen3.8-27b-thinking")
        # 1) Q2 failure -> infeasible_on_a100_vllm
        srv_q2 = _MockOpenAIServer(served_model_id=recipe.profile_id, max_model_len=16384).start()
        try:
            rep = asyncio.run(run_qualification(recipe, base_url=srv_q2.base_url, out_dir=self.work_dir / "q2fail"))
            self.assertFalse(rep.core_gate_passed)
            self.assertEqual(rep.status, "infeasible_on_a100_vllm")
            self.assertFalse(rep.probes["Q2"]["passed"])
        finally:
            srv_q2.stop()

        # 2) Q5a + Q5b failures remain non-blocking for core gate
        srv_sub = _MockOpenAIServer(
            served_model_id=recipe.profile_id,
            max_model_len=65536,
            support_tool_calls=False,
            support_ignore_eos=False,
        ).start()
        try:
            rep = asyncio.run(run_qualification(recipe, base_url=srv_sub.base_url, out_dir=self.work_dir / "subfail"))
            self.assertTrue(rep.core_gate_passed)
            self.assertEqual(rep.status, "qualified")
            self.assertFalse(rep.q5a_tool_calling_passed)
            self.assertFalse(rep.q5b_ignore_eos_passed)
            self.assertEqual(rep.nomic_policy, "tool_calling_unsupported")
            self.assertEqual(rep.output_policy, "natural_eos_non_comparable")
        finally:
            srv_sub.stop()


class TestTelemetry(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = SCRATCH_ROOT / f"telem_{self._testMethodName}"
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)

    def test_csv_parsing_and_missing_values(self) -> None:
        row = parse_nvidia_csv_line("84, 54210, 68, 285.5, 1410, 1593", monotonic_ns=1_000_000)
        self.assertEqual(row.gpu_utilization_percent, 84.0)
        self.assertEqual(row.memory_used_mib, 54210.0)
        self.assertEqual(row.temperature_c, 68.0)
        self.assertEqual(row.power_w, 285.5)
        self.assertEqual(row.graphics_clock_mhz, 1410.0)
        self.assertEqual(row.memory_clock_mhz, 1593.0)

        row_na = parse_nvidia_csv_line("12, 1024, 42, [N/A], [Not Supported], 1593", monotonic_ns=2_000_000)
        self.assertIsNone(row_na.power_w)
        self.assertIsNone(row_na.graphics_clock_mhz)
        self.assertEqual(row_na.missing_value_count, 2)

        with self.assertRaises(ValueError):
            parse_nvidia_csv_line("only,two", monotonic_ns=3_000_000)

    def test_power_draw_fallback_and_reduction(self) -> None:
        # Mock script rejects power.draw.average and emits 5 samples for legacy power.draw
        mock_script = (
            "import sys, time\n"
            "fields = sys.argv[1]\n"
            "if 'power.draw.average' in fields:\n"
            "    sys.stderr.write('Field \"power.draw.average\" is not a valid field to query.\\n')\n"
            "    sys.exit(2)\n"
            "for p in (200.0, 250.0, 300.0, 350.0, 400.0):\n"
            "    sys.stdout.write(f'90, 61000, 71, {p}, 1410, 1593\\n')\n"
            "    sys.stdout.flush()\n"
            "    time.sleep(0.05)\n"
        )

        def cmd_builder(fields: tuple[str, ...]) -> list[str]:
            return [sys.executable, "-c", mock_script, ",".join(fields)]

        telem_path = self.work_dir / "telemetry.jsonl"
        power_path = self.work_dir / "power.json"
        collector = NvidiaTelemetryCollector(
            telem_path,
            interval_ms=50,
            command_builder=cmd_builder,
            run_id="unit-test-fallback",
        )
        collector.start()
        self.assertTrue(collector.wait_for_first_sample(timeout_s=3.0))
        time.sleep(0.35)
        collector.stop()

        self.assertEqual(collector.power_field_used, LEGACY_POWER_FIELD)
        self.assertTrue(collector.graceful)
        summary = collector.write_power_json(power_path)
        self.assertGreaterEqual(summary.valid_power_samples, 5)
        self.assertAlmostEqual(summary.max_power_w or 0.0, 400.0, places=2)
        self.assertGreater(summary.p95_power_w or 0.0, 350.0)
        self.assertAlmostEqual(summary.max_memory_mib or 0.0, 61000.0, places=2)
        self.assertGreater(summary.energy_joules or 0.0, 0.0)
        self.assertGreater(summary.coverage_ratio, 0.5)

        header, samples, footer = load_telemetry_jsonl(telem_path)
        self.assertEqual(header["kind"], "telemetry_header")
        self.assertEqual(len(samples), 5)
        assert footer is not None
        self.assertEqual(footer["power_field_used"], LEGACY_POWER_FIELD)
        power_doc = json_loads(power_path.read_bytes())
        self.assertEqual(power_doc["power_field_used"], LEGACY_POWER_FIELD)

    def test_power_draw_na_fallback_a100_driver(self) -> None:
        # Mirrors NVIDIA A100 PCIe driver 580+: power.draw.average succeeds but returns [N/A],
        # while legacy power.draw returns live Watts.
        mock_script = (
            "import sys, time\n"
            "fields = sys.argv[1]\n"
            "if 'power.draw.average' in fields:\n"
            "    for _ in range(5):\n"
            "        sys.stdout.write('95, 74000, 67, [N/A], 1410, 1593\\n')\n"
            "        sys.stdout.flush()\n"
            "        time.sleep(0.05)\n"
            "else:\n"
            "    for p in (280.0, 295.0, 305.0):\n"
            "        sys.stdout.write(f'95, 74000, 67, {p}, 1410, 1593\\n')\n"
            "        sys.stdout.flush()\n"
            "        time.sleep(0.05)\n"
        )

        def cmd_builder(fields: tuple[str, ...]) -> list[str]:
            return [sys.executable, "-c", mock_script, ",".join(fields)]

        telem_path = self.work_dir / "telemetry_na.jsonl"
        collector = NvidiaTelemetryCollector(
            telem_path,
            interval_ms=50,
            command_builder=cmd_builder,
            run_id="unit-test-na-fallback",
        )
        collector.start()
        self.assertTrue(collector.wait_for_first_sample(timeout_s=3.0))
        time.sleep(0.25)
        collector.stop()

        self.assertEqual(collector.power_field_used, LEGACY_POWER_FIELD)
        self.assertTrue(collector.graceful)
        self.assertEqual(len(collector.samples), 3)
        self.assertAlmostEqual(collector.samples[-1].power_w or 0.0, 305.0, places=2)

    def test_exact_trapezoidal_energy_and_coverage(self) -> None:
        # Constant 300 W for exactly 10 seconds -> 3000 J, mean=300 W, coverage=1.0
        base = 10_000_000_000
        samples = [
            TelemetrySample(
                monotonic_ns=base + i * 1_000_000_000,
                gpu_utilization_percent=95.0,
                memory_used_mib=55000.0,
                temperature_c=70.0,
                power_w=300.0,
                graphics_clock_mhz=1410.0,
                memory_clock_mhz=1593.0,
            )
            for i in range(11)
        ]
        res = reduce_telemetry_samples(
            samples,
            start_ns=base,
            end_ns=base + 10_000_000_000,
            interval_ms=1000,
            power_field_used=POWER_FIELD,
        )
        self.assertAlmostEqual(res.mean_power_w or 0.0, 300.0, places=6)
        self.assertAlmostEqual(res.energy_joules or 0.0, 3000.0, places=4)
        self.assertAlmostEqual(res.coverage_ratio, 1.0, places=6)


class TestSharedGPUCostAndSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.work_dir = SCRATCH_ROOT / f"suite_{self._testMethodName}"
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)

    def test_shared_gpu_cost_formula_exact(self) -> None:
        # 16 concurrent tasks completing in 60s wall time -> 60 / 16 = 3.75 GPU-s/task
        gpu_sec = compute_gpu_sec_per_task(elapsed_paid_gpu_sec=60.0, completed_tasks=16)
        self.assertEqual(gpu_sec, 3.75)

        rates = load_azure_pricing(DEFAULT_PRICING_PATH)
        self.assertAlmostEqual(rates["payg"], 4.15, places=4)
        self.assertAlmostEqual(rates["reserved_1yr"], 2.713128, places=6)
        self.assertAlmostEqual(rates["reserved_3yr"], 1.540259, places=6)
        self.assertAlmostEqual(rates["spot"], 0.84328, places=5)

        # PAYG $4.15/hr at u=0.50: 100 * (4.15 / (3600 * 0.5)) * 3.75 = 0.8645833333...
        cost_payg_u50 = compute_cost_per_100_tasks(3.75, rates["payg"], 0.50)
        self.assertAlmostEqual(cost_payg_u50, 100.0 * (4.15 / 1800.0) * 3.75, places=9)

        # $/1M output tokens at 500 tok/s, PAYG, u=0.50
        cost_1m = compute_cost_per_1m_output_tokens(500.0, rates["payg"], 0.50)
        self.assertIsNotNone(cost_1m)
        assert cost_1m is not None
        self.assertAlmostEqual(cost_1m, (4.15 / (3600.0 * 500.0 * 0.50)) * 1_000_000.0, places=9)

        # Throughput per kW: 500 tok/s at 250 W = 2000 tok/s/kW
        self.assertAlmostEqual(compute_throughput_per_kw(500.0, 250.0) or 0.0, 2000.0, places=6)

        tables = build_cost_tables(gpu_sec_per_task=3.75, sustained_aggregate_tps=500.0, rates=rates)
        for tier in ("payg", "reserved_1yr", "reserved_3yr", "spot"):
            for u_key in ("u_25", "u_50", "u_80"):
                self.assertGreater(tables["cost_per_100_tasks_usd"][tier][u_key], 0.0)
                self.assertGreater(tables["cost_per_1m_output_tokens_usd"][tier][u_key], 0.0)

    def test_end_to_end_3layer_perf_suite_with_mock_server_and_telemetry(self) -> None:
        recipe = load_recipe("qwen3.8-27b-thinking")
        server = _MockOpenAIServer(
            served_model_id=recipe.profile_id,
            max_model_len=65536,
            chunk_delay_s=0.002,
            reasoning_delay_s=0.005,
        ).start()

        mock_smi_code = (
            "import sys, time\n"
            "while True:\n"
            "    sys.stdout.write('88, 52500, 67, 290.0, 1410, 1593\\n')\n"
            "    sys.stdout.flush()\n"
            "    time.sleep(0.01)\n"
        )

        def cmd_builder(fields: tuple[str, ...]) -> list[str]:
            return [sys.executable, "-c", mock_smi_code]

        try:
            cfg = PerfSuiteConfig(
                base_url=server.base_url,
                layers=("A", "B", "C"),
                layer_a_warmup=1,
                layer_a_requests=2,
                layer_a_shapes=(
                    {"shape_id": "sheet_1", "target_prompt_tokens": 128, "num_images": 1, "max_tokens": 32},
                    {"shape_id": "sheet_5", "target_prompt_tokens": 256, "num_images": 2, "max_tokens": 32},
                ),
                layer_b_concurrencies=(1, 2),
                layer_b_ramp_seconds=0.05,
                layer_b_phase_seconds=0.15,
                layer_b_prompt_tokens=128,
                layer_b_max_tokens=32,
                layer_c_concurrencies=(1, 2),
                layer_c_waves=1,
                layer_c_max_tokens=32,
                include_apc_mode=True,
                telemetry_interval_ms=10,
                telemetry_command_builder=cmd_builder,
                image_width=64,
                image_height=48,
            )
            summary = asyncio.run(run_perf_suite(recipe, out_dir=self.work_dir, config=cfg))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["output_policy"], "ignore_eos_exact")

            # Verify all auditable artifacts exist
            for fname in (
                "deployment.json",
                "measurement.json",
                "qualification.json",
                "turns.jsonl",
                "telemetry.jsonl",
                "power.json",
                "summary.json",
            ):
                self.assertTrue((self.work_dir / fname).is_file(), f"missing {fname}")

            # Verify Layer A, B, C contents
            self.assertEqual(summary["layers"]["A"]["shapes"]["sheet_1"]["succeeded_requests"], 2)
            self.assertGreaterEqual(len(summary["layers"]["B"]["levels"]), 1)
            self.assertGreater(summary["layers"]["B"]["peak_aggregate_output_tps"], 0.0)

            layer_c_off = summary["layers"]["C"]["modes"]["cache_off"]
            self.assertIn("apc_per_trajectory_salt", summary["layers"]["C"]["modes"])
            self.assertEqual(len(layer_c_off["levels"]), 2)
            for lv in layer_c_off["levels"]:
                self.assertEqual(lv["completed_tasks"], lv["concurrency"])
                self.assertGreater(lv["gpu_sec_per_task"], 0.0)
                self.assertGreater(lv["throughput_per_kw"], 0.0)
                self.assertGreater(lv["economics"]["cost_per_100_tasks_usd"]["payg"]["u_50"], 0.0)
            self.assertGreaterEqual(layer_c_off["slo_max_concurrent_agents"]["interactive"], 1)
            self.assertGreaterEqual(layer_c_off["slo_max_concurrent_agents"]["batch"], 1)
        finally:
            server.stop()

    def test_layer_b_early_stops_on_oom_and_layer_a_skips_48k_for_32k_model(self) -> None:
        recipe = load_recipe("llama-4-scout-w4a16")
        server = _MockOpenAIServer(
            served_model_id=recipe.profile_id,
            max_model_len=32768,
            chunk_delay_s=0.015,
            reasoning_delay_s=0.015,
            fail_after_concurrency=1,
        ).start()
        try:
            traj_file = self.work_dir / "custom_trajectories.jsonl"
            traj_file.write_text(
                json.dumps(
                    {
                        "trajectory_id": "nomic-custom-01",
                        "system_prompt": "Review sheet.",
                        "turns": [
                            {"turn_index": 0, "user_text": "Check scale.", "images": [], "max_tokens": 16},
                            {"turn_index": 1, "user_text": "Emit JSONL.", "images": [], "max_tokens": 16},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cfg = PerfSuiteConfig(
                base_url=server.base_url,
                layers=("A", "B", "C"),
                layer_a_warmup=0,
                layer_a_requests=1,
                layer_a_shapes=(
                    {"shape_id": "sheet_1", "target_prompt_tokens": 128, "num_images": 1, "max_tokens": 16},
                    {"shape_id": "sheet_15", "target_prompt_tokens": 48000, "num_images": 15, "max_tokens": 512},
                ),
                layer_b_concurrencies=(1, 2, 4),
                layer_b_ramp_seconds=0.02,
                layer_b_phase_seconds=0.12,
                layer_b_prompt_tokens=64,
                layer_b_max_tokens=16,
                layer_c_concurrencies=(1,),
                layer_c_waves=1,
                layer_c_max_tokens=16,
                trajectories_jsonl=traj_file,
                enable_telemetry=False,
                image_width=64,
                image_height=48,
            )
            summary = asyncio.run(
                run_perf_suite(recipe, out_dir=self.work_dir / "out", config=cfg, skip_qualification=True)
            )
            # Layer A skipped 48K shape on 32K reduced-context recipe cleanly
            self.assertEqual(
                summary["layers"]["A"]["shapes"]["sheet_15"]["status"],
                "skipped_exceeds_max_model_len",
            )
            # Layer B stopped early at c=2 due to simulated OOM (>5% error rate), never running c=4
            b_levels = summary["layers"]["B"]["levels"]
            self.assertEqual([lv["concurrency"] for lv in b_levels], [1, 2])
            self.assertEqual(summary["layers"]["B"]["stop_reason"], "error_rate_exceeded_at_c2")
            # Layer C loaded custom JSONL trajectory
            self.assertEqual(summary["layers"]["C"]["trajectory_count"], 1)
            self.assertEqual(summary["layers"]["C"]["modes"]["cache_off"]["levels"][0]["completed_tasks"], 1)
        finally:
            server.stop()

    def test_layer_c_replays_full_openai_snapshots_tools_and_tool_delays(self) -> None:
        recipe = load_recipe("inkling-2-mini")
        tools_schema = [
            {
                "type": "function",
                "function": {
                    "name": "code_exec",
                    "description": "Run shell command in architectural workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "view_image",
                    "description": "Inspect rendered blueprint PNG.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
        ]
        turn0_messages = [
            {"role": "system", "content": "You are an AEC blueprint auditor."},
            {"role": "user", "content": "Inspect /workspace/sheet.pdf for door tag mismatches."},
        ]
        turn1_messages = [
            *turn0_messages,
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_exec_1",
                        "type": "function",
                        "function": {"name": "code_exec", "arguments": '{"command":"pdfinfo sheet.pdf"}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_exec_1",
                "name": "code_exec",
                "content": "Pages: 4\nPage size: 2592 x 1728 pts",
            },
        ]

        # Test 1: Trajectory-per-line JSONL with full recorded OpenAI snapshots + tool delay
        traj_file = self.work_dir / "recorded_snapshots.jsonl"
        traj_file.write_text(
            json.dumps(
                {
                    "trajectory_id": "nomic-recorded-01",
                    "turns": [
                        {
                            "turn_index": 0,
                            "messages": turn0_messages,
                            "tools": tools_schema,
                            "tool_choice": "auto",
                            "target_output_tokens": 42,
                            "simulated_tool_delay_ms_after": 120.0,
                        },
                        {
                            "turn_index": 1,
                            "messages": turn1_messages,
                            "tools": tools_schema,
                            "tool_choice": "auto",
                            "target_output_tokens": 27,
                            "simulated_tool_delay_ms_after": 0.0,
                        },
                    ],
                }
            )
            + "\n",
            encoding="utf-8",
        )

        loaded = load_trajectories_jsonl(traj_file)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["trajectory_id"], "nomic-recorded-01")
        self.assertEqual(len(loaded[0]["turns"]), 2)
        self.assertEqual([m["role"] for m in loaded[0]["turns"][1]["messages"]], ["system", "user", "assistant", "tool"])
        self.assertEqual(loaded[0]["turns"][0]["simulated_tool_delay_ms_after"], 120.0)
        self.assertEqual(loaded[0]["turns"][0]["tools"], tools_schema)

        # Test 2: Flat TraceRow JSONL (nomic_aec/turns.jsonl format) groups by conversation_id in order
        flat_file = self.work_dir / "flat_turns.jsonl"
        flat_rows = [
            {
                "version": 1,
                "conversation_id": "nomic-flat-01",
                "conversation_idx": 1,
                "messages": turn1_messages,
                "tools": tools_schema,
                "target_output_tokens": 27,
                "simulated_tool_delay_ms_after": 0.0,
            },
            {
                "version": 1,
                "conversation_id": "nomic-flat-01",
                "conversation_idx": 0,
                "messages": turn0_messages,
                "tools": tools_schema,
                "target_output_tokens": 42,
                "simulated_tool_delay_ms_after": 120.0,
            },
        ]
        flat_file.write_text("\n".join(json.dumps(r) for r in flat_rows) + "\n", encoding="utf-8")
        flat_loaded = load_trajectories_jsonl(flat_file)
        self.assertEqual(len(flat_loaded), 1)
        self.assertEqual(flat_loaded[0]["trajectory_id"], "nomic-flat-01")
        self.assertEqual([t["turn_index"] for t in flat_loaded[0]["turns"]], [0, 1])
        self.assertEqual([m["role"] for m in flat_loaded[0]["turns"][1]["messages"]], ["system", "user", "assistant", "tool"])

        # Live HTTP replay verification via run_perf_suite (Layer C)
        self.assertTrue(callable(run_layer_c))
        server = _MockOpenAIServer(
            served_model_id=recipe.profile_id,
            max_model_len=65536,
            chunk_delay_s=0.002,
            reasoning_delay_s=0.002,
            support_tool_calls=True,
        ).start()
        try:
            cfg = PerfSuiteConfig(
                base_url=server.base_url,
                layers=("C",),
                layer_c_concurrencies=(1,),
                layer_c_waves=1,
                layer_c_max_tokens=256,
                trajectories_jsonl=traj_file,
                enable_telemetry=False,
            )
            t0 = time.monotonic()
            summary = asyncio.run(
                run_perf_suite(recipe, out_dir=self.work_dir / "layer_c_out", config=cfg, skip_qualification=True)
            )
            elapsed_s = time.monotonic() - t0

            self.assertEqual(summary["status"], "completed")
            self.assertEqual(len(server.received_payloads), 2)

            req0, req1 = server.received_payloads
            # Full tools schema definitions forwarded verbatim on both turns
            self.assertEqual(req0.get("tools"), tools_schema)
            self.assertEqual(req1.get("tools"), tools_schema)
            self.assertEqual(req0.get("tool_choice"), "auto")
            self.assertEqual(req1.get("tool_choice"), "auto")

            # target_output_tokens respected per turn
            self.assertEqual(req0.get("max_tokens"), 42)
            self.assertEqual(req1.get("max_tokens"), 27)

            # Full multi-turn OpenAI messages preserved verbatim (including assistant tool_calls + role="tool")
            self.assertEqual(req0.get("messages"), turn0_messages)
            self.assertEqual(req1.get("messages"), turn1_messages)
            self.assertEqual([m["role"] for m in req1["messages"]], ["system", "user", "assistant", "tool"])
            self.assertEqual(req1["messages"][3]["tool_call_id"], "call_exec_1")
            self.assertEqual(req1["messages"][3]["name"], "code_exec")

            # Simulated tool delay between turns actually paused execution (~120ms)
            inter_turn_s = (server.received_timestamps_ns[1] - server.received_timestamps_ns[0]) / 1e9
            self.assertGreaterEqual(inter_turn_s, 0.10)
            self.assertGreaterEqual(elapsed_s, 0.10)

            # Verify turns.jsonl captured replay metadata
            logged_turns = [
                json_loads(line)
                for line in (self.work_dir / "layer_c_out" / "turns.jsonl").read_bytes().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(logged_turns), 2)
            self.assertEqual(logged_turns[0]["replay_mode"], "recorded_snapshot")
            self.assertTrue(logged_turns[0]["has_tools"])
            self.assertEqual(logged_turns[0]["target_output_tokens"], 42)
            self.assertAlmostEqual(logged_turns[0]["simulated_tool_delay_ms_after"], 120.0, places=3)
            self.assertEqual(logged_turns[1]["target_output_tokens"], 27)
            self.assertAlmostEqual(logged_turns[1]["simulated_tool_delay_ms_after"], 0.0, places=3)
        finally:
            server.stop()


if __name__ == "__main__":
    unittest.main()
