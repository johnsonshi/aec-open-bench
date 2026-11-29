"""Comprehensive unit tests for all core evaluation modules in `evals/`."""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import math
import os
import shutil
import time
import unittest
from pathlib import Path

import httpx
import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from evals import aecv_bench, archsibench, common, floorplanqa_fresh, markup, stats

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_scratch_dir(name: str) -> Path:
    path = REPO_ROOT / ".scratch" / f"{name}_{os.getpid()}"
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _encode_pil_bytes(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


class TestMarkup(unittest.TestCase):
    """Tests for Pipette §7 reasoning-markup normalizer and MCQ/JSON extractors."""

    def test_all_six_reasoning_dialects_and_wrappers(self) -> None:
        cases = [
            # 1. Qwen3.x / GLM / InternVL / ERNIE <think>...</think>
            (
                "<think>Let me compare Room 1 and Room 3 carefully.</think>\nAnswer: C",
                "Answer: C",
                True,
                True,
                False,
            ),
            # 2. Inkling 2 <|content_thinking|>...<|end_message|> + <|content_text|>...<|end_message|>
            (
                "<|content_thinking|>Checking floorplan scale...<|end_message|>"
                "<|content_text|>Answer: B<|end_message|>",
                "Answer: B",
                True,
                True,
                False,
            ),
            # 3. Gemma 4 <|channel>thought...<channel|>
            (
                "<|channel>thought\nRoom A has 4 doors.<channel|>Answer: A",
                "Answer: A",
                True,
                True,
                False,
            ),
            # 4. Kimi-VL ◁think▷...◁/think▷
            (
                "◁think▷Analyzing 2x2 perspective grid...◁/think▷\nAnswer: D",
                "Answer: D",
                True,
                True,
                False,
            ),
            # 5a. Ministral 3 [THINK]...[/THINK]
            (
                "[THINK]Counting swing doors along corridor.[/THINK]Answer: B",
                "Answer: B",
                True,
                True,
                False,
            ),
            # 5b. Ministral 3 <thinking>...</thinking>
            (
                "<thinking>Step 1: verify north axis.</thinking><answer>Answer: C</answer>",
                "Answer: C",
                True,
                True,
                False,
            ),
            # 6. Outer <response>...</response> and <answer>...</answer> wrappers
            (
                "<think>Done</think><response><answer>D</answer></response>",
                "D",
                True,
                True,
                False,
            ),
            # Plain no-reasoning completion wrapped in <response>
            (
                "<response>Answer: A</response>",
                "Answer: A",
                False,
                False,
                False,
            ),
            # Orphan close at start (template prefilled <think>)
            (
                "Reasoning started in template.</think>\nFinal Answer: B",
                "Final Answer: B",
                True,
                True,
                False,
            ),
        ]
        for raw, exp_ans, exp_had, exp_closed, exp_blanked in cases:
            res = markup.normalize_completion(raw, finish_reason="stop")
            self.assertEqual(res.answer_text, exp_ans, msg=f"raw={raw!r}")
            self.assertEqual(res.had_reasoning, exp_had, msg=f"raw={raw!r}")
            self.assertEqual(res.reasoning_closed, exp_closed, msg=f"raw={raw!r}")
            self.assertEqual(res.blanked_truncated, exp_blanked, msg=f"raw={raw!r}")

    def test_truncated_unclosed_reasoning_sets_blanked_truncated(self) -> None:
        # Unclosed <think> cut off by length
        r1 = markup.normalize_completion(
            "<think>Wait let me re-verify the distance... maybe B",
            finish_reason="length",
        )
        self.assertTrue(r1.had_reasoning)
        self.assertFalse(r1.reasoning_closed)
        self.assertTrue(r1.blanked_truncated)
        self.assertEqual(r1.answer_text, "")

        # Unclosed Inkling 2 cut off by doom_loop
        r2 = markup.normalize_completion(
            "<|content_thinking|>Looping forever...",
            finish_reason="doom_loop",
        )
        self.assertTrue(r2.had_reasoning)
        self.assertFalse(r2.reasoning_closed)
        self.assertTrue(r2.blanked_truncated)
        self.assertEqual(r2.answer_text, "")

        # Unclosed Gemma 4 thought channel cut off by length
        r3 = markup.normalize_completion(
            "<|channel>thought\nStill thinking...",
            finish_reason="length",
        )
        self.assertTrue(r3.blanked_truncated)
        self.assertEqual(r3.answer_text, "")

        # Server-split reasoning_content with empty content cut by length
        r4 = markup.normalize_completion(
            "",
            reasoning_content="Long server-side reasoning...",
            finish_reason="length",
        )
        self.assertTrue(r4.had_reasoning)
        self.assertFalse(r4.reasoning_closed)
        self.assertTrue(r4.blanked_truncated)

        # Closed reasoning followed by length truncation in answer is NOT unclosed reasoning
        r5 = markup.normalize_completion(
            "<think>Done thinking.</think>Answer: C (extra trailing...",
            finish_reason="length",
        )
        self.assertTrue(r5.had_reasoning)
        self.assertTrue(r5.reasoning_closed)
        self.assertFalse(r5.blanked_truncated)
        self.assertEqual(markup.extract_mcq_letter(r5.answer_text), "C")

        # Unclosed reasoning where model stopped normally (stop, not length/doom_loop)
        r6 = markup.normalize_completion(
            "<think>Hmm <answer>B</answer>",
            finish_reason="stop",
        )
        self.assertTrue(r6.had_reasoning)
        self.assertFalse(r6.reasoning_closed)
        self.assertFalse(r6.blanked_truncated)
        self.assertEqual(r6.answer_text, "B")

    def test_extract_mcq_letter(self) -> None:
        self.assertEqual(markup.extract_mcq_letter("B"), "B")
        self.assertEqual(markup.extract_mcq_letter("**Answer:** **C**"), "C")
        self.assertEqual(markup.extract_mcq_letter("Answer: A\nWait actually Answer: D"), "D")
        self.assertEqual(markup.extract_mcq_letter(r"Therefore \boxed{B}."), "B")
        self.assertEqual(markup.extract_mcq_letter(r"Final: \boxed{\text{C}}"), "C")
        self.assertEqual(markup.extract_mcq_letter("After checking all rooms:\nA"), "A")
        self.assertEqual(markup.extract_mcq_letter("The correct option is (C)."), "C")
        # Restricted valid_options
        self.assertIsNone(markup.extract_mcq_letter("Answer: C", valid_options="AB"))
        self.assertEqual(markup.extract_mcq_letter("Answer: B", valid_options="AB"), "B")
        # Unparseable / ambiguous English article 'a'
        self.assertIsNone(markup.extract_mcq_letter("Answer: a large spacious room"))
        self.assertIsNone(markup.extract_mcq_letter("I cannot tell from this image."))
        self.assertIsNone(markup.extract_mcq_letter(""))

    def test_extract_json_object(self) -> None:
        self.assertEqual(
            markup.extract_json_object('{"Door": 5, "Window": 3}'),
            {"Door": 5, "Window": 3},
        )
        fenced = (
            "First draft:\n```json\n{\"Door\": 1}\n```\n"
            "Corrected:\n```json\n{\"Door\": 4, \"Window\": 2}\n```"
        )
        self.assertEqual(markup.extract_json_object(fenced), {"Door": 4, "Window": 2})
        prose = 'After careful inspection, the counts are {"Door": 6, "Window": 4} total.'
        self.assertEqual(markup.extract_json_object(prose), {"Door": 6, "Window": 4})
        self.assertIsNone(markup.extract_json_object("[1, 2, 3]"))
        self.assertIsNone(markup.extract_json_object("no json here"))


class TestStats(unittest.TestCase):
    """Tests for stratified cluster bootstrap, Horvitz-Thompson weights, Wilson CI, repeats, budget."""

    def test_cluster_bootstrap_macro_vs_horvitz_thompson_and_speed(self) -> None:
        scores = {
            "small_stratum": [1.0] * 10,  # mean 1.0
            "large_stratum": [0.0] * 10,  # mean 0.0
        }
        t0 = time.perf_counter()
        m_macro, lo_m, hi_m, se_m = stats.paired_stratified_cluster_bootstrap(
            scores, stratum_weights=None, n_resamples=10000, seed=20261129
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.assertAlmostEqual(m_macro, 0.5, places=6)
        self.assertAlmostEqual(lo_m, 0.5, places=6)
        self.assertAlmostEqual(hi_m, 0.5, places=6)
        self.assertAlmostEqual(se_m, 0.0, places=6)
        self.assertLess(elapsed_ms, 500.0)

        # Horvitz-Thompson weighting: N_small=100, N_large=300 => expected 0.25
        m_ht, lo_h, hi_h, _se = stats.paired_stratified_cluster_bootstrap(
            scores,
            stratum_weights={"small_stratum": 100, "large_stratum": 300},
            n_resamples=10000,
            seed=20261129,
        )
        self.assertAlmostEqual(m_ht, 0.25, places=6)
        self.assertAlmostEqual(lo_h, 0.25, places=6)
        self.assertAlmostEqual(hi_h, 0.25, places=6)

        # Realistic noisy strata: determinism + valid CI bounds
        rng = np.random.default_rng(7)
        noisy = {f"st_{i}": rng.integers(0, 2, size=30).astype(float).tolist() for i in range(17)}
        t1 = time.perf_counter()
        res1 = stats.paired_stratified_cluster_bootstrap(noisy, n_resamples=10000, seed=20261129)
        dt_510_ms = (time.perf_counter() - t1) * 1000.0
        res2 = stats.paired_stratified_cluster_bootstrap(noisy, n_resamples=10000, seed=20261129)
        self.assertEqual(res1, res2)
        self.assertLess(res1[1], res1[0])
        self.assertGreater(res1[2], res1[0])
        self.assertGreater(res1[3], 0.0)
        self.assertLess(dt_510_ms, 500.0)

    def test_paired_bootstrap_diff_and_ratio(self) -> None:
        # Strongly correlated items where A is consistently slightly below B (FP8 vs BF16)
        strata = ["s1"] * 40 + ["s2"] * 40
        base = [1.0 if i % 2 == 0 else 0.0 for i in range(80)]
        scores_b = list(base)
        scores_a = list(base)
        scores_a[0] = 0.0  # 1 item flipped out of 40 positives -> 39/40 = 0.975 ratio
        diff, lo, hi, ratio, r_lo, r_hi = stats.paired_bootstrap_diff(
            scores_a, scores_b, strata, n_resamples=5000, seed=20261129
        )
        self.assertAlmostEqual(diff, -1.0 / 80.0, places=6)
        self.assertLessEqual(lo, diff)
        self.assertGreaterEqual(hi, diff)
        self.assertAlmostEqual(ratio, 39.0 / 40.0, places=6)
        self.assertLessEqual(r_lo, ratio)
        self.assertGreaterEqual(r_hi, ratio)

    def test_wilson_ci(self) -> None:
        r0, lo0, hi0 = stats.wilson_ci(0, 20)
        self.assertEqual(r0, 0.0)
        self.assertEqual(lo0, 0.0)
        self.assertAlmostEqual(hi0, 0.1611, places=3)

        r5, lo5, hi5 = stats.wilson_ci(10, 20)
        self.assertEqual(r5, 0.5)
        self.assertAlmostEqual(lo5, 0.2993, places=3)
        self.assertAlmostEqual(hi5, 0.7007, places=3)

        r1, lo1, hi1 = stats.wilson_ci(20, 20)
        self.assertEqual(r1, 1.0)
        self.assertAlmostEqual(lo1, 0.8389, places=3)
        self.assertEqual(hi1, 1.0)

        self.assertEqual(stats.wilson_ci(0, 0), (0.0, 0.0, 1.0))

    def test_compute_repeat_metrics(self) -> None:
        passes = [
            [1, 1, 1],  # 3/3
            [1, 0, 1],  # 2/3
            [0, 1, 0],  # 1/3
            [0, 0, 0],  # 0/3
        ]
        m = stats.compute_repeat_metrics(passes)
        self.assertAlmostEqual(m["pass_at_1"], 0.5, places=6)
        self.assertAlmostEqual(m["pass_at_k"], 0.75, places=6)
        self.assertAlmostEqual(m["pass_pow_k"], 0.25, places=6)
        self.assertAlmostEqual(m["instability_gap"], 0.5, places=6)
        self.assertEqual(m["pass_count_histogram"], {"0": 1, "1": 1, "2": 1, "3": 1})
        self.assertGreaterEqual(m["repeat_sd"], 0.0)

    def test_budget_inversion_score(self) -> None:
        items = [
            {"score": 1.0, "completion_tokens": 500},   # 10s <= 60s -> kept
            {"score": 1.0, "completion_tokens": 3500},  # 70s > 60s -> zeroed!
            {"score": 0.0, "completion_tokens": 200},   # 4s <= 60s -> 0
            {"score": 1.0, "completion_tokens": 3000},  # 60s == 60s -> kept
        ]
        out = stats.budget_inversion_score(items, output_tps=50.0, wall_budget_s=60.0)
        self.assertAlmostEqual(out["raw_score"], 0.75, places=6)
        self.assertAlmostEqual(out["budgeted_score"], 0.50, places=6)
        self.assertAlmostEqual(out["drop"], 0.25, places=6)
        self.assertEqual(out["overrun_count"], 1)
        self.assertAlmostEqual(out["overrun_rate"], 0.25, places=6)

    def test_chi_square_position_prior(self) -> None:
        even = stats.chi_square_position_prior(
            {"A": 25, "B": 25, "C": 25, "D": 25},
            {"A": 25, "B": 25, "C": 25, "D": 25},
        )
        self.assertAlmostEqual(even["chi2"], 0.0, places=6)
        self.assertAlmostEqual(even["p_value"], 1.0, places=6)

        skewed = stats.chi_square_position_prior(
            {"A": 80, "B": 10, "C": 5, "D": 5},
            {"A": 25, "B": 25, "C": 25, "D": 25},
        )
        self.assertGreater(skewed["chi2"], 100.0)
        self.assertLess(skewed["p_value"], 1e-6)


class TestCommon(unittest.TestCase):
    """Tests for magic-byte MIME, resizing, atomic artifacts, and async VLLMClient."""

    def setUp(self) -> None:
        self.scratch = _make_scratch_dir("test_common")

    def tearDown(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)

    def test_magic_byte_mime_and_webp_as_jpg(self) -> None:
        im = Image.new("RGB", (64, 32), (100, 150, 200))
        png_bytes = _encode_pil_bytes(im, "PNG")
        jpg_bytes = _encode_pil_bytes(im, "JPEG")
        webp_bytes = _encode_pil_bytes(im, "WEBP")
        gif_bytes = _encode_pil_bytes(im, "GIF")

        self.assertEqual(common.detect_image_mime(png_bytes), "image/png")
        self.assertEqual(common.detect_image_mime(jpg_bytes), "image/jpeg")
        self.assertEqual(common.detect_image_mime(webp_bytes), "image/webp")
        self.assertEqual(common.detect_image_mime(gif_bytes), "image/gif")

        # Save WebP bytes with misleading `.jpg` extension (exact AECV-Bench bug!)
        fake_jpg = self.scratch / "misnamed.jpg"
        fake_jpg.write_bytes(webp_bytes)
        uri, meta = common.image_to_data_uri(fake_jpg)
        self.assertTrue(uri.startswith("data:image/webp;base64,"))
        self.assertEqual(meta["mime"], "image/webp")
        self.assertFalse(meta["resized"])
        # Native bytes preserved identically
        decoded = base64.b64decode(uri.split(",", 1)[1])
        self.assertEqual(decoded, webp_bytes)

    def test_resize_and_artifact_writer(self) -> None:
        big = Image.new("RGB", (2400, 1200), (20, 40, 60))
        uri, meta = common.image_to_data_uri(big, max_long_side=1024, output_format="PNG")
        self.assertTrue(meta["resized"])
        self.assertEqual(meta["width"], 1024)
        self.assertEqual(meta["height"], 512)
        self.assertTrue(uri.startswith("data:image/png;base64,"))

        writer = common.RunArtifactWriter(self.scratch / "run1")
        writer.write_deployment({"model": "test-model"})
        writer.write_measurement({"benchmark": "unit"})
        writer.append_item_sync({"item_id": "a", "score": 1.0})
        writer.append_item_sync({"item_id": "b", "score": 0.0})
        writer.write_summary({"mean": 0.5})

        self.assertTrue(writer.deployment_path.is_file())
        self.assertTrue(writer.measurement_path.is_file())
        self.assertTrue(writer.summary_path.is_file())
        self.assertEqual(len(writer.load_items()), 2)
        completed = writer.load_completed_keys(lambda r: r["item_id"])
        self.assertEqual(set(completed.keys()), {"a", "b"})

    def test_vllm_client_mock_transport(self) -> None:
        seen_payloads: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": "Answer: B",
                                "reasoning_content": "Checked carefully.",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
                },
            )

        async def _run() -> common.CompletionResult:
            transport = httpx.MockTransport(handler)
            async with common.VLLMClient(
                base_url="http://mock.local/v1",
                model="test-vlm",
                transport=transport,
            ) as client:
                return await client.chat_completion(
                    [{"role": "user", "content": "Hi"}],
                    temperature=0.6,
                    seed=101,
                    cache_salt="salt-123",
                )

        res = asyncio.run(_run())
        self.assertEqual(res.text, "Answer: B")
        self.assertEqual(res.reasoning_content, "Checked carefully.")
        self.assertEqual(res.finish_reason, "stop")
        self.assertEqual(res.completion_tokens, 25)
        self.assertEqual(seen_payloads[0]["cache_salt"], "salt-123")
        self.assertEqual(seen_payloads[0]["seed"], 101)


class TestArchSIBench(unittest.TestCase):
    """Tests for ArchSIBench normalization, manifest, image assembly, and probes."""

    def setUp(self) -> None:
        self.scratch = _make_scratch_dir("test_archsibench")

    def tearDown(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)

    def _make_mock_item(
        self,
        qid: str,
        subtask: str,
        *,
        image_options: bool = False,
        with_stem_img: bool = True,
        typo_key: bool = False,
        stem_text: str = "Which room has the largest area?",
        opt_texts: list[str] | None = None,
        answer: str = "B",
    ) -> dict:
        stem: dict = {"text": stem_text}
        if with_stem_img:
            rel = f"images/{qid}_stem.png"
            p = self.scratch / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (1600, 1200), (240, 240, 240)).save(p, format="PNG")
            stem["images"] = [{"id": f"{qid}_0", "path": rel}]

        if image_options:
            colors = [(220, 40, 40), (40, 200, 40), (40, 80, 220), (230, 200, 40)]
            options = []
            for idx, (lab, col) in enumerate(zip(("A", "B", "C", "D"), colors)):
                rel = f"images/{qid}_opt{idx}.png"
                p = self.scratch / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (600, 600), col).save(p, format="PNG")
                options.append({"label": lab, "type": "image", "path": rel})
        else:
            texts = opt_texts or ["Room 1", "Room 2", "Room 3", "Room 4"]
            options = [
                {"label": chr(ord("A") + i), "type": "text", "content": txt}
                for i, txt in enumerate(texts)
            ]

        item: dict = {
            "id": qid,
            "task_type": "Perception",
            "stem": stem,
            "options": options,
            "answer": answer,
        }
        if typo_key:
            item["sub_task_tye"] = subtask
        else:
            item["sub_task_type"] = subtask
        return item

    def test_q1490_typo_normalization_and_stratified_510_manifest(self) -> None:
        raw_1490 = self._make_mock_item("q1490", "Spatial_Scale", typo_key=True, answer="B")
        norm = archsibench.normalize_archsibench_item(raw_1490)
        self.assertEqual(norm["sub_task_type"], "Spatial_Scale")
        self.assertNotIn("sub_task_tye", norm)

        # Build synthetic 17-subtask dataset with unequal population sizes (50..80)
        all_items = []
        qid_num = 0
        for st_idx in range(17):
            st_name = f"Subtask_{st_idx:02d}"
            pop_n = 40 + st_idx * 2
            for _ in range(pop_n):
                all_items.append(
                    {
                        "id": f"q{qid_num:04d}",
                        "task_type": "Perception",
                        "sub_task_type": st_name,
                        "stem": {"text": "Q?", "images": []},
                        "options": [
                            {"label": l, "type": "text", "content": l} for l in ("A", "B", "C", "D")
                        ],
                        "answer": "A",
                    }
                )
                qid_num += 1

        m1 = archsibench.build_stratified_manifest(all_items, per_subtask=30, seed="2026-11-29")
        m2 = archsibench.build_stratified_manifest(all_items, per_subtask=30, seed="2026-11-29")
        self.assertEqual(m1["total_selected"], 510)
        self.assertEqual(m1["n_subtasks"], 17)
        self.assertEqual(m1["manifest_sha256"], m2["manifest_sha256"])
        self.assertEqual(m1["stratum_population_sizes"]["Subtask_00"], 40)
        self.assertEqual(m1["stratum_population_sizes"]["Subtask_16"], 72)

    def test_image_assembly_preserves_1024_and_2x2_quadrant_permutation(self) -> None:
        # 1. Single-image text-option stem preserved at 1024 (NOT crushed to 256!)
        t_item = self._make_mock_item("q0001", "Relative_Distance", image_options=False)
        img_single = archsibench.assemble_archsibench_image(t_item, self.scratch, max_long_side=1024)
        self.assertEqual(max(img_single.size), 1024)
        self.assertEqual(img_single.size, (1024, 768))

        # 2. Image-option item (no stem) renders 2x2 grid & permutation actually moves colored quadrants!
        img_item = self._make_mock_item(
            "q2650", "Optimizing_Spatial_Use", image_options=True, with_stem_img=False, answer="A"
        )
        grid_orig = archsibench.assemble_archsibench_image(img_item, self.scratch, max_long_side=1024)
        self.assertLessEqual(max(grid_orig.size), 1024)

        perm_item = archsibench.permute_archsibench_item(img_item, seed="2026-11-29")
        self.assertNotEqual(perm_item["answer"], img_item["answer"])
        grid_perm = archsibench.assemble_archsibench_image(perm_item, self.scratch, max_long_side=1024)
        self.assertLessEqual(max(grid_perm.size), 1024)

        # Sample center of quadrant A (top-left) before vs after permutation — color MUST change!
        w, h = grid_orig.size
        c_orig = grid_orig.getpixel((w // 4, h // 4))
        c_perm = grid_perm.getpixel((w // 4, h // 4))
        self.assertNotEqual(c_orig, c_perm)

        # 3. Image-option item WITH stem renders side-by-side capped to 1024
        both_item = self._make_mock_item(
            "q2050", "Different_Angle", image_options=True, with_stem_img=True, answer="D"
        )
        img_both = archsibench.assemble_archsibench_image(both_item, self.scratch, max_long_side=1024)
        self.assertEqual(max(img_both.size), 1024)
        self.assertGreater(img_both.width, img_both.height)

    def test_direction_free_rotation_screen_rejects_q0237_q0372_q0800(self) -> None:
        # Exact upstream text from q0237, q0372, q0800
        q0237 = self._make_mock_item(
            "q0237",
            "Relative_Distance",
            stem_text="From the perspective of the photographer, which object in the image is at the shortest distance?",
            opt_texts=[
                "The sprig of eucalyptus leaves on the left side of the tabletop",
                "The open hardcover book",
                "The frosted glass vase with eucalyptus branches",
                "The tall textured terracotta plant pot",
            ],
        )
        q0372 = self._make_mock_item(
            "q0372",
            "Relative_Distance",
            stem_text="From the perspective of the woman wearing black clothes, which object in the image is at the longest distance?",
            opt_texts=["The woman walking", "Backpack", "Mirror on the right", "Helmet"],
        )
        q0800 = self._make_mock_item(
            "q0800",
            "Relative_Size",
            stem_text="Which room is larger?",
            opt_texts=["The room in the picture above", "The room in the picture below"],
        )
        clean_geom = self._make_mock_item(
            "q0000",
            "Relative_Distance",
            stem_text="Starting from the entrance of each room, which room is the farthest and closest from point A?",
            opt_texts=["Room 1, Room 3", "Room 2, Room 1", "Room 3, Room 2", "Room 4, Room 3"],
        )
        self.assertFalse(archsibench.is_direction_free(q0237))
        self.assertFalse(archsibench.is_direction_free(q0372))
        self.assertFalse(archsibench.is_direction_free(q0800))
        self.assertTrue(archsibench.is_direction_free(clean_geom))

    def test_option_permutation_metrics_and_chi2(self) -> None:
        orig_item = self._make_mock_item("q0010", "Relative_Size", answer="A")
        perm_item = archsibench.permute_archsibench_item(orig_item, seed="2026-11-29")
        # Suppose model always predicts "A" regardless of permutation (position bias => flip!)
        orig_rec = {
            "item_id": "q0010",
            "sub_task_type": "Relative_Size",
            "ground_truth": "A",
            "predicted": "A",
            "correct": True,
        }
        perm_rec = {
            "item_id": "q0010__perm",
            "orig_id": "q0010",
            "sub_task_type": "Relative_Size",
            "is_image_options": False,
            "ground_truth": perm_item["answer"],
            "predicted": "A",  # position-biased!
            "correct": False,
            "new_to_orig_label": perm_item["new_to_orig_label"],
        }
        metrics = archsibench.compute_option_permutation_metrics(
            [orig_rec], [perm_rec], n_resamples=200
        )
        self.assertAlmostEqual(metrics["option_permutation_flip_rate"], 1.0)
        self.assertAlmostEqual(metrics["accuracy_drop"], 1.0)
        self.assertIn("chi2", metrics["position_prior_chi2"])

    def test_archsibench_async_runner_with_probes_and_blanked_truncated(self) -> None:
        # Materialize mini local questions.json (2 subtasks: 1 text-option, 1 image-option)
        items = [
            self._make_mock_item("q0001", "Relative_Distance", image_options=False, answer="B"),
            self._make_mock_item(
                "q2650",
                "Optimizing_Spatial_Use",
                image_options=True,
                with_stem_img=False,
                answer="C",
            ),
        ]
        (self.scratch / "questions.json").write_text(json.dumps(items), encoding="utf-8")

        call_idx = {"n": 0}

        def mock_handler(req: httpx.Request) -> httpx.Response:
            call_idx["n"] += 1
            # Simulate one unclosed truncated reasoning completion to verify _blanked_truncated
            if call_idx["n"] == 1:
                content = "<think>Still reasoning about distances..."
                finish = "length"
            else:
                content = "<think>Checked layout.</think>\nAnswer: B"
                finish = "stop"
            return httpx.Response(
                200,
                json={
                    "model": "mock-vlm",
                    "choices": [{"finish_reason": finish, "message": {"content": content}}],
                    "usage": {"prompt_tokens": 150, "completion_tokens": 45, "total_tokens": 195},
                },
            )

        summary = asyncio.run(
            archsibench.run_archsibench(
                base_url="http://mock.local/v1",
                model="mock-vlm",
                data_dir=self.scratch,
                out_dir=self.scratch / "out_archsi",
                seeds=(101, 202, 303),
                run_probes=True,
                transport=httpx.MockTransport(mock_handler),
            )
        )
        self.assertEqual(summary["n_items"], 2)
        self.assertEqual(summary["n_attempts"], 6)
        self.assertEqual(summary["blanked_truncated_count"], 1)
        self.assertIn("option_permutation", summary["probes"])
        self.assertIn("rotation_90", summary["probes"])
        self.assertTrue((self.scratch / "out_archsi" / "summary.json").is_file())
        self.assertTrue((self.scratch / "out_archsi" / "deployment.json").is_file())
        self.assertTrue((self.scratch / "out_archsi" / "measurement.json").is_file())


class TestAECVBench(unittest.TestCase):
    """Tests for AECV-Bench UC1 loader, 5-field native scoring, zero-target FPR/MAPE, and robustness."""

    def setUp(self) -> None:
        self.scratch = _make_scratch_dir("test_aecv")

    def tearDown(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)

    def _create_mini_aecv_dataset(self, n_plans: int = 6) -> Path:
        root = self.scratch / "1 - Full Datasets"
        root.mkdir(parents=True, exist_ok=True)
        for i in range(n_plans):
            pid = f"4000-{i + 1:04d}"
            folder = root / pid
            folder.mkdir(parents=True, exist_ok=True)
            gt = {
                "Door": 4 + i,
                "Window": 3 + (i % 3),
                "Space": 6 + i,
                "Bedroom": 0 if i < 2 else 2,  # include zero-target Bedroom entries!
                "Toilet": 0 if i == 0 else 1,
            }
            # Write UTF-8 BOM on first plan (matches real upstream 4000-xxxx files!)
            meta_bytes = json.dumps(gt).encode("utf-8")
            if i == 0:
                meta_bytes = b"\xef\xbb\xbf" + meta_bytes
            (folder / "metadata.json").write_bytes(meta_bytes)

            im = Image.new("RGB", (320, 240), (245, 245, 245))
            if i == 1:
                # WebP bytes saved with `.jpg` filename (exact upstream bug!)
                (folder / f"{pid}.jpg").write_bytes(_encode_pil_bytes(im, "WEBP"))
            else:
                (folder / f"{pid}.png").write_bytes(_encode_pil_bytes(im, "PNG"))
        return self.scratch

    def test_loader_bom_and_webp_as_jpg(self) -> None:
        ds_dir = self._create_mini_aecv_dataset(6)
        plans = aecv_bench.load_aecv_dataset(ds_dir)
        self.assertEqual(len(plans), 6)
        self.assertEqual(plans[0].ground_truth["Bedroom"], 0)
        self.assertEqual(plans[1].file_ext, ".jpg")
        self.assertEqual(plans[1].mime, "image/webp")

        with self.assertRaises(ValueError):
            aecv_bench.resolve_full_datasets_dir(self.scratch / "all-images")

    def test_native_scoring_zero_target_fpr_and_mape_skip(self) -> None:
        gt_zero = {"Door": 4, "Window": 2, "Space": 5, "Bedroom": 0, "Toilet": 0}
        # Predict Bedroom=2 (zero-target FP!) and Toilet=0 (exact zero!)
        pred_json = json.dumps({"Door": 4, "Window": 3, "Space": 5, "Bedroom": 2, "Toilet": 0})

        recs = []
        for r_idx in range(3):
            scored = aecv_bench.score_aecv_response(
                gt_zero, f"<think>counting...</think>\n```json\n{pred_json}\n```"
            )
            recs.append({"plan_id": "p1", "repeat_idx": r_idx, **scored})

        agg = aecv_bench.aggregate_aecv_results(recs, n_resamples=500)
        # Exact matches: Door, Space, Toilet => 3/5 = 0.6
        self.assertAlmostEqual(agg["mean_accuracy"], 0.6, places=6)
        self.assertAlmostEqual(agg["plan_exact_5of5"], 0.0, places=6)
        self.assertAlmostEqual(agg["element_pass_pow_k"], 0.6, places=6)
        # MAE: (|4-4| + |3-2| + |5-5| + |2-0| + |0-0|) / 5 = 3/5 = 0.6
        self.assertAlmostEqual(agg["mae_overall"], 0.6, places=6)
        # Zero-target FPR: 2 zero-target fields per repeat x 3 repeats = 6; Bedroom FP in all 3 => 3/6 = 0.5
        self.assertEqual(agg["zero_target_fpr"]["fp_count"], 3)
        self.assertEqual(agg["zero_target_fpr"]["zero_target_count"], 6)
        self.assertAlmostEqual(agg["zero_target_fpr"]["rate"], 0.5, places=6)
        # Native MAPE explicitly skips Bedroom (y=0, y_hat=2) => skipped_zero_fp_by_field["Bedroom"] == 3,
        # and Bedroom MAPE is None (all entries skipped), while Toilet MAPE is 0.0 and Window MAPE is 0.5!
        mape_info = agg["native_mape_skipping_zero_fp"]
        self.assertEqual(mape_info["skipped_zero_fp_by_field"]["Bedroom"], 3)
        self.assertIsNone(mape_info["by_field"]["Bedroom"])
        self.assertAlmostEqual(mape_info["by_field"]["Toilet"], 0.0, places=6)
        self.assertAlmostEqual(mape_info["by_field"]["Window"], 0.5, places=6)

    def test_robustness_partition_and_flip_metrics(self) -> None:
        # Verify exact 40/40/40 partition for 120 plans
        fake_plans = [
            aecv_bench.AECVPlan(
                plan_id=f"plan_{i:03d}",
                image_path=self.scratch / "dummy.png",
                ground_truth={f: 1 for f in aecv_bench.FIELDS},
                width=100,
                height=100,
                mime="image/png",
                file_ext=".png",
            )
            for i in range(120)
        ]
        probes = aecv_bench.build_aecv_robustness_probes(fake_plans)
        self.assertEqual(len(probes), 120)
        counts = {p: sum(1 for x in probes if x["perturbation"] == p) for p in aecv_bench.PERTURBATION_TYPES}
        self.assertEqual(counts, {"rot90": 40, "flip180": 40, "style_inv": 40})

        # Verify image perturbations produce valid transformed images
        sample_img = Image.new("RGB", (80, 40), (240, 240, 240))
        self.assertEqual(aecv_bench.perturb_aecv_image(sample_img, "rot90").size, (40, 80))
        self.assertEqual(aecv_bench.perturb_aecv_image(sample_img, "flip180").size, (80, 40))
        inv = aecv_bench.perturb_aecv_image(sample_img, "style_inv")
        self.assertLess(inv.getpixel((10, 10))[0], 50)

        # End-to-end async runner with MockTransport
        ds_dir = self._create_mini_aecv_dataset(6)

        def mock_handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "model": "mock-vlm",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    {"Door": 4, "Window": 3, "Space": 6, "Bedroom": 0, "Toilet": 0}
                                )
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 30, "total_tokens": 230},
                },
            )

        summary = asyncio.run(
            aecv_bench.run_aecv_bench(
                base_url="http://mock.local/v1",
                model="mock-vlm",
                data_dir=ds_dir,
                out_dir=self.scratch / "out_aecv",
                seeds=(101, 202, 303),
                run_robustness=True,
                transport=httpx.MockTransport(mock_handler),
            )
        )
        self.assertEqual(summary["n_plans"], 6)
        self.assertEqual(summary["n_attempts"], 18)
        self.assertIn("robustness", summary)
        self.assertEqual(summary["robustness"]["framing"], "orientation_and_ocr_robustness")
        self.assertTrue((self.scratch / "out_aecv" / "summary.json").is_file())


class TestFloorplanQAFresh(unittest.TestCase):
    """Tests for FloorplanQA-Fresh procedural generator, answer-free renderer, and all 8 graders."""

    def setUp(self) -> None:
        self.scratch = _make_scratch_dir("test_fpqa")

    def tearDown(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)

    def test_procedural_generation_160_rooms_geometry_and_determinism(self) -> None:
        items_a, man_a = floorplanqa_fresh.generate_floorplanqa_fresh_dataset(
            seed="2026-11-29", n_per_family=20, out_dir=None, render_images=False
        )
        items_b, man_b = floorplanqa_fresh.generate_floorplanqa_fresh_dataset(
            seed="2026-11-29", n_per_family=20, out_dir=None, render_images=False
        )
        self.assertEqual(len(items_a), 160)
        self.assertEqual(man_a["dataset_sha256"], man_b["dataset_sha256"])
        self.assertEqual(len(man_a["repeat_subset_ids"]), 40)

        # Verify 20 items per each of the 8 families, valid polygons, strictly inside room & non-overlapping!
        fam_counts = {f: 0 for f in floorplanqa_fresh.TASK_FAMILIES}
        shape_types = set()
        for item in items_a:
            fam_counts[item["task_family"]] += 1
            room = item["room_data"]
            shape_types.add(room["shape_type"])
            rpoly = floorplanqa_fresh.build_room_polygon(room)
            self.assertTrue(rpoly.is_valid)
            self.assertGreater(rpoly.area, 10.0)
            obj_polys = [floorplanqa_fresh.points_to_polygon(o["points"]) for o in room["objects"]]
            self.assertGreaterEqual(len(obj_polys), 4)
            labels = [o["label"] for o in room["objects"]]
            self.assertEqual(len(labels), len(set(labels)), msg=f"Duplicate labels in {item['item_id']}")
            for idx_i, pi in enumerate(obj_polys):
                self.assertTrue(rpoly.buffer(1e-6).covers(pi), msg=f"Outside room in {item['item_id']}")
                for pj in obj_polys[idx_i + 1 :]:
                    self.assertGreater(pi.distance(pj), 0.15, msg=f"Overlap in {item['item_id']}")
            # Verify 100% deterministic grader self-consistency on exact ground truth
            self_grade = floorplanqa_fresh.grade_floorplanqa_item(
                item, f"*Final answer*: {item['answer']}"
            )
            self.assertTrue(self_grade["correct"], msg=f"Self-grade failed on {item['item_id']}: {self_grade}")

        self.assertEqual(fam_counts, {f: 20 for f in floorplanqa_fresh.TASK_FAMILIES})
        self.assertEqual(shape_types, {"rectangle", "l_shape"})

    def test_answer_free_renderer_signature_and_png(self) -> None:
        # Structural guarantee: render_clean_floorplan_png accepts ONLY room_data (no answer/question params!)
        sig = inspect.signature(floorplanqa_fresh.render_clean_floorplan_png)
        self.assertNotIn("answer", sig.parameters)
        self.assertNotIn("question", sig.parameters)
        self.assertNotIn("item", sig.parameters)

        items, _ = floorplanqa_fresh.generate_floorplanqa_fresh_dataset(
            seed="2026-11-29", n_per_family=1, out_dir=self.scratch / "mini_ds", render_images=True
        )
        self.assertEqual(len(items), 8)
        png_path = Path(items[0]["image_path"])
        self.assertTrue(png_path.is_file())
        with Image.open(png_path) as im:
            self.assertEqual(im.size, (1024, 1024))
            arr = np.asarray(im)
            # Non-blank: has both white background and dark architectural ink
            self.assertGreater(arr.max(), 240)
            self.assertLess(arr.min(), 40)

    def test_all_eight_graders_and_shortest_path_edge_cases(self) -> None:
        items, _ = floorplanqa_fresh.generate_floorplanqa_fresh_dataset(
            seed="2026-11-29", n_per_family=1, out_dir=None, render_images=False
        )
        by_fam = {it["task_family"]: it for it in items}

        # 1. pair_distance: tol = max(2%, 0.05m)
        pd_item = by_fam["pair_distance"]
        gt = float(pd_item["answer"])
        self.assertTrue(
            floorplanqa_fresh.grade_floorplanqa_item(pd_item, f"*Final answer*: {gt + 0.04:.3f}")["correct"]
        )
        self.assertFalse(
            floorplanqa_fresh.grade_floorplanqa_item(
                pd_item, f"*Final answer*: {gt + max(0.05, 0.05 * gt) + 0.2:.3f}"
            )["correct"]
        )

        # 2. repositioning: tol = max(2%, 0.05m)
        rp_item = by_fam["repositioning"]
        gt_rp = float(rp_item["answer"])
        self.assertTrue(
            floorplanqa_fresh.grade_floorplanqa_item(rp_item, f"*Final answer*: {gt_rp:.3f}")["correct"]
        )
        self.assertFalse(
            floorplanqa_fresh.grade_floorplanqa_item(rp_item, f"*Final answer*: {gt_rp + 0.5:.3f}")["correct"]
        )

        # 3. view_angle: tol = max(2%, 1.0 deg)
        va_item = by_fam["view_angle"]
        gt_va = float(va_item["answer"])
        self.assertTrue(
            floorplanqa_fresh.grade_floorplanqa_item(va_item, f"*Final answer*: {gt_va + 0.8:.3f}")["correct"]
        )
        self.assertFalse(
            floorplanqa_fresh.grade_floorplanqa_item(
                va_item, f"*Final answer*: {gt_va + max(5.0, 0.1 * gt_va):.3f}"
            )["correct"]
        )

        # 4. free_space & 5. max_box: tol = max(5%, 0.05m²)
        for fam in ("free_space", "max_box"):
            it = by_fam[fam]
            gt_a = float(it["answer"])
            self.assertTrue(
                floorplanqa_fresh.grade_floorplanqa_item(it, f"*Final answer*: {gt_a * 1.04:.3f}")["correct"]
            )
            self.assertFalse(
                floorplanqa_fresh.grade_floorplanqa_item(it, f"*Final answer*: {gt_a * 1.20 + 0.5:.3f}")["correct"]
            )

        # 6. placement: exact bool
        pl_item = by_fam["placement"]
        gt_b = bool(pl_item["answer"])
        self.assertTrue(
            floorplanqa_fresh.grade_floorplanqa_item(pl_item, f"*Final answer*: {gt_b}")["correct"]
        )
        self.assertFalse(
            floorplanqa_fresh.grade_floorplanqa_item(pl_item, f"*Final answer*: {not gt_b}")["correct"]
        )

        # 7. obstruction: exact normalized set match (order-insensitive, underscore/space normalized)
        ob_item = by_fam["obstruction"]
        gt_obs = list(ob_item["answer"])
        rev_formatted = ", ".join(x.replace("_", " ").upper() for x in reversed(gt_obs))
        self.assertTrue(
            floorplanqa_fresh.grade_floorplanqa_item(ob_item, f"*Final answer*: [{rev_formatted}]")["correct"]
        )
        self.assertFalse(
            floorplanqa_fresh.grade_floorplanqa_item(ob_item, "*Final answer*: [nonexistent_item]")["correct"]
        )

        # 8. shortest_path: exact synthetic symmetric-obstacle test for collision, Fréchet, and alt-shortest!
        sym_room = {
            "layout_id": "sym_test",
            "room_type": "living_room",
            "shape_type": "rectangle",
            "room_boundary": [
                {"x": 0.0, "y": 0.0},
                {"x": 6.0, "y": 0.0},
                {"x": 6.0, "y": 6.0},
                {"x": 0.0, "y": 6.0},
            ],
            "walls": [],
            "objects": [
                {"label": "start_obj", "points": floorplanqa_fresh._rect_points(0.5, 2.5, 1.5, 3.5)},
                {"label": "blocker", "points": floorplanqa_fresh._rect_points(2.5, 2.0, 3.5, 4.0)},
                {"label": "goal_obj", "points": floorplanqa_fresh._rect_points(4.5, 2.5, 5.5, 3.5)},
            ],
            "openings": {"doors": [], "windows": []},
        }
        sp_sol = floorplanqa_fresh.solve_shortest_path(sym_room, "start_obj", "goal_obj", clearance=0.10)
        sym_item = {
            "item_id": "sym_test",
            "layout_id": "sym_test",
            "task_family": "shortest_path",
            "room_type": "living_room",
            "room_data": sym_room,
            "params": {"obj1": "start_obj", "obj2": "goal_obj", "clearance": 0.10},
            "answer": sp_sol["path"],
            "answer_meta": {
                "optimal_length": sp_sol["optimal_length"],
                "start_pt": sp_sol["start_pt"],
                "goal_pt": sp_sol["goal_pt"],
                "clearance": 0.10,
            },
        }
        # Exact ground truth passes
        g_gt = floorplanqa_fresh.grade_floorplanqa_item(
            sym_item, f"*Final answer*: {sp_sol['path']}"
        )
        self.assertTrue(g_gt["correct"], msg=g_gt)

        # Straight line through the blocker MUST FAIL with obstacle_collision!
        g_hit = floorplanqa_fresh.grade_floorplanqa_item(
            sym_item, "*Final answer*: [(1.0, 3.0), (5.0, 3.0)]"
        )
        self.assertFalse(g_hit["correct"])
        self.assertEqual(g_hit["grade_detail"]["reason"], "obstacle_collision")

        # Symmetric alternate shortest path going around the OPPOSITE side of `blocker` MUST PASS!
        # Reflect Y coordinates across y=3.0
        alt_path = [(x, round(6.0 - y, 3)) for x, y in sp_sol["path"]]
        g_alt = floorplanqa_fresh.grade_floorplanqa_item(
            sym_item, f"*Final answer*: {alt_path}"
        )
        self.assertTrue(g_alt["correct"], msg=g_alt)

        # Huge suboptimal detour around room perimeter MUST FAIL!
        g_detour = floorplanqa_fresh.grade_floorplanqa_item(
            sym_item, "*Final answer*: [(1.0, 3.0), (1.0, 0.2), (5.0, 0.2), (5.0, 3.0)]"
        )
        self.assertFalse(g_detour["correct"])
        self.assertEqual(g_detour["grade_detail"]["reason"], "suboptimal_path")

    def test_modality_gap_aggregation_and_async_runner(self) -> None:
        # Mock runner where structured_json always answers right and image_only misses half
        items, _ = floorplanqa_fresh.generate_floorplanqa_fresh_dataset(
            seed="2026-11-29",
            n_per_family=2,
            out_dir=self.scratch / "fpqa_ds",
            render_images=True,
        )
        by_id = {it["item_id"]: it for it in items}

        def mock_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            user_content = body["messages"][-1]["content"]
            is_image_mode = isinstance(user_content, list)
            text = user_content[0]["text"] if is_image_mode else user_content
            # Identify item_id from prompt backtick
            iid = next(k for k in by_id if k in text)
            it = by_id[iid]
            if not is_image_mode or iid.endswith("_00"):
                ans = it["answer"]
            else:
                ans = "ERROR"
            return httpx.Response(
                200,
                json={
                    "model": "mock-vlm",
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": f"*Final answer*: {ans}"}}
                    ],
                    "usage": {"prompt_tokens": 300, "completion_tokens": 40, "total_tokens": 340},
                },
            )

        summary = asyncio.run(
            floorplanqa_fresh.run_floorplanqa_fresh(
                base_url="http://mock.local/v1",
                model="mock-vlm",
                data_dir=self.scratch / "fpqa_ds",
                out_dir=self.scratch / "fpqa_out",
                n_per_family=2,
                seeds=(101, 202, 303),
                transport=httpx.MockTransport(mock_handler),
            )
        )
        self.assertAlmostEqual(summary["acc_heldout_json"], 1.0, places=6)
        self.assertAlmostEqual(summary["acc_heldout_img"], 0.5, places=6)
        self.assertAlmostEqual(summary["modality_gap"]["gap"], 0.5, places=6)
        self.assertEqual(summary["modality_gap"]["n_paired_rooms"], 16)
        self.assertTrue((self.scratch / "fpqa_out" / "summary.json").is_file())


class TestSamplingPropagationAndTransportErrors(unittest.TestCase):
    """Regression tests for Issue #2: complete recipe sampling propagation & >50% transport error fail-closed."""

    def setUp(self) -> None:
        self.scratch = _make_scratch_dir("test_sampling_transport")

    def tearDown(self) -> None:
        shutil.rmtree(self.scratch, ignore_errors=True)

    def test_vllm_client_sends_complete_recipe_sampling_thinking_vs_non_thinking(self) -> None:
        think_recipe = REPO_ROOT / "recipes" / "qwen3.8-27b-thinking.yaml"
        non_think_recipe = REPO_ROOT / "recipes" / "qwen3.8-27b-non-thinking.yaml"

        s_think = common.resolve_sampling_config(
            recipe=think_recipe, presence_penalty=0.25, max_tokens=2048
        )
        s_non = common.resolve_sampling_config(
            recipe=non_think_recipe, presence_penalty=0.5, max_tokens=1024
        )
        self.assertEqual(s_think["temperature"], 0.6)
        self.assertEqual(s_think["top_p"], 0.95)
        self.assertEqual(s_think["top_k"], 20)
        self.assertEqual(s_think["chat_template_kwargs"], {"enable_thinking": True})

        self.assertEqual(s_non["temperature"], 0.7)
        self.assertEqual(s_non["top_p"], 0.8)
        self.assertEqual(s_non["top_k"], 20)
        self.assertEqual(s_non["chat_template_kwargs"], {"enable_thinking": False})

        seen: list[dict] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "model": "qwen3.8-27b",
                    "choices": [{"finish_reason": "stop", "message": {"content": "Answer: A"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                },
            )

        async def _call_both() -> None:
            for scfg in (s_think, s_non):
                async with common.VLLMClient(
                    base_url="http://mock.local/v1",
                    model="qwen3.8-27b",
                    default_sampling=scfg,
                    transport=httpx.MockTransport(handler),
                ) as client:
                    await client.chat_completion(
                        [{"role": "user", "content": "test"}],
                        extra_body={"min_p": 0.05},
                    )

        asyncio.run(_call_both())
        self.assertEqual(len(seen), 2)
        # Thinking call
        self.assertEqual(seen[0]["temperature"], 0.6)
        self.assertEqual(seen[0]["top_p"], 0.95)
        self.assertEqual(seen[0]["top_k"], 20)
        self.assertEqual(seen[0]["presence_penalty"], 0.25)
        self.assertEqual(seen[0]["max_tokens"], 2048)
        self.assertEqual(seen[0]["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(seen[0]["min_p"], 0.05)
        # Non-thinking call
        self.assertEqual(seen[1]["temperature"], 0.7)
        self.assertEqual(seen[1]["top_p"], 0.8)
        self.assertEqual(seen[1]["top_k"], 20)
        self.assertEqual(seen[1]["presence_penalty"], 0.5)
        self.assertEqual(seen[1]["max_tokens"], 1024)
        self.assertEqual(seen[1]["chat_template_kwargs"], {"enable_thinking": False})

    def test_core_runners_cli_and_wire_payload_propagate_full_sampling(self) -> None:
        non_think_recipe = REPO_ROOT / "recipes" / "qwen3.6-35b-a3b-fp8-non-thinking.yaml"
        sampling_json = json.dumps(
            {
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
                "presence_penalty": 0.3,
                "max_tokens": 1536,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )

        # CLI parsing for all 3 core eval runners
        for mod, extra in (
            (archsibench, ["--data-dir", str(self.scratch), "--out-dir", str(self.scratch / "o1"), "--model", "m"]),
            (aecv_bench, ["--data-dir", str(self.scratch), "--out-dir", str(self.scratch / "o2"), "--model", "m"]),
            (floorplanqa_fresh, ["--data-dir", str(self.scratch), "--out-dir", str(self.scratch / "o3"), "--model", "m"]),
        ):
            parsed_rec = mod._parse_args([*extra, "--recipe", str(non_think_recipe)])
            res_rec = common.resolve_sampling_from_cli_args(parsed_rec)
            self.assertEqual(res_rec["temperature"], 0.7)
            self.assertEqual(res_rec["top_p"], 0.8)
            self.assertEqual(res_rec["top_k"], 20)
            self.assertFalse(res_rec["enable_thinking"])
            self.assertEqual(res_rec["chat_template_kwargs"], {"enable_thinking": False})

            parsed_json = mod._parse_args([*extra, "--sampling-json", sampling_json])
            res_json = common.resolve_sampling_from_cli_args(parsed_json)
            self.assertEqual(res_json["presence_penalty"], 0.3)
            self.assertEqual(res_json["max_tokens"], 1536)
            self.assertEqual(res_json["chat_template_kwargs"], {"enable_thinking": False})

        # Wire payload verification on ArchSIBench + AECV-Bench + FloorplanQA-Fresh
        arch_dir = self.scratch / "arch_ds"
        img_rel = "images/q0001.png"
        (arch_dir / "images").mkdir(parents=True)
        Image.new("RGB", (256, 256), (240, 240, 240)).save(arch_dir / img_rel)
        (arch_dir / "questions.json").write_text(
            json.dumps(
                [
                    {
                        "id": "q0001",
                        "task_type": "Perception",
                        "sub_task_type": "Relative_Size",
                        "stem": {"text": "Which room is larger?", "images": [{"id": "0", "path": img_rel}]},
                        "options": [{"label": l, "type": "text", "content": l} for l in ("A", "B", "C", "D")],
                        "answer": "A",
                    }
                ]
            ),
            encoding="utf-8",
        )
        seen_arch: list[dict] = []

        def arch_handler(req: httpx.Request) -> httpx.Response:
            seen_arch.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "model": "qwen3.6",
                    "choices": [{"finish_reason": "stop", "message": {"content": "Answer: A"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
                },
            )

        asyncio.run(
            archsibench.run_archsibench(
                base_url="http://mock.local/v1",
                model="qwen3.6",
                data_dir=arch_dir,
                out_dir=self.scratch / "arch_out",
                seeds=(101,),
                recipe=non_think_recipe,
                presence_penalty=0.4,
                max_tokens=1500,
                transport=httpx.MockTransport(arch_handler),
            )
        )
        self.assertEqual(seen_arch[0]["top_p"], 0.8)
        self.assertEqual(seen_arch[0]["top_k"], 20)
        self.assertEqual(seen_arch[0]["presence_penalty"], 0.4)
        self.assertEqual(seen_arch[0]["max_tokens"], 1500)
        self.assertEqual(seen_arch[0]["chat_template_kwargs"], {"enable_thinking": False})

        # AECV-Bench wire payload
        aecv_dir = self.scratch / "aecv_ds" / "1 - Full Datasets" / "p1"
        aecv_dir.mkdir(parents=True)
        (aecv_dir / "metadata.json").write_text(
            json.dumps({"Door": 2, "Window": 1, "Space": 3, "Bedroom": 1, "Toilet": 1}),
            encoding="utf-8",
        )
        Image.new("RGB", (128, 128), (240, 240, 240)).save(aecv_dir / "p1.png")
        seen_aecv: list[dict] = []

        def aecv_handler(req: httpx.Request) -> httpx.Response:
            seen_aecv.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "model": "qwen3.6",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps({"Door": 2, "Window": 1, "Space": 3, "Bedroom": 1, "Toilet": 1})
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        asyncio.run(
            aecv_bench.run_aecv_bench(
                base_url="http://mock.local/v1",
                model="qwen3.6",
                data_dir=self.scratch / "aecv_ds",
                out_dir=self.scratch / "aecv_out",
                seeds=(101,),
                recipe=non_think_recipe,
                presence_penalty=0.2,
                transport=httpx.MockTransport(aecv_handler),
            )
        )
        self.assertEqual(seen_aecv[0]["top_p"], 0.8)
        self.assertEqual(seen_aecv[0]["top_k"], 20)
        self.assertEqual(seen_aecv[0]["presence_penalty"], 0.2)
        self.assertEqual(seen_aecv[0]["chat_template_kwargs"], {"enable_thinking": False})

    def test_majority_transport_or_5xx_errors_fail_without_summary_json(self) -> None:
        # Prepare minimal ArchSIBench + AECV + FloorplanQA datasets
        arch_dir = self.scratch / "arch_err"
        (arch_dir / "images").mkdir(parents=True)
        Image.new("RGB", (64, 64), (200, 200, 200)).save(arch_dir / "images" / "q1.png")
        (arch_dir / "questions.json").write_text(
            json.dumps(
                [
                    {
                        "id": "q1",
                        "task_type": "Perception",
                        "sub_task_type": "Relative_Size",
                        "stem": {"text": "Q?", "images": [{"id": "0", "path": "images/q1.png"}]},
                        "options": [{"label": l, "type": "text", "content": l} for l in ("A", "B", "C", "D")],
                        "answer": "A",
                    }
                ]
            ),
            encoding="utf-8",
        )

        # Speed up retries inside VLLMClient via small backoff in test
        orig_init = common.VLLMClient.__init__

        def _fast_init(self_c, *a, **kw):
            kw.setdefault("retry_backoff_s", 0.001)
            kw.setdefault("max_retries", 2)
            orig_init(self_c, *a, **kw)

        def fail_503(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="Service Unavailable")

        def fail_conn(_req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused")

        arch_out = self.scratch / "arch_err_out"
        aecv_dir = self.scratch / "aecv_err" / "1 - Full Datasets" / "p1"
        aecv_dir.mkdir(parents=True)
        (aecv_dir / "metadata.json").write_text(
            json.dumps({"Door": 1, "Window": 1, "Space": 1, "Bedroom": 0, "Toilet": 0}),
            encoding="utf-8",
        )
        Image.new("RGB", (64, 64), (200, 200, 200)).save(aecv_dir / "p1.png")
        aecv_out = self.scratch / "aecv_err_out"

        fpqa_out = self.scratch / "fpqa_err_out"

        common.VLLMClient.__init__ = _fast_init  # type: ignore[method-assign]
        try:
            with self.assertRaises(common.InfrastructureError):
                asyncio.run(
                    archsibench.run_archsibench(
                        base_url="http://mock.local/v1",
                        model="mock-vlm",
                        data_dir=arch_dir,
                        out_dir=arch_out,
                        seeds=(101, 202, 303),
                        transport=httpx.MockTransport(fail_503),
                    )
                )
            self.assertFalse((arch_out / "summary.json").exists())

            with self.assertRaises(common.InfrastructureError):
                asyncio.run(
                    aecv_bench.run_aecv_bench(
                        base_url="http://mock.local/v1",
                        model="mock-vlm",
                        data_dir=self.scratch / "aecv_err",
                        out_dir=aecv_out,
                        seeds=(101, 202),
                        transport=httpx.MockTransport(fail_conn),
                    )
                )
            self.assertFalse((aecv_out / "summary.json").exists())

            with self.assertRaises(common.InfrastructureError):
                asyncio.run(
                    floorplanqa_fresh.run_floorplanqa_fresh(
                        base_url="http://mock.local/v1",
                        model="mock-vlm",
                        data_dir=self.scratch / "fpqa_err_ds",
                        out_dir=fpqa_out,
                        n_per_family=1,
                        seeds=(101,),
                        transport=httpx.MockTransport(fail_503),
                    )
                )
            self.assertFalse((fpqa_out / "summary.json").exists())

            # Minority transport failure (1/3 = 33.3% <= 50%) should STILL succeed & write summary.json
            calls = {"n": 0}

            def minority_fail(_req: httpx.Request) -> httpx.Response:
                calls["n"] += 1
                if calls["n"] <= 2:  # 1st attempt fails both retries -> 1 failed record out of 3
                    return httpx.Response(503, text="transient")
                return httpx.Response(
                    200,
                    json={
                        "model": "mock-vlm",
                        "choices": [{"finish_reason": "stop", "message": {"content": "Answer: A"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
                    },
                )

            ok_out = self.scratch / "arch_minority_ok"
            summary = asyncio.run(
                archsibench.run_archsibench(
                    base_url="http://mock.local/v1",
                    model="mock-vlm",
                    data_dir=arch_dir,
                    out_dir=ok_out,
                    seeds=(101, 202, 303),
                    concurrency=1,
                    transport=httpx.MockTransport(minority_fail),
                )
            )
            self.assertTrue((ok_out / "summary.json").is_file())
            self.assertAlmostEqual(summary["macro_acc"], 2.0 / 3.0, places=4)
        finally:
            common.VLLMClient.__init__ = orig_init  # type: ignore[method-assign]


if __name__ == "__main__":
    unittest.main()
