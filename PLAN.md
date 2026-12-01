# Master Plan: Open-Weight Multimodal Models for Physical Architecture & AEC on vLLM

**Status:** Complete (`21/21` profiles evaluated: `18` qualified across all 6 stages + `3` documented `infeasible_on_a100_vllm`; canonical `results/warehouse.json`, 7 high-level article charts + 11 in-depth technical charts, interactive `report/index.html`, accessible `report/ARTICLE.md`, and in-depth `report/TECHNICAL_REPORT.md` published and audited)  
**Core Question:** *Among the most widely used open-weight multimodal models fitting an accessible **Single 80GB GPU (`vLLM`, `TP=1`)**, which models sit on the true Pareto frontier of **architectural intelligence, multi-run consistency (`pass^3`), robustness & held-out generalization, interactive studio budget retention, speed (`TTFT`/`TTFA`/`TPS`), GPU power efficiency, and self-hosted cost per task**?*

**Non-Negotiable Scope & Framing:**
- **Strictly `vLLM`-standardized** (`vllm/vllm-openai@sha256:b9f6c249f4cc7868ef1b8c214be8ffe28460da910b08ddbd3608da908b530797`, `vllm 0.34.1rc1.dev319+g70b67cf80`, `SM 8.0` A100 80GB — zero SGLang, zero llama.cpp).
- **Strictly open-weight models** — zero closed or consumer API platforms (no Claude, OpenAI/GPT/ChatGPT, Gemini consumer/API surfaces, or serverless API aggregators).
- **About the benchmarks and models, NOT Kubernetes/AKS** — AKS on `Standard_NC24ads_A100_v4` (`centralus`) is strictly an execution detail and compute price reference in the methodology appendix.
- **Native deterministic scoring + empirical robustness & fresh held-out audit** — every benchmark uses its native deterministic scoring (with upstream bugs audited and patched transparently), paired with item-validated invariance probes, clean-sheet false-positive traps, freshly injected blueprint defects, and freshly synthesized answer-free unseen floorplans.

---

## 1. Benchmark Selection & Audited Upstream Fixes

14 benchmark and methodology repositories plus 22 open-weight labs were audited prior to implementation:

- **Pinned Execution Runtime:** `2 × Standard_NC24ads_A100_v4` (`centralus`, `81,920 MiB` VRAM, NVIDIA driver `580.159.04`, local `/mnt/nvme`), running pinned `vllm 0.34.1rc1.dev319+g70b67cf80` (`torch 2.14.0+cu130`, `CUDA 13.0`).
- **Four-Track Evaluation Suite (Full Spec in `METHODOLOGY.md`):**
  1. **Core 1 — `ArchSIBench` (Stratified-102 × `k=3` + 51 opt-perm + 27 rot90 = 384 attempts):** Fixes upstream `eval.py:104–112` `256px` stem-crush bug (`max_long_side=1024`) and `q1490` `"sub_task_tye"` typo.
  2. **Core 2 — `AECV-Bench UC1` (Stratified-60 × `k=3` + 60 rot90/flip180/style_inv probes = 240 attempts):** Loads directly from `1 - Full Datasets/` (bypassing 120 broken symlinks), reads `utf-8-sig` metadata, detects MIME via magic bytes (3 WebP-as-`.jpg` files), and caps long side at `1536px` so `3840px` CAD scans fit inside every VLM encoder cache while preserving door arcs and labels.
  3. **Core 3 — `Nomic AEC-Bench` (Stratified-27 × `k=3` = 81 trials + 12 clean twins + 9 fresh PyMuPDF defects):** Runs inside `NomicStirrupAgent` (`evals/nomic_aec.py`), our self-contained pinned `Stirrup`-protocol constant agent harness with `unshare --net --pid --fork --kill-child setpriv --reuid=65534` isolation and root-owned `0700` verifier staging. Excludes 16/24 broken `cross-reference-tracing` verifiers (`180` eligible tasks), symlinks `/workspace/sheet.pdf` on `detail-technical-review`, and pre-creates `/logs/verifier`.
  4. **Held-Out 4 — `FloorplanQA-Fresh` (80 unseen procedural rooms, paired Image-Only vs. Structured-JSON = 320 attempts):** Self-contained procedural rectilinear room generator (seed `2026-11-29`) with strictly answer-free `1024×1024` metric-grid rendering and unit-appropriate tolerances.
- **Confirmed Exclusions:** `BIM-Edit` (text-only IfcOpenShell coding, no public eval repo), `FloorPlanBench` (classical NSGA-II/SA optimizer), `EngDesign-Open` (only 7/63 structural tasks), `MMArch` (unreleased), `StructureClaw-Bench` (deferred to v1.1), `AECBench` (text-only Chinese GB-code exam), `DS2D` (2024 LoRA fine-tune).

---

## 2. Single-A100 80GiB Open-Weight Model Roster (21 Profiles Across 13 Labs)

All 21 profiles are pinned by exact Hugging Face commit SHA in `recipes/<profile_id>.yaml`:

### Wave 1 — Flagship Cohort (12 Profiles Across 8 Labs)

| # | Lab | Profile & HF Pin | Arch & Params | VRAM (GiB) | Live SM 8.0 vLLM Status & Launch Notes |
|---:|---|---|---|---:|---|
| 1 | Thinking Machines | `inkling-2-mini` (`c9d02830`) | Looped MoE 26.4B / 5.4B eff. | 18.78 | **Completed (6/6)** · `HummingExperts`, `--no-enable-prefix-caching`, `inkling` parsers |
| 2 | Alibaba Qwen | `qwen3.8-27b-thinking` (`37561816`) | Dense Hybrid 27.8B (BF16) | 51.75 | **Completed (6/6)** · `qwen3` / `qwen3_coder` parsers |
| 3 | Alibaba Qwen | `qwen3.8-27b-non-thinking` (`37561816`) | Dense Hybrid 27.8B (BF16) | 51.75 | **Completed (6/6)** · Controlled non-thinking ablation |
| 4 | Alibaba Qwen | `qwen3.8-27b-fp8` (`c3a462cc`) | Dense Hybrid 27.8B (FP8 Marlin) | 28.75 | **Completed (6/6)** · Controlled BF16 vs. FP8 parity check |
| 5 | Alibaba Qwen | `qwen3.6-35b-a3b-fp8-thinking` (`c653bba4`) | Hybrid MoE 35.9B / 3B (FP8) | 34.89 | **Completed (6/6)** · `--moe-backend marlin`, `VLLM_USE_DEEP_GEMM=0` |
| 6 | Alibaba Qwen | `qwen3.6-35b-a3b-fp8-non-thinking` (`c653bba4`) | Hybrid MoE 35.9B / 3B (FP8) | 34.89 | **Completed (6/6)** · Controlled non-thinking ablation |
| 7 | Google | `gemma-4-31b-it` (`842da379`) | Dense 31.3B (BF16) | 58.25 | **Completed (6/6)** · `gemma4` parsers, `max_soft_tokens=1120` |
| 8 | Google | `gemma-4-26b-a4b-it` (`4d7ae498`) | Sparse MoE 25.8B / 4B (BF16) | 48.07 | **Completed (6/6)** · `gemma4` parsers, `max_soft_tokens=1120` |
| 9 | Meta | `muse-glimmer-30b` (`1297fd7d`) | Dense 29.8B + ViT-G/14 (BF16) | 55.46 | **Completed (6/6)** · `--generation-config auto`, `muse_glimmer` parsers, explicit-schema AECV (`--no-structured-output` due to vLLM `muse_glimmer` xgrammar bug) |
| 10 | Shanghai AI Lab | `internvl3.5-30b-a3b-hf` (`647fbc96`) | Sparse MoE 30.8B / 3.6B (BF16) | 57.46 | **Completed (6/6)** · Native `40960` ctx (`reduced_context: true`), non-thinking, `16384` batched/encoder budget, `tool_calling_unsupported` |
| 11 | OpenBMB | `minicpm-v-4.7-35b-a3b-fp8` (`4b7b0537`) | Hybrid MoE 35.2B / 3B (FP8) | 35.40 | **Infeasible (SM 8.0 vLLM)** · Upstream vLLM `minicpmv4_6.py:1716` `cuda:0`/`cpu` tensor mismatch |
| 12 | Baidu | `ernie-4.5-vl-28b-a3b-thinking` (`e7487b6f`) | Hetero MoE 29.7B / 3B (BF16) | 55.27 | **Infeasible (pinned image)** · Custom HF modeling requires missing `decord` package |

### Wave 2 — Compact Anchors & Quantized 100B+ MoEs (9 Profiles Across 7 Labs)

| # | Lab | Profile & HF Pin | Arch & Params | VRAM (GiB) | Live SM 8.0 vLLM Status & Launch Notes |
|---:|---|---|---|---:|---|
| 13 | Z.ai GLM | `glm-4.6v-flash` (`411bb4d7`) | Dense 10.3B (BF16) | 19.17 | **Completed (6/6)** · `glm45` parsers + `<|begin_of_box|>` answer normalization |
| 14 | Moonshot Kimi | `kimi-vl-a3b-thinking-2506` (`aa173098`) | MLA MoE 16.4B / 2.8B (BF16) | 30.56 | **Completed (6/6)** · Inline `◁think▷` normalizer, `tool_calling_unsupported` |
| 15 | Z.ai GLM | `glm-4.6v-awq-4bit` (`bae3b086`) | Quant MoE 107.7B / 12B (W4A16) | 60.65 | **Completed (6/6)** · `32768` ctx (`reduced_context: true`), `glm45` parsers |
| 16 | Meta | `llama-4-scout-w4a16` (`e8b8a7ca`) | Quant MoE 109.4B / 17B (W4A16) | 60.42 | **Completed (6/6)** · `32768` ctx (`reduced_context: true`), `tool_calling_unsupported` |
| 17 | StepFun | `step3-vl-10b` (`5026053b`) | Dense 10.2B + 1.8B PE-Enc (BF16) | 18.95 | **Completed (6/6)** · `--trust-remote-code`, `deepseek_r1` / `hermes` parsers |
| 18 | Xiaomi MiMo | `mimo-v2.6-distill-qwen-9b` (`4ebd5043`) | Dense 9.4B (BF16) | 17.53 | **Completed (6/6)** · `qwen3` / `mimo` parsers |
| 19 | Mistral AI | `ministral-3-14b-reasoning-2512` (`5d85865c`) | Dense 14.0B (BF16) | 25.97 | **Completed (6/6)** · `send_chat_template_kwargs: false` (Tekken tokenizer), `mistral` parsers |
| 20 | Alibaba Qwen | `qwen3.5-9b` (`c2022362`) | Dense 9.65B (BF16) | 17.98 | **Completed (6/6)** · `qwen3` / `qwen3_coder` parsers |
| 21 | DeepSeek | `deepseek-vl2` (`f363772d`) | MLA MoE 27.5B / 4.5B (BF16) | 51.19 | **Infeasible (context gate)** · Native `max_position_embeddings=4096 < 32768` minimum |

### Transparently Disqualified Major Open-Weight Labs / Models (Published in Report)
- **Multi-GPU Giants (>80 GiB):** `DeepSeek-V4.1-Flash-1017` (475.25 GiB), `DeepSeek-V4-Flash-Vision-Exp` (156.29 GiB), `Kimi-K3.1-Pro` (1,454 GiB), `Kimi-K2.7-Code` (554 GiB), `Qwen3.8-Flash-Next-FP8` (172.78 GiB), `GLM-5.3-Flash` (305.79 GiB), `GLM-4.6V-FP8` (102.45 GiB), `Hy4-FP8` (732 GiB), `Hy4-flash-FP8` (267 GiB), `MiniMax-M3.1-Flash` (235.08 GiB), `Step-3.7-Flash-NVFP4` (120.37 GiB), `LongCat-2.5-W4A4` (1,244 GiB), `LongCat-Flash-Omni-FP8` (621 GiB), `Ling-3.2-air` (120.40 GiB), `ERNIE-4.5-VL-424B` (789 GiB), `Inkling-2-Small` (393 GiB), `Muse-Spark-Open-NVFP4` (533 GiB).
- **Borderline OOM / SM 8.0 Kernel Traps:** `Qwen3.5-122B-A10B-GPTQ-Int4` (73.45 GiB weights alone), `Nemotron-3.5-Super-VL-120B-NVFP4` (69.86 GiB, `vram_min=91 GiB`), `Ling-3.0-flash-VL-int4/fp4` (70.85 GiB OOM / SM 8.0 UE8M0 `[128,128]` trap), `InternVL3_5-38B-HF` (71.51 GiB).
- **Not in Upstream vLLM v0.34+:** `tencent/Hy-Embodied-VLM-1.0` (56.86 GiB, plugin pinned to legacy `vllm==0.14.1`), `inclusionAI/Ming-Lite-Omni-1.5`, `meituan-longcat/LongCat-Next`.
- **Non-Multimodal or Non-Generative:** `openai/gpt-oss-20b` & `120b` (text-only), `baselabs/{joey,elephant,mammoth,groundhog,bison}-1` (non-generative slot-decision classifiers), `ByteDance-Seed` (`Seed-OSS-36B` text-only).

---

## 3. Multi-Phase Execution & Review Gates

| Phase | Status | Milestone & Verification |
|---|---|---|
| **Phase 1 — Discovery** | **Done** | 3 parallel discovery agents audited 22 labs, upstream vLLM SM 8.0 kernels/parsers, cluster runtime, and 9 candidate AEC benchmarks. |
| **Phase 2 — Methodology** | **Done** | Hardened `METHODOLOGY.md`, `PLAN.md`, `AGENTS.md`, and `tools/check_leaks.py` (9/9 leak tests) through 2 rounds of independent LLM Review Gate #1 (`rubber-duck`). |
| **Phase 3 — Harness & Viz Build** | **Done** | Built 21 pinned recipes, AKS/ACR/Blob scripts, all 4 deterministic eval + perturbation/counterfactual runners, 3-layer vLLM perf/power suite, orchestrator, and 11-chart bespoke SVG/Chrome PNG/HTML viz engine (89/89 unit & contract tests passing after Review Gate #2 & #3). |
| **Phase 4 — Infra & Pilot** | **Done** | Provisioned SFI-compliant supporting storage, pull-only ACR scope map/token, pinned-digest A100 workers, verified `unshare` sandbox isolation, and calibrated token/batch budgets via live 2-node pilot. |
| **Phase 5 — Parallel Waves** | **Done (21/21)** | Executed all 21 profiles across both A100 nodes (`18` qualified 6/6 + `3` documented infeasible), reconciled within `1e-6`, and cleared worker pods. |
| **Phase 6 — Visuals, Reports & Gate #3** | **Done** | Reconciled `results/warehouse.json`, rendered 7 accessible article charts (`report/article_charts/`) + 11 technical SVG/2× PNG charts (`report/charts/`) + interactive `report/index.html`, published `report/ARTICLE.md`, `report/TECHNICAL_REPORT.md`, & `README.md`, and passed independent reviews + full history zero-leak scan. |

---

## 4. Bespoke Artificial Analysis–Style Visualization Portfolio (11 Charts)

Generated via pure deterministic SVG (`viz/charts.py`) + headless Chrome 2× Retina PNG (`viz/render_png.py`, `2400px` wide) + zero-CDN interactive `report/index.html` (`viz/build_interactive.py`):
1. **Hero 1 — AEC Open Intelligence Index vs. Self-Hosted Cost per 100 Tasks** (`centralus` PAYG $4.15/hr @ 50% util + 3-Yr RI $1.54/hr band, dashed Pareto frontier)
2. **Hero 2 — AEC Open Intelligence Index vs. End-to-End Time per Task** (with 60s / 5-min studio interactive threshold)
3. **Overall AEC Index & Per-Pillar Grouped Leaderboard** (`ArchSIBench`, `AECV-Bench UC1`, `Nomic AEC-Bench`, paired cluster bootstrap 95% CIs, macro vs. pop-weighted, Thinking vs. Non-Thinking delta badges, infeasible section)
4. **Robustness & Anti-Benchmaxing Audit** (Public vs. Perturbed/Permuted `Δ_inv` vs. Zero-Contamination `FloorplanQA-Fresh` + `Nomic` Clean-Sheet FPR w/ 95% Wilson CIs + Option-Perm Flip Rate)
5. **Multi-Run Consistency (`pass@1` vs. `pass@3` vs. `pass^3`)** (VIALS-AA-style stacked `3/3`, `2/3`, `1/3`, `0/3` bars)
6. **Interactive Budget Inversion & Reasoning Truncation Audit** (60s/5m studio budget vs. 64K uncapped ghost ceiling + `Context Overruns %` & Pipette `_blanked_truncated %`)
7. **Multimodal Latency & Speed Dashboard** (Layer A `TTFT`, `TTFA`, `Decode TPS`, `Full-Duration Output TPS` across 1/5/15-sheet drawings)
8. **vLLM Concurrency & GPU Power Pareto Frontier (`AA-SLT` + `AA-AgentPerf`)** (`P25` per-agent speed vs. Aggregate TPS per GPU and **per kW** measured GPU power across `c=1..32` with Interactive & Batch SLO lines)
9. **Compute Proxy & Token Economy** (`AEC Index` vs. `Eff. Active Params × Mean OutTok/Task` + stacked per-task token economy)
10. **Self-Hosted Utilization & Commitment Cost Curves** (`$/100 AEC Tasks` across 20%–90% utilization for PAYG / 1-Yr RI / 3-Yr RI / Spot)
11. **Diagnostic Panels** (`ArchSIBench` 5-dimension spatial heatmap, `NomicStirrupAgent` tool-call anatomy, and `FloorplanQA-Fresh` paired JSON-vs-Image **Modality Gap** slope chart)
