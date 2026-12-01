# Open-Weight Multimodal Models for Physical Architecture and AEC on a Single A100 (vLLM): In-Depth Technical Report

*By Johnson Shi*

- **Benchmark Release:** `v1.0.0`
- **High-Level AEC Article:** [`ARTICLE.md`](ARTICLE.md)
- **Interactive Explorer:** [`index.html`](index.html)
- **Methodology:** [`METHODOLOGY.md`](../METHODOLOGY.md)
- **vLLM Recipes:** [`recipes/`](../recipes/)

Architectural and engineering drawings are a tough stress test for multimodal models. A floorplan or construction sheet packs vector geometry, symbol conventions, room topologies, schedules, and cross-sheet callouts into dense visual layouts. Unlike natural photographs, a single misread door arc, rotated north arrow, or skipped keynote changes the physical meaning of the drawing.

I built **AEC Open-Bench v1.0** to evaluate self-hostable open-weight vision-language models (VLMs) on physical architecture and Architecture, Engineering, and Construction (AEC) tasks under one strict hardware constraint: a **single NVIDIA A100 80GB PCIe GPU (`SM 8.0`)** running **pinned upstream `vLLM` (`0.34.1rc1.dev319+g70b67cf80`)**. Every comparison in this study is strictly among open-weight models running inside that equal 80.00 GiB VRAM envelope. All intelligence scores, robustness audits, repeatability metrics, latency percentiles, concurrency curves, and live GPU Watt measurements come from the exact same pinned vLLM container, Hugging Face commit SHA, quantization format, and parser configuration.

---

## 1. Executive Summary and Key Findings

1. **Google's `Gemma-4-31B-IT` (`40.4 ± 3.2`) and Meta's `Muse-Glimmer-30B` (`40.0 ± 2.5`) tie at the top of the uncapped AEC Open Intelligence Index.** Their 0.4-point separation sits well inside paired bootstrap noise. On the eligible-population-weighted estimand, `Muse-Glimmer-30B` edges into first place at `40.1` versus `39.1` for `Gemma-4-31B-IT`. Both are dense ~30B BF16 thinking models consuming 55 to 58 GiB of VRAM.
2. **`Qwen3.6-35B-A3B-FP8 (Non-Thinking)` dominates the cost, speed, and interactive studio Pareto frontier.** Activating only 3.0B parameters per token, it scores `34.5 ± 2.8` on the AEC Open Intelligence Index (`35.0` population-weighted, 5th overall) while delivering `167.0 tok/s` single-stream decode, `878.7 tok/s` peak batched throughput, and a replay-estimated self-hosted on-demand cost of **`$2.21` per 100 AEC replay tasks** (`$0.82` on a 3-year Reserved Instance). That is 4.2x cheaper and 7.3x faster per stream than `Gemma-4-31B-IT`.
3. **The "Overthinking Trap" severely penalizes chain-of-thought models on dense floorplan element counting.** In controlled ablations using identical model weights and commits, `Qwen3.6-35B-A3B-FP8 (Non-Thinking)` beats its `Thinking` counterpart by **`+7.6` index points** (`34.5` vs. `26.9`), and `Qwen3.8-27B (Non-Thinking)` beats its `Thinking` mode by **`+3.4` points** (`34.0` vs. `30.6`). On `AECV-Bench UC1` floorplan counting, thinking mode triggers repetitive room-by-room self-doubt loops that hit the 12,288-token cap on `70.6%` (`Qwen3.6-35B`) and `47.8%` (`Qwen3.8-27B`) of plans. Conversely, thinking mode produces massive gains on zero-contamination metric geometry (`FloorplanQA-Fresh Image-Only`: `+24.6` points on `Qwen3.8-27B` and `+12.9` points on `Qwen3.6-35B`) and doubles multi-turn agentic review rewards.
4. **Enforcing a 60-second interactive studio latency budget completely inverts the leaderboard.** Dense 30B thinking models (`Gemma-4-31B-IT` at `22.8 tok/s` and `Muse-Glimmer-30B` at `25.8 tok/s`) generate 2,360 to 3,230 output tokens per task. Under a 60-second single-stream workstation budget, `Gemma-4-31B-IT` plunges `-21.8` points (`40.4` to `18.6`) and `Muse-Glimmer-30B` plunges `-24.0` points (`40.0` to `16.0`). Fast non-thinking models (`Qwen3.6-35B Fast` at `34.5`, `Qwen3.8-27B Fast` at `33.0`, `Llama-4-Scout-W4A16` at `31.9`) together with concise quantized or compact dense thinking models (`GLM-4.6V-AWQ` at `31.9`, `GLM-4.6V-Flash` at `31.3`, `Ministral-3-14B` at `30.3`) sweep the top six interactive studio ranks.
5. **FP8 Marlin W8A16 quantization on A100 `SM 8.0` preserves single-turn spatial accuracy and halves VRAM.** Comparing `Qwen3.8-27B` in native BF16 (`51.75 GiB`) against `Qwen3.8-27B-FP8` (`28.75 GiB`) on identical frozen items yields `59.8%` vs. `59.8%` on `ArchSIBench`, `27.1%` vs. `27.0%` on `AECV-Bench UC1`, and `72.9%` vs. `77.1%` (1st overall) on `FloorplanQA-Fresh (Image-Only)`. Because `SM 8.0` lacks native FP8 Tensor Cores and executes FP8 weights via Marlin W8A16 dequantization kernels, FP8 speeds up memory-bandwidth-bound `c=1` decode by `+69%` (`46.3` vs. `27.4 tok/s`), yet its clean Layer B peak aggregate throughput (`193.8 tok/s` at `c=16`, `197.0 tok/s` raw at `c=32`) plateaus `7.3%` below native BF16 (`209.2 tok/s` at `c=16`).
6. **Public benchmark scores correlate with unseen synthetic floorplans ($\rho = 0.764$), but expose sharp visual bottlenecks in compact models.** Across all 18 models, public `ArchSIBench` accuracy correlates at Spearman $\rho = 0.764$ ($p = 0.00022$) with zero-contamination `FloorplanQA-Fresh (Image-Only)`. However, several models with high public MCQ scores collapse when reading metric coordinates directly from unseen images: `Step3-VL-10B` drops from `63.1%` on `ArchSIBench` to `23.3%` on `FloorplanQA-Fresh (Image-Only)` (`+32.9` point JSON-to-Image modality gap), and `Llama-4-Scout-W4A16` drops to `15.8%` (`+34.2` point modality gap).
7. **Multi-turn agentic PDF construction review remains an open frontier, peaking at `8.4%`.** On `Nomic AEC-Bench` inside the sandboxed `NomicStirrupAgent` harness (`15` turns max, `240s` trial wall-clock timeout), `Ministral-3-14B-Reasoning-2512` (`8.4%`) and `Qwen3.6-35B-A3B-FP8 (Thinking)` (`7.4%`) beat every 30B dense model. Dense 30B models spend 25 to 45 seconds per turn and exhaust the 240-second deadline before writing `/workspace/output.jsonl`. Furthermore, on verified clean-sheet counterfactuals, `80%` to `100%` of trials that emitted JSONL across `Step3-VL-10B`, `Ministral-3-14B`, `MiMo-v2.6-9B`, `Qwen3.5-9B`, and `Qwen3.6-35B (Thinking)` fabricated non-existent defects.

How to read the two Pareto charts below: **upper-left is better** (higher AEC Open Intelligence Index at lower self-hosted cost in the first chart, and higher index with shorter single-agent replay time in the second chart).

![Cost vs. Intelligence Pareto Frontier](charts/01_hero_pareto_cost.png)

![Multi-Turn Agent Replay E2E Time vs. Intelligence Pareto Frontier](charts/02_hero_pareto_speed.png)

---

## 2. Scope, Single-A100 Hardware Envelope, and Evaluation Suite

### 2.1 The Single-A100 80GB (`SM 8.0`) Qualification Contract

All evaluations ran on a single **NVIDIA A100 80GB PCIe GPU** (`Standard_NC24ads_A100_v4` in Azure `centralus`, `SM 8.0`, `81,920 MiB = 80.00 GiB` HBM2e, NVIDIA driver `580.159.04`, 24 vCPU, 220 GiB host RAM, local NVMe) using a single pinned `vLLM` container image (`vllm/vllm-openai@sha256:b9f6c249f4cc7868ef1b8c214be8ffe28460da910b08ddbd3608da908b530797`, `vllm 0.34.1rc1.dev319+g70b67cf80`, `torch 2.14.0+cu130`, `TP=1`).

To enter the study, each model profile had to fit inside 80.00 GiB of VRAM with a BF16 KV cache (`--kv-cache-dtype auto`) at `--max-model-len >= 32768` (standard target `65536`) and pass four live pre-run qualification gates (`Q1` model alias health, `Q2` context length verification, `Q3` native PNG multimodal completion, and `Q4` direct HTTP/1.1 SSE streaming with usage accounting). Two non-blocking capability sub-gates tested native non-streaming tool calling (`Q5a`) and exact output length control via `ignore_eos: true` (`Q5b`). Prefix caching (`--no-enable-prefix-caching`) and speculative decoding were disabled across all models to ensure identical cache semantics.

I evaluated **21 open-weight VLM profiles across 13 model families and labs**:
- **18 profiles passed live qualification** and completed the full benchmark campaign:
  - **Dense BF16 & FP8 VLMs (9B to 31B):** `Gemma-4-31B-IT` (Google), `Muse-Glimmer-30B` (Meta Superintelligence Labs), `Qwen3.8-27B` in `Thinking`, `Non-Thinking`, and `FP8` (Alibaba Qwen), `Ministral-3-14B-Reasoning-2512` (Mistral), `GLM-4.6V-Flash` (Z.ai GLM), `Step3-VL-10B` (StepFun), `Qwen3.5-9B` (Alibaba Qwen), and `MiMo-V2.6-Distill-Qwen-9B` (Xiaomi MiMo).
  - **Sparse & Quantized MoE VLMs (16B to 109B total, 2.8B to 17B active):** `Llama-4-Scout-W4A16` (Meta, 109.4B total / 17.0B active), `GLM-4.6V-AWQ-4bit` (Z.ai, 107.7B total / 12.0B active), `Qwen3.6-35B-A3B-FP8` in `Thinking` and `Non-Thinking` (Alibaba Qwen, 35.9B total / 3.0B active), `InternVL3.5-30B-A3B-HF` (Shanghai AI Lab, 30.8B total / 3.6B active), `Gemma-4-26B-A4B-IT` (Google, 25.8B total / 4.0B active), and `Kimi-VL-A3B-Thinking-2506` (Moonshot Kimi, 16.4B total / 2.8B active).
  - **Looped MoE VLM:** `Inkling-2-Mini` (Thinking Machines, 26.4B total / 5.4B active via `HummingExperts` runtime).
- **3 profiles failed startup or live qualification on `vLLM 0.34.1rc1` (`SM 8.0`)** and are logged transparently under `results/infeasible/` as `infeasible_on_a100_vllm`:
  - `MiniCPM-V-4.7-35B-A3B-FP8` (OpenBMB, commit `4b7b0537`, `35.40 GiB` loaded): crashed during vLLM multimodal vision profiling (`RuntimeError: Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` in `resampler.forward`).
  - `ERNIE-4.5-VL-28B-A3B-Thinking` (Baidu, commit `e7487b6f`, `55.27 GiB` loaded): exited during engine initialization (`ModuleNotFoundError: No module named 'decord'` inside `Ernie4_5_VLProcessor`).
  - `DeepSeek-VL2` (DeepSeek, commit `f363772d`, `51.19 GiB` loaded): incompatible with the 32K+ context contract (`max_position_embeddings=4096`) and vision encoder `xformers` initialization requirements on this vLLM build.
- **Frontier labs outside the single-A100 VLM envelope:** Multi-GPU flagship MoEs exceeding 80 GiB even at 4-bit quantization (`DeepSeek-V4`, `Kimi-K3.1`, `Step-4.1`, `MiniMax-M3.1`, `LongCat-2.5`, `Ling-3.2`) and text-only open-weight releases without native vision encoders (`gpt-oss`, `Hy4`, `Base Labs`) are outside the single-A100 multimodal scope.

### 2.2 The Four-Track Evaluation Suite and Upstream Bug Fixes

The **AEC Open Intelligence Index (v1.0)** (0 to 100) is an equal-weighted macro average (1/3 each) of three core benchmarks spanning spatial perception, CAD element counting, and multi-turn agentic construction document review. A fourth held-out procedural benchmark (`FloorplanQA-Fresh`) is reported side-by-side as a zero-contamination generalization check. Full protocol specifications are documented in [`METHODOLOGY.md`](../METHODOLOGY.md).

| Track | Benchmark & Source | Frozen Eval Set & Repeats | Native Metric & Pass Rule | Audited Upstream Fixes Applied |
|---|---|---|---|---|
| **Core 1** | **ArchSIBench** (`ArchSIBench/ArchSIBench`, commit `96c8aeef`) | **Stratified-102** (`6 × 17` subtasks across 5 spatial dimensions) × **`k=3`** seeds (`306` core attempts) + `78` invariance probes (`384` total) | Exact MCQ letter match (`A–D`) after reasoning-markup normalization (`macro` & `pop_weighted`). `pass^3` requires 3/3 exact repeats. | Fixed upstream `eval.py:104-112` bug that crushed single-image floorplans to `256px` (preserved `1024px` long side). Normalized `"sub_task_tye"` typo on `q1490`. |
| **Core 2** | **AECV-Bench UC1** (`AECFoundry/AECV-Bench`, commit `e6f9364`) | **Stratified-60** (`20` per element-count complexity tertile from `120` verified plans, `1536px` long side) × **`k=3`** (`180` core attempts) + `60` orientation/style probes (`240` total) | Native 5-field element exact-match accuracy (`Door`, `Window`, `Space`, `Bedroom`, `Toilet`), plus `plan_exact_5of5`, **MAE**, and **Zero-Target FPR**. | Bypassed 120 broken symlinks in `all-images/`; decoded 17 UTF-8 BOM metadata files (`utf-8-sig`); detected 3 WebP files misnamed `.jpg` via magic bytes. |
| **Core 3** | **Nomic AEC-Bench** (`nomic-ai/aec-bench`, commit `3f50ae8`) in `NomicStirrupAgent` | **Stratified-27 verified tasks** (`3 × 9` families from `180` eligible tasks) × **`k=3`** (`81` agent trials, `max_turns=15`, `timeout=240s`) + `12` clean twins + `9` fresh defects (`102` total) | Mean native `tests/test.sh` reward in `[0.0, 1.0]` (`macro` & `pop_weighted`). Binary pass: `reward == 1.0`. | Excluded 16/24 broken upstream `cross-reference-tracing` verifiers (`matches >= 2` against 1-item keyword lists). Symlinked `/workspace/sheet.pdf`; isolated `gt.json` in `0700` root directories under `unshare` sandbox. |
| **Held-Out 4** | **FloorplanQA-Fresh** (Procedural generator, seed `2026-11-29`) | **80 newly synthesized unseen rooms** (`10 × 8` geometry families), paired **`Image-Only`** vs. **`Structured-JSON`** (`320` total attempts) | Unit-appropriate metric tolerances (`max(2%, 0.05m)` lengths, `max(2%, 1.0°)` angles, `max(5%, 0.05m²)` areas, collision-free path $\le 0.6\text{m}$ Fréchet). | 100% post-cutoff procedural polygons and non-overlapping architectural fixtures rendered on clean answer-free `1024×1024` metric grids. |

To prevent mid-thought truncation from silently zeroing out capable reasoners while maintaining fair evaluation bounds, every thinking-enabled profile received `max_tokens=12288` on single-turn benchmarks (`6144` per turn on `Nomic AEC-Bench`) and non-thinking profiles received `4096`. All 95% confidence intervals use 10,000 paired stratified item/document-cluster bootstrap resamples over the frozen item manifests.

---

## 3. Overall AEC Open Intelligence Leaderboard and Pillar Breakdown

### 3.1 Complete 21-Profile Single-A100 Leaderboard

The table below reports all 18 qualified models ranked by the headline macro-balanced **AEC Open Intelligence Index**, followed by the 3 profiles that failed vLLM qualification on `SM 8.0`. Self-hosted costs reflect Azure `centralus` on-demand PAYG pricing (`$4.15/hr` for `Standard_NC24ads_A100_v4`) at 50% steady-state GPU utilization (`u=0.50`).

| Rank | Model Profile | Lab | Arch & Params (Total / Active) | Quant | Mode | Loaded VRAM | AEC Index (Macro ± 95% CI) | AEC Index (Pop-Wtd) | ArchSIBench (Core 1) | AECV-Bench UC1 (Core 2) | Nomic AEC (Core 3) | FloorplanQA-Fresh (Img / JSON) | PAYG $/100 Tasks (`u=50%`) | Peak Batch TPS |
|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **Gemma-4-31B-IT** | Google | Dense `31.3B / 31.3B` | BF16 | Think | `58.25 GiB` | **40.4 ± 3.2** | 39.1 | 70.3% | 48.3% | 2.5% | 75.0% / 85.0% | $9.33 | 76.5 |
| **2** | **Muse-Glimmer-30B**† | Meta | Dense `29.8B / 29.8B` | BF16 | Think | `55.46 GiB` | **40.0 ± 2.5** | **40.1** | **71.6%** | **48.4%**† | 0.0% | 61.7% / 75.0% | $8.40 | 255.4 |
| **3** | **Step3-VL-10B** | StepFun | Dense `10.2B / 10.2B` | BF16 | Think | `18.95 GiB` | **35.3 ± 3.1** | 35.1 | 63.1% | 37.8% | 4.9% | 23.3% / 56.2% | $4.38 | 589.6 |
| **4** | **Gemma-4-26B-A4B-IT** | Google | MoE `25.8B / 4.0B` | BF16 | Think | `48.07 GiB` | **34.9 ± 3.2** | 34.2 | 64.7% | 36.3% | 3.7% | 56.2% / 72.1% | $9.07 | 590.8 |
| **5** | **Qwen3.6-35B-A3B-FP8 (Fast)** | Alibaba Qwen | MoE `35.9B / 3.0B` | FP8 | Fast | `34.89 GiB` | **34.5 ± 2.8** | 35.0 | 58.8% | 41.1% | 3.7% | 41.7% / 67.9% | **$2.21** | 878.7 |
| **6** | **Qwen3.8-27B (Fast)** | Alibaba Qwen | Dense `27.8B / 27.8B` | BF16 | Fast | `51.75 GiB` | **34.0 ± 2.9** | 33.9 | 56.9% | 42.6% | 2.5% | 48.3% / 71.2% | $7.92 | 237.1 |
| **7** | **GLM-4.6V-AWQ-4bit** (`32K`) | Z.ai GLM | MoE `107.7B / 12.0B` | W4A16 | Think | `60.65 GiB` | **32.1 ± 3.0** | 32.1 | 59.5% | 36.8% | 0.0% | 37.5% / 74.6% | $7.09 | 214.1 |
| **8** | **Llama-4-Scout-W4A16** (`32K`) | Meta | MoE `109.4B / 17.0B` | W4A16 | Fast | `60.42 GiB` | **31.9 ± 3.1** | 33.0 | 55.2% | 40.4% | 0.0%* | 15.8% / 50.0% | $2.39 | 160.8 |
| **9** | **GLM-4.6V-Flash** | Z.ai GLM | Dense `10.3B / 10.3B` | BF16 | Think | `19.17 GiB` | **31.4 ± 2.9** | 31.6 | 54.2% | 37.3% | 2.5% | 27.9% / 63.7% | $5.08 | 698.6 |
| **10** | **Qwen3.8-27B (Thinking)** | Alibaba Qwen | Dense `27.8B / 27.8B` | BF16 | Think | `51.75 GiB` | **30.6 ± 3.5** | 30.1 | 59.8% | 27.1% | 4.9% | 72.9% / 68.8% | $7.14 | 209.2 |
| **11** | **Ministral-3-14B-Reasoning** | Mistral | Dense `14.0B / 14.0B` | BF16 | Think | `25.97 GiB` | **30.3 ± 3.1** | 29.7 | 50.3% | 32.2% | **8.4%** | 22.9% / 59.2% | $4.91 | 324.7 |
| **12** | **Qwen3.8-27B-FP8** | Alibaba Qwen | Dense `27.8B / 27.8B` | FP8 | Think | `28.75 GiB` | **29.8 ± 3.1** | 30.1 | 59.8% | 27.0% | 2.5% | **77.1%** / 66.2% | $10.16 | 193.8 |
| **13** | **MiMo-V2.6-Distill-Qwen-9B** | Xiaomi MiMo | Dense `9.4B / 9.4B` | BF16 | Think | `17.53 GiB` | **27.3 ± 2.6** | 26.5 | 45.4% | 32.3% | 4.0% | 19.6% / 50.4% | $3.53 | 766.0 |
| **14** | **Qwen3.6-35B-A3B-FP8 (Thk)** | Alibaba Qwen | MoE `35.9B / 3.0B` | FP8 | Think | `34.89 GiB` | **26.9 ± 3.5** | 26.6 | 58.2% | 15.1% | 7.4% | 54.6% / 56.7% | $3.33 | 874.5 |
| **15** | **Inkling-2-Mini** | Thinking Machines | Looped MoE `26.4B / 5.4B` | BF16 | Think | `18.78 GiB` | **26.0 ± 3.0** | 26.0 | 63.7% | 13.2% | 1.1% | 58.8% / 71.2% | $4.35 | 574.4 |
| **16** | **Qwen3.5-9B** | Alibaba Qwen | Dense `9.65B / 9.65B` | BF16 | Think | `17.98 GiB` | **25.7 ± 2.9** | 26.3 | 59.5% | 12.7% | 4.9% | 38.7% / 38.3% | $3.36 | 765.7 |
| **17** | **InternVL3.5-30B-A3B-HF** (`40K`) | Shanghai AI Lab | MoE `30.8B / 3.6B` | BF16 | Fast | `57.46 GiB` | **25.1 ± 2.3** | 24.5 | 46.4% | 29.0% | 0.0%* | 19.6% / 50.8% | $1.59 | 483.8 |
| **18** | **Kimi-VL-A3B-Thinking-2506** | Moonshot Kimi | MoE `16.4B / 2.8B` | BF16 | Think | `30.56 GiB` | **18.8 ± 2.2** | 18.3 | 47.4% | 8.9% | 0.0%* | 29.6% / 62.5% | **$1.06** | **978.7** |
| N/A | `MiniCPM-V-4.7-35B-A3B-FP8` | OpenBMB | MoE `35.2B / 3.0B` | FP8 | Think | `35.40 GiB` | `infeasible` | N/A | N/A | N/A | N/A | N/A | N/A | Failed `startup` (`resampler` `cuda:0`/`cpu` mismatch) |
| N/A | `ERNIE-4.5-VL-28B-A3B-Thinking` | Baidu | MoE `29.7B / 3.0B` | BF16 | Think | `55.27 GiB` | `infeasible` | N/A | N/A | N/A | N/A | N/A | N/A | Failed `startup` (`No module named 'decord'`) |
| N/A | `DeepSeek-VL2` | DeepSeek | MoE `27.5B / 4.5B` | BF16 | Fast | `51.19 GiB` | `infeasible` | N/A | N/A | N/A | N/A | N/A | N/A | Failed `startup` (`max_position_embeddings=4096`) |

*\*Note: `Llama-4-Scout-W4A16`, `InternVL3.5-30B-A3B-HF`, and `Kimi-VL-A3B-Thinking-2506` failed the `Q5a` native structured tool-calling gate on vLLM, recorded `0.0%` (`tool_calling_unsupported`) on agentic `Nomic AEC-Bench`, and used synthetic 6-turn AEC trajectories for Layer C replay cost estimates. †`Muse-Glimmer-30B` ran `AECV-Bench UC1` with `--no-structured-output` (explicit `PlanElements` JSON schema in the prompt text, strict singular-key scoring) because `vLLM 0.34.1rc1`'s `muse_glimmer` reasoning parser omits `reasoning_end_str` and silently disables xgrammar `response_format` enforcement (see Section 8.2).*

![AEC Open Intelligence Leaderboard and Pillar Breakdown](charts/03_leaderboard_pillars.png)

### 3.2 Analysis of the Frontier Tiers

#### The Dense 30B Co-Leaders: `Gemma-4-31B-IT` vs. `Muse-Glimmer-30B`
At the top of the uncapped leaderboard, Google's `Gemma-4-31B-IT` (`40.4 ± 3.2` macro, `39.1` pop-weighted) and Meta's `Muse-Glimmer-30B` (`40.0 ± 2.5` macro, `40.1` pop-weighted) are statistically tied. Both models pair high-capacity vision encoders with disciplined chain-of-thought reasoning that never hits the 12,288-token ceiling (`0.0%` truncation rate on both `ArchSIBench` and `AECV-Bench UC1`).
- **`Muse-Glimmer-30B` takes #1 on both single-turn visual pillars:** It leads `ArchSIBench` at `71.6%` macro (`71.8%` pop-weighted) and leads `AECV-Bench UC1` at `48.4%` element exact-match accuracy (`2.2%` full 5-of-5 plan exact match, `1.48` MAE). However, on multi-turn `Nomic AEC-Bench`, `Muse-Glimmer-30B` scored `0.0%`: across 81 trials, it timed out at the 240-second wall-clock limit on 72 trials and only executed 2 `answer_write` calls total.
- **`Gemma-4-31B-IT` balances all four tracks:** Configured with `--mm-processor-kwargs '{"max_soft_tokens":1120}'`, `Gemma-4-31B-IT` scores `70.3%` on `ArchSIBench`, `48.3%` on `AECV-Bench UC1` (`1.41` MAE), and `2.5%` on `Nomic AEC-Bench` (solving 2/81 trials within 240 seconds). On unseen synthetic rooms (`FloorplanQA-Fresh`), `Gemma-4-31B-IT` outperforms `Muse-Glimmer-30B` by `+13.3` points on `Image-Only` (`75.0%` vs. `61.7%`) and `+10.0` points on `Structured-JSON` (`85.0%`, 1st overall).

#### The Compact 10B Surprise (and Caveat): `Step3-VL-10B`
StepFun's `Step3-VL-10B` (`10.2B` dense, `18.95 GiB` VRAM) finishes 3rd overall at `35.3 ± 3.1` (`63.1%` `ArchSIBench`, `37.8%` `AECV-Bench UC1`, `4.9%` `Nomic AEC-Bench`). For a 10B model requiring less than a quarter of an A100's memory, beating 107B to 109B quantized MoEs (`GLM-4.6V-AWQ` at `32.1`, `Llama-4-Scout` at `31.9`) on the core suite is remarkable. Yet the held-out `FloorplanQA-Fresh` audit reveals an important caveat: `Step3-VL-10B` drops to `23.3%` on unseen metric grid floorplan images while scoring `56.2%` when given the exact same rooms as structured JSON. It excels on public architectural multiple-choice patterns and standard door/window symbols, but struggles with zero-shot metric coordinate readout from novel rasterized plans.

#### The Sparse MoE Sweet Spot: `Gemma-4-26B-A4B-IT` and `Qwen3.6-35B-A3B-FP8 (Fast)`
Rank 4 (`Gemma-4-26B-A4B-IT`, `34.9 ± 3.2`, 4.0B active) and Rank 5 (`Qwen3.6-35B-A3B-FP8 Non-Thinking`, `34.5 ± 2.8`, 3.0B active) sit within 0.8 points of 3rd place while activating 7x to 10x fewer parameters per token than the 30B dense leaders. Between the two, `Gemma-4-26B-A4B-IT` is stronger on spatial reasoning (`64.7%` `ArchSIBench`, `56.2%` `FloorplanQA-Fresh Image`, `0.0%` zero-target false-positive rate on `AECV-Bench`), whereas `Qwen3.6-35B-A3B-FP8 (Fast)` is dramatically more token-efficient (`850` vs. `6,801` mean output tokens per task), cutting per-task GPU time from `39.32` GPU-seconds to `9.61` GPU-seconds.

#### Lab and Regional Landscape on a Single A100
Western labs (`Google`, `Meta`, `Mistral`, `Thinking Machines`) and Chinese labs (`Alibaba Qwen`, `StepFun`, `Z.ai GLM`, `Xiaomi MiMo`, `Shanghai AI Lab`, `Moonshot Kimi`) show distinct architectural strengths under an 80 GiB ceiling. Google (`Gemma 4 31B`, `Gemma 4 26B-A4B`) and Meta (`Muse-Glimmer-30B`) lead raw single-turn spatial perception (`70.3%` to `71.6%` on `ArchSIBench`) with zero reasoning-budget overruns, while Mistral's `Ministral-3-14B` leads multi-turn agentic discipline (`8.4%` on `Nomic`). Meanwhile, Alibaba's `Qwen3.6-35B-A3B-FP8` and `Qwen3.8-27B` families define the high-efficiency production frontier: `Qwen3.6-35B (Fast)` leads the cost/latency Pareto frontier, and `Qwen3.8-27B-FP8` achieves the highest zero-contamination spatial generalization score in the entire study (`77.1%` on `FloorplanQA-Fresh Image-Only`).

---

## 4. Controlled Ablations: The "Overthinking Trap" and SM 8.0 Quantization Parity

### 4.1 Thinking vs. Non-Thinking (Identical Weights and Commits)

Two model families in this study support toggling chain-of-thought reasoning via `chat_template_kwargs.enable_thinking` on the exact same model weights, container digest, and Hugging Face commit SHA: **`Qwen3.6-35B-A3B-FP8`** (commit `c653bba4`) and **`Qwen3.8-27B`** (commit `37561816`).

| Metric | `Qwen3.6-35B` (Fast) | `Qwen3.6-35B` (Thinking) | Thinking $\Delta$ (`Qwen3.6`) | `Qwen3.8-27B` (Fast) | `Qwen3.8-27B` (Thinking) | Thinking $\Delta$ (`Qwen3.8`) |
|---|---:|---:|---:|---:|---:|---:|
| **AEC Open Intelligence Index (Macro)** | **34.5** | 26.9 | **-7.6** | **34.0** | 30.6 | **-3.4** |
| **Core 1: `ArchSIBench` (Macro %)** | 58.8% | 58.2% | -0.6% | 56.9% | **59.8%** | **+2.9%** |
| **Core 2: `AECV-Bench UC1` (Element Exact %)** | **41.1%** | 15.1% | **-26.0%** | **42.6%** | 27.1% | **-15.5%** |
| **Core 3: `Nomic AEC-Bench` (Macro %)** | 3.7% | **7.4%** | **+3.7%** | 2.5% | **4.9%** | **+2.4%** |
| **Held-Out 4: `FloorplanQA-Fresh` (Image %)** | 41.7% | **54.6%** | **+12.9%** | 48.3% | **72.9%** | **+24.6%** |
| **Held-Out 4: `FloorplanQA-Fresh` (JSON %)** | **67.9%** | 56.7% | -11.2% | **71.2%** | 68.8% | -2.4% |
| **`ArchSIBench` Truncation Rate (`12,288` cap)** | **0.0%** | 17.3% | +17.3% | **0.0%** | 14.7% | +14.7% |
| **`AECV-Bench UC1` Truncation Rate (`12,288` cap)** | **0.0%** | 70.6% | +70.6% | **0.0%** | 47.8% | +47.8% |
| **Mean Output Tokens per Task** | **850.2** | 7,716.2 | **9.1x more** | **562.8** | 6,107.0 | **10.8x more** |
| **Studio 60s Budget Score** | **34.5** | 23.6 | **-10.9** | **33.0** | 8.4 | **-24.6** |
| **PAYG $/100 Tasks (`u=50%`)** | **$2.21** | $3.33 | +$1.12 (+51%) | $7.92 | **$7.14** | -$0.78 (-10%) |

The paired ablation exposes a sharp task-dependent split that I call the **Overthinking Trap**:
1. **Why Thinking collapses on `AECV-Bench UC1` element counting (`-26.0%` and `-15.5%`):** When asked to count five element classes (`Door`, `Window`, `Space`, `Bedroom`, `Toilet`) across a complex residential or commercial floorplan, non-thinking models scan the image and emit the 5-key JSON object in 150 to 400 tokens (`0.0%` truncation). Thinking models, by contrast, enumerate every room boundary in `<think>`, second-guess whether a sliding patio partition is a door or a window, restart their tally three or four times, and hit the `12,288`-token limit mid-thought on **`70.6%`** (`Qwen3.6-35B Thinking`) and **`47.8%`** (`Qwen3.8-27B Thinking`) of plans. This same runaway counting pathology afflicts `Inkling-2-Mini` (`76.7%` `AECV` truncation, `13.2%` accuracy) and `Qwen3.5-9B` (`75.0%` `AECV` truncation, `12.7%` accuracy). Notice, however, on the non-truncated subset of `AECV-Bench`, thinking models achieve lower mean absolute error (`1.24` and `1.25` MAE vs. `2.16` and `1.86` MAE in non-thinking mode) and `0.0%` zero-target false-positive rate on `Qwen3.8-27B (Thinking)`.
2. **Where Thinking genuinely shines (`+24.6%` on unseen metric geometry and `2x` on agentic PDFs):** On `FloorplanQA-Fresh (Image-Only)`, computing exact Euclidean clearances, polygon areas, and collision-free shortest paths around furniture requires multi-step arithmetic over pixel-read coordinates. There, `Qwen3.8-27B (Thinking)` leaps from `48.3%` to `72.9%` (`+24.6` points) and `Qwen3.6-35B (Thinking)` leaps from `41.7%` to `54.6%` (`+12.9` points), with `0.0%` truncation on both models. Similarly, on multi-turn `Nomic AEC-Bench`, thinking doubles macro reward (`3.7%` to `7.4%` on `Qwen3.6-35B`; `2.5%` to `4.9%` on `Qwen3.8-27B`).
3. **Disciplined vs. runaway chain-of-thought:** Runaway truncation is not an inevitable property of thinking models. `Gemma-4-31B-IT` (`2,364` mean output tokens), `Muse-Glimmer-30B` (`3,229` tokens), `GLM-4.6V-AWQ` (`2,890` tokens), `GLM-4.6V-Flash` (`3,006` tokens), and `Ministral-3-14B` (`569` tokens) all run in native thinking mode yet record **`0.0%` truncation** across every benchmark.

### 4.2 BF16 vs. FP8 Marlin W8A16 Quantization on A100 `SM 8.0` (`Qwen3.8-27B`)

Because NVIDIA A100 (`SM 8.0`) lacks native hardware FP8 Tensor Cores (introduced in Hopper `SM 9.0`), vLLM serves FP8 checkpoints on A100 using **Marlin W8A16 kernels** that store weights in 8-bit floating point and dequantize on the fly into 16-bit Tensor Core instructions. Comparing `Qwen3.8-27B (Thinking)` in native BF16 against `Qwen3.8-27B-FP8 (Thinking)` isolates the exact accuracy and systems trade-off on `SM 8.0`:

| Metric | `Qwen3.8-27B (Thinking)` BF16 | `Qwen3.8-27B-FP8 (Thinking)` | FP8 vs. BF16 Difference |
|---|---:|---:|---:|
| **Loaded GPU Memory (`VRAM`)** | `51.75 GiB` | **`28.75 GiB`** | **`-23.00 GiB` (-44.4%)** |
| **AEC Open Intelligence Index (Macro)** | `30.6 ± 3.5` | `29.8 ± 3.1` | `-0.8` (within noise) |
| **AEC Open Intelligence Index (Pop-Weighted)** | `30.1` | `30.1` | **`0.0` (exact tie)** |
| **Core 1: `ArchSIBench` (Macro / Pop-Wtd)** | `59.8% / 60.3%` | `59.8% / 61.8%` | **`0.0%` / `+1.5%`** |
| **Core 2: `AECV-Bench UC1` (Element Exact)** | `27.1%` | `27.0%` | **`-0.1%` (exact parity)** |
| **Core 3: `Nomic AEC-Bench` (Macro)** | `4.9%` (`4/81` wins) | `2.5%` (`2/81` wins) | `-2.4%` (`-2` trials at 240s cliff) |
| **Held-Out 4: `FloorplanQA-Fresh (Image-Only)`** | `72.9 ± 7.3%` | **`77.1 ± 7.3%` (#1 overall)** | **`+4.2%`** |
| **Layer A Single-Stream `c=1` Decode TPS (`1-sheet`)** | `27.4 tok/s` | **`46.3 tok/s`** | **`+69.0%` faster** |
| **Layer B Peak Concurrency Aggregate TPS** | **`209.2 tok/s`** (`c=16`) | `193.8 tok/s` (`c=16` clean; `197.0` raw `c=32`) | `-7.3%` clean peak |

Single-turn visual and geometric accuracy is completely preserved under FP8 quantization (`59.8%` vs. `59.8%` on `ArchSIBench`, `27.1%` vs. `27.0%` on `AECV-Bench`, and `77.1%` vs. `72.9%` on `FloorplanQA-Fresh Image-Only`). On the systems side, halving weight memory bandwidth accelerates `c=1` single-stream decoding by **69% (`27.4` to `46.3 tok/s`)** and frees `23.0 GiB` of HBM2e for KV cache. At high batch concurrency (`c=16` to `c=32`), where A100 execution shifts from memory-bandwidth-bound to compute-bound, the W8A16 Marlin dequantization overhead causes FP8's clean peak throughput (`193.8 tok/s` at `c=16`, `-7.3%`) to plateau slightly below native BF16 (`209.2 tok/s` at `c=16`).

---

## 5. Anti-Benchmaxing, Overfitting, and Generalization Audit

Public VLM benchmarks risk rewarding models that memorize multiple-choice templates, option-letter priors, or canonical north-up floorplan orientations. I audited every model across four empirical robustness axes (`Check A` through `Check D` in [`METHODOLOGY.md`](../METHODOLOGY.md)).

![Anti-Benchmaxing and Generalization Audit](charts/04_anti_benchmaxing_audit.png)

![Diagnostic Panels: ArchSIBench Dimensions, Stirrup Tools, and Modality Gap](charts/11_diagnostic_panels.png)

### 5.1 Check A: Item-Validated Invariance Probes ($\Delta_{\text{inv}}$)

On `ArchSIBench`, I ran `51` option-order permutation probes (`3` per subtask across all `17` subtasks, including shuffling the 2x2 image quadrant layout on the 4 image-option subtasks) and `27` 90-degree geometric rotation probes (strictly filtered per-item to exclude any stem or option containing directional words such as `left`, `right`, `north`, `south`, `top`, `bottom`, `clockwise`, or `vertical`). On `AECV-Bench UC1`, I ran `60` orientation and contrast probes (`20` `rot90`, `20` `flip180`, `20` high-contrast `style_inv`).

| Model Profile | Public Probe Score | Perturbed Probe Score | Invariance Drop ($\Delta_{\text{inv}}$) | `ArchSIBench` Option-Perm Flip Rate | `ArchSIBench` Direction-Free Rot90 Flip Rate | `AECV-Bench` Count Flip Rate | `FloorplanQA-Fresh` Image-Only | `FloorplanQA-Fresh` JSON-Only | Modality Gap (JSON − Image) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Gemma-4-31B-IT** | 54.3% | 54.8% | **-0.5%** | **17.6%** | 33.3% | 47.3% | 75.0% | **85.0%** | +10.0% |
| **Muse-Glimmer-30B** | 60.2% | 54.4% | +5.8% | 33.3% | **18.5%** | 41.7% | 61.7% | 75.0% | +13.3% |
| **Step3-VL-10B** | 49.4% | 48.9% | +0.5% | 35.3% | 33.3% | 60.3% | 23.3% | 56.2% | +32.9% |
| **Gemma-4-26B-A4B-IT** | 50.0% | 45.3% | +4.7% | 31.4% | 44.4% | 45.0% | 56.2% | 72.1% | +15.8% |
| **Qwen3.6-35B (Fast)** | 45.2% | 47.7% | **-2.6%** | 39.2% | 44.4% | 30.3% | 41.7% | 67.9% | +26.3% |
| **Qwen3.8-27B (Fast)** | 47.5% | 46.0% | +1.5% | 35.3% | 55.6% | 35.3% | 48.3% | 71.2% | +22.9% |
| **GLM-4.6V-AWQ-4bit** | 45.8% | 42.9% | +2.9% | 37.3% | 29.6% | 44.0% | 37.5% | 74.6% | **+37.1%** |
| **Llama-4-Scout-W4A16** | 48.3% | 38.7% | **+9.6%** | 29.4% | 40.7% | 36.7% | 15.8% | 50.0% | +34.2% |
| **GLM-4.6V-Flash** | 41.0% | 40.7% | +0.3% | 39.2% | 51.9% | 43.3% | 27.9% | 63.7% | +35.8% |
| **Qwen3.8-27B (Thinking)** | 39.0% | 34.2% | +4.9% | 31.4% | 40.7% | 49.7% | 72.9% | 68.8% | **-4.2%** |
| **Ministral-3-14B** | 39.9% | 29.8% | **+10.1%** | **51.0%** | 51.9% | 40.0% | 22.9% | 59.2% | +36.2% |
| **Qwen3.8-27B-FP8** | 38.0% | 35.5% | +2.4% | 33.3% | 44.4% | 52.3% | **77.1%** | 66.2% | **-10.8%** |
| **MiMo-V2.6-Distill-Qwen-9B** | 36.5% | 32.5% | +4.0% | 47.1% | 66.7% | 68.3% | 19.6% | 50.4% | +30.8% |
| **Qwen3.6-35B (Thinking)** | 33.6% | 32.3% | +1.4% | 39.2% | 37.0% | 44.0% | 54.6% | 56.7% | +2.1% |
| **Inkling-2-Mini** | 35.4% | 31.6% | +3.8% | 37.3% | 25.9% | 27.0% | 58.8% | 71.2% | +12.5% |
| **Qwen3.5-9B** | 34.8% | 31.6% | +3.2% | 31.4% | 51.9% | 28.0% | 38.7% | 38.3% | -0.4% |
| **InternVL3.5-30B-A3B-HF** | 35.3% | 32.0% | +3.3% | 47.1% | 37.0% | 51.7% | 19.6% | 50.8% | +31.2% |
| **Kimi-VL-A3B-Thinking** | 29.6% | 27.3% | +2.3% | **58.8%** | 40.7% | **16.0%** | 29.6% | 62.5% | +32.9% |

Key invariance findings:
- **`Gemma-4-31B-IT` and `Muse-Glimmer-30B` anchor opposite invariance strengths.** `Gemma-4-31B-IT` records the lowest option-permutation flip rate in the study (`17.6%`) and zero net invariance drop ($\Delta_{\text{inv}} = -0.5\%$), whereas `Muse-Glimmer-30B` records the lowest direction-free 90-degree rotation flip rate (`18.5%`).
- **`Ministral-3-14B` (`+10.1%` $\Delta_{\text{inv}}$) and `Llama-4-Scout-W4A16` (`+9.6%` $\Delta_{\text{inv}}$) suffer the steepest invariance drops.** Simply permuting A/B/C/D option order causes `Ministral-3-14B` to flip its selected answer on `51.0%` of probes (`58.8%` on `Kimi-VL-A3B`).

### 5.2 Check B: Public `ArchSIBench` vs. Zero-Contamination `FloorplanQA-Fresh`

Across all 18 models, public `ArchSIBench` macro accuracy correlates strongly with zero-contamination `FloorplanQA-Fresh (Image-Only)` at **Spearman $\rho = 0.764$ ($p = 0.00022$)** and with `FloorplanQA-Fresh (Structured-JSON)` at **Spearman $\rho = 0.651$ ($p = 0.0034$)**. However, pairing `Image-Only` against `Structured-JSON` on the exact same 80 procedural rooms (Chart 11, Panel C) separates **true visual spatial generalizers** from models with severe **vision-encoder coordinate bottlenecks**:
- **True Visual Spatial Generalizers:** `Qwen3.8-27B-FP8` (`77.1%` Image vs. `66.2%` JSON, `-10.8%` modality gap), `Gemma-4-31B-IT` (`75.0%` Image vs. `85.0%` JSON, `+10.0%` gap), `Qwen3.8-27B (Thinking)` (`72.9%` Image vs. `68.8%` JSON, `-4.2%` gap), `Muse-Glimmer-30B` (`61.7%` Image vs. `75.0%` JSON, `+13.3%` gap), and `Inkling-2-Mini` (`58.8%` Image vs. `71.2%` JSON, `+12.5%` gap). Notice that on `Qwen3.8-27B (Thinking)` and `FP8`, visual readout from the `1024×1024` metric grid actually *beats* raw JSON polygon vertices, because tracing free-space corridors visually avoids multi-polygon algebraic sign errors.
- **Vision-Bottlenecked Models (+30 to +37 point Modality Gaps):** `GLM-4.6V-AWQ` (`37.5%` Image vs. `74.6%` JSON, `+37.1%` gap), `Ministral-3-14B` (`22.9%` vs. `59.2%`, `+36.2%` gap), `GLM-4.6V-Flash` (`27.9%` vs. `63.7%`, `+35.8%` gap), `Llama-4-Scout-W4A16` (`15.8%` vs. `50.0%`, `+34.2%` gap), and `Step3-VL-10B` (`23.3%` vs. `56.2%`, `+32.9%` gap). These models possess capable text-side geometric reasoning (scoring 50% to 75% on JSON coordinates) but lose metric precision through their vision tokenization pipelines.

### 5.3 Check C: Clean-Sheet Counterfactual Trap and Fresh Blueprint Defects

In real AEC review workflows, most drawing sheets do *not* contain a fatal code or cross-reference error. A review agent that hallucinates defects on clean sheets destroys engineer trust. Alongside the 81 core `Nomic AEC-Bench` trials, I evaluated every tool-capable model on **12 verified clean-sheet twins** (measuring the Clean-Sheet False-Positive Rate `FPR_clean` over `valid_clean_trials` where the agent produced an output file) and **9 newly injected held-out defects** (programmatically edited callouts and notes rendered via PyMuPDF onto both the PDF text layer and rasterized sheet):
- **The Clean-Sheet Hallucination Trap:** Nine of the 15 tool-capable models timed out or exited without writing `/workspace/output.jsonl` on all 12 clean twins (`0/12` valid clean trials, so `FPR_clean` is undefined). Among the six models that completed clean-sheet trials and wrote output files, **five hallucinated false-positive defects at an 80% to 100% rate**: `Step3-VL-10B` (`4/5` false positives, `80.0%` FPR), `Ministral-3-14B` (`4/5`, `80.0%` FPR), `MiMo-V2.6-9B` (`4/4`, `100.0%` FPR), `Qwen3.5-9B` (`3/3`, `100.0%` FPR), and `Qwen3.6-35B (Thinking)` (`1/1`, `100.0%` FPR). Only `GLM-4.6V-Flash` recorded `0/2` false positives (`0.0%` FPR) on its completed clean trials. When prompted to audit a sheet for discrepancies, current open-weight agents exhibit strong sycophantic confirmation bias toward reporting a defect.
- **Held-Out Fresh Defect Recall:** On the 9 newly injected PyMuPDF defects, six models successfully located and reported at least one synthetic discrepancy from scratch: **`Qwen3.6-35B-A3B-FP8 (Fast)` led all models at `44.4%` (`4/9` fresh defects found, `+40.7%` above its core Nomic score)**, followed by `Qwen3.6-35B-A3B-FP8 (Thinking)` at `33.3%` (`3/9`), `Step3-VL-10B` at `22.2%` (`2/9`), `Qwen3.5-9B` at `22.2%` (`2/9`), `Gemma-4-26B-A4B-IT` at `11.1%` (`1/9`), and `Qwen3.8-27B (Fast)` at `11.1%` (`1/9`).

---

## 6. Multi-Run Consistency (`pass^3`) and Interactive Studio Budget Inversion

### 6.1 Multi-Run Repeatability (`pass@1` vs. `pass^3` vs. `pass@3`)

Every core benchmark item was evaluated across **`k=3` independent seeds (`{101, 202, 303}`)** at each model creator's recommended sampling temperature. While `pass@1` measures average single-trial expectation and `pass@3` measures whether a model solves an item at least once in three tries, production engineering workflows require **`pass^3`** (solving the item identically across all 3 repeats).

![Multi-Run Repeatability: pass^3 vs. pass@1 vs. pass@3](charts/05_consistency_pass_pow3.png)

| Model Profile | `pass@1` (Mean) | `pass@3` (Any of 3) | `pass^3` (All 3 Repeats) | Consistency Gap (`pass@3 − pass^3`) | `ArchSIBench` `pass^3` | `AECV-Bench` `pass^3` | `Nomic AEC` `pass^3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gemma-4-31B-IT** | **40.4%** | 48.0% | **34.7%** | 13.3% | **64.7%** | **39.3%** | 0.0% |
| **Muse-Glimmer-30B** | 40.0% | 47.8% | 31.6% | 16.2% | 56.9% | 38.0% | 0.0% |
| **Llama-4-Scout-W4A16** | 31.9% | 36.5% | 27.9% | **8.5%** | 46.1% | 37.7% | 0.0% |
| **GLM-4.6V-AWQ-4bit** | 32.1% | 37.1% | 26.6% | 10.5% | 50.0% | 29.7% | 0.0% |
| **Gemma-4-26B-A4B-IT** | 34.9% | 45.9% | 25.5% | 20.3% | 52.9% | 23.7% | 0.0% |
| **Step3-VL-10B** | 35.3% | **48.6%** | 25.2% | 23.4% | 53.9% | 21.7% | 0.0% |
| **Qwen3.8-27B (Fast)** | 34.0% | 45.2% | 24.3% | 20.9% | 42.2% | 30.7% | 0.0% |
| **GLM-4.6V-Flash** | 31.4% | 39.9% | 23.9% | 16.0% | 43.1% | 28.7% | 0.0% |
| **Qwen3.6-35B (Fast)** | 34.5% | 47.0% | 23.0% | 24.0% | 40.2% | 28.7% | 0.0% |
| **Qwen3.8-27B (Thinking)** | 30.6% | 40.7% | 20.5% | 20.2% | 48.0% | 9.7% | **3.7%** |
| **Qwen3.8-27B-FP8** | 29.8% | 39.9% | 19.8% | 20.1% | 46.1% | 13.3% | 0.0% |
| **Inkling-2-Mini** | 25.6% | 31.3% | 19.6% | 11.7% | 54.9% | 4.0% | 0.0% |
| **Ministral-3-14B** | 30.0% | 45.2% | 16.8% | **28.4%** | 30.4% | 20.0% | 0.0% |
| **Qwen3.6-35B (Thinking)** | 26.9% | 38.7% | 15.5% | 23.2% | 42.2% | 4.3% | 0.0% |
| **MiMo-V2.6-Distill-Qwen-9B** | 27.2% | 41.8% | 14.7% | 27.1% | 26.5% | 17.7% | 0.0% |
| **Qwen3.5-9B** | 25.7% | 39.3% | 14.6% | 24.7% | 42.2% | 1.7% | 0.0% |
| **InternVL3.5-30B-A3B-HF** | 25.1% | 35.9% | 14.6% | 21.3% | 25.5% | 18.3% | 0.0% |
| **Kimi-VL-A3B-Thinking** | 18.8% | 28.1% | 9.7% | 18.4% | 25.5% | 3.7% | 0.0% |

Ranking by strict `pass^3` widens `Gemma-4-31B-IT`'s lead over `Muse-Glimmer-30B` from `+0.4` points (`40.4%` vs. `40.0%`) to **`+3.1` points (`34.7%` vs. `31.6%`)**, driven by `Gemma-4-31B-IT`'s superior repeatability on `ArchSIBench` (`64.7%` vs. `56.9%` `pass^3`). Meanwhile, `Step3-VL-10B` achieves the highest `pass@3` in the entire study (`48.6%`, beating `Gemma-4-31B-IT`'s `48.0%`), but its `23.4`-point consistency gap drops it to `25.2%` on `pass^3`. `Ministral-3-14B` (`28.4`-point gap) and `MiMo-V2.6-9B` (`27.1`-point gap) exhibit the highest stochastic variance across repeats, whereas `Qwen3.8-27B (Thinking)` is the only model in the study to achieve a non-zero `pass^3` (`3.7%`) on `Nomic AEC-Bench` by solving `easy-holabird-gym-sound` across all three seeds (`101`, `202`, and `303`).

### 6.2 The 60-Second Interactive Studio Latency Budget Inversion

An architect or BIM coordinator using an interactive studio copilot cannot wait three minutes for a single floorplan query. Applying the **Interactive Studio Latency Budget** ($t_{\text{studio}} = \text{TTFT}_{1\text{-sheet}} + \text{completion\_tokens} / \text{decode\_tps}_{c=1} \le 60\text{s}$ on single-turn items; $\le 300\text{s}$ on `Nomic`) produces the single largest rank inversion in the study:

![Context Overruns and 60-Second Studio Budget Inversion](charts/06_budget_overrun_inversion.png)

| Studio Rank | Uncapped Rank | Model Profile | Uncapped Score (`64K`) | **Studio Budget Score (`60s`)** | Budget Inversion Drop | Overall Context Overrun Rate | Pipette `_blanked_truncated` Rate | Studio `ArchSIBench` | Studio `AECV-Bench` |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | 5 | **Qwen3.6-35B-A3B-FP8 (Fast)** | 34.5 | **34.5** | **0.0** | 1.8% | 0.0% | **58.8%** | 41.1% |
| **2** | 6 | **Qwen3.8-27B (Fast)** | 34.0 | **33.0** | -1.0 | 1.0% | 0.0% | 53.9% | **42.6%** |
| **3** | 7 | **GLM-4.6V-AWQ-4bit** | 32.1 | **31.9** | -0.2 | 0.0% | 0.0% | **59.5%** | 36.2% |
| **4** | 8 | **Llama-4-Scout-W4A16** | 31.9 | **31.9** | **0.0** | 0.0% | 0.0% | 55.2% | 40.4% |
| **5** | 9 | **GLM-4.6V-Flash** | 31.4 | **31.3** | -0.1 | 0.0% | 0.0% | 54.2% | 37.2% |
| **6** | 11 | **Ministral-3-14B-Reasoning** | 30.3 | **30.3** | **0.0** | 0.0% | 0.0% | 50.3% | 32.2% |
| **7** | 4 | **Gemma-4-26B-A4B-IT** | 34.9 | **27.1** | -7.8 | 17.1% | 16.4% | **60.8%** | 16.9% |
| **8** | 17 | **InternVL3.5-30B-A3B-HF** | 25.1 | **25.1** | **0.0** | 0.0% | 0.0% | 46.4% | 29.0% |
| **9** | 13 | **MiMo-V2.6-Distill-Qwen-9B** | 27.3 | **25.0** | -2.2 | 14.4% | 14.4% | 42.8% | 28.2% |
| **10** | 14 | **Qwen3.6-35B-A3B-FP8 (Thk)** | 26.9 | **23.6** | -3.3 | 44.9% | 43.9% | 54.2% | 9.1% |
| **11** | 3 | **Step3-VL-10B** | 35.3 | **22.1** | -13.2 | 6.2% | 5.7% | 58.5% | 2.8% |
| **12** | 15 | **Inkling-2-Mini** | 26.0 | **20.1** | -6.0 | 44.2% | 43.9% | 56.5% | 2.6% |
| **13** | 18 | **Kimi-VL-A3B-Thinking** | 18.8 | **18.8** | **0.0** | 0.0% | 0.0% | 47.4% | 8.9% |
| **14** | 1 | **Gemma-4-31B-IT** | **40.4** | **18.6** | **-21.8** | 0.0% | 0.0% | 45.4% | 7.8% |
| **15** | 16 | **Qwen3.5-9B** | 25.7 | **17.6** | -8.1 | 46.9% | 46.5% | 45.8% | 2.2% |
| **16** | 2 | **Muse-Glimmer-30B** | 40.0 | **16.0** | **-24.0** | 0.0% | 0.0% | 47.7% | 0.2% |
| **17** | 12 | **Qwen3.8-27B-FP8** | 29.8 | **11.0** | -18.7 | 29.4% | 29.4% | 28.1% | 2.6% |
| **18** | 10 | **Qwen3.8-27B (Thinking)** | 30.6 | **8.4** | **-22.2** | 32.0% | 31.2% | 19.0% | 1.3% |

Why the inversion happens:
- At `22.8 tok/s` (`Gemma-4-31B-IT`) and `25.8 tok/s` (`Muse-Glimmer-30B`), a 60-second single-stream budget permits at most ~`1,330` to `1,520` completion tokens. On `AECV-Bench UC1`, where both models think through every room before outputting JSON, `Gemma-4-31B-IT` falls from `48.3%` to `7.8%` and `Muse-Glimmer-30B` falls from `48.4%` to `0.2%`.
- Within the Google Gemma 4 family, **`Gemma-4-26B-A4B-IT` (`121.9 tok/s` `c=1` decode) beats `Gemma-4-31B-IT` (`22.8 tok/s`) by `+8.5` points under the 60-second studio budget (`27.1` vs. `18.6`)**, retaining `60.8%` on `ArchSIBench` within 60 seconds.
- **`Qwen3.6-35B-A3B-FP8 (Fast)` (`34.5`) and `Qwen3.8-27B (Fast)` (`33.0`) take #1 and #2** under interactive studio constraints, losing `0.0` and `1.0` points respectively.

---

## 7. Agentic Blueprint Review (`Nomic AEC-Bench`) and Real Trajectory Walkthroughs

`Nomic AEC-Bench` is the hardest pillar in the suite. The agent receives a multi-page construction PDF in `/workspace/` (up to 40+ sheets of architectural, structural, civil, and MEP plans) and must use the 3-tool `Stirrup` environment (`code_exec`, `view_image`, `finish`) to locate sheets, extract text or crop high-DPI detail regions, cross-check schedules or building code tables, write a strictly formatted JSONL file to `/workspace/output.jsonl`, and call `finish` within `15` turns and `240` wall-clock seconds.

### 7.1 Stirrup Tool-Call Anatomy and the Four Agentic Failure Modes

| Model Profile | `Nomic` Macro Reward | Winning Trials (`>0` / 81) | Mean Tool Calls / Trial | `view_image` Share | `crop_zoom` Share | `ocr` Share | `inspect` Share | **`answer_write` Calls (Total / Share)** | Clean `finish_tool` Exits (/ 81) | `wall_clock_timeout` (/ 81) | `max_turns` Exhausted (/ 81) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ministral-3-14B** | **8.4%** | **8 / 81** | 12.0 | 17.6% | 15.2% | 18.3% | 35.9% | **108 (11.1%)** | **40** | 7 | 31 |
| **Qwen3.6-35B (Thinking)** | **7.4%** | **6 / 81** | 14.7 | 14.6% | 9.9% | 21.5% | 39.6% | **47 (4.0%)** | 17 | 1 | 50 |
| **Step3-VL-10B** | 4.9% | 4 / 81 | 13.2 | 14.4% | 10.9% | 21.8% | 46.3% | **55 (5.1%)** | 29 | 8 | 43 |
| **Qwen3.8-27B (Thinking)** | 4.9% | 4 / 81 | 10.8 | 17.5% | 20.8% | 20.1% | 38.7% | 6 (0.7%) | 2 | **78** | 0 |
| **Qwen3.5-9B** | 4.9% | 4 / 81 | 13.8 | 9.6% | 7.6% | 33.3% | 43.7% | 35 (3.1%) | 18 | 11 | 51 |
| **MiMo-V2.6-Distill-Qwen-9B** | 4.0% | 4 / 81 | 16.1 | 18.7% | 23.5% | 22.1% | 32.3% | 10 (0.8%) | 1 | 7 | **71** |
| **Gemma-4-26B-A4B-IT** | 3.7% | 3 / 81 | 11.3 | 12.8% | 16.4% | 29.7% | 30.1% | 28 (3.0%) | 9 | 43 | 29 |
| **Qwen3.6-35B (Fast)** | 3.7% | 3 / 81 | 14.4 | 14.2% | 13.0% | 23.1% | 38.4% | 37 (3.2%) | 14 | 1 | 66 |
| **Gemma-4-31B-IT** | 2.5% | 2 / 81 | 7.1 | 17.0% | 12.8% | 26.9% | 37.4% | 19 (3.3%) | 5 | **63** | 0 |
| **Qwen3.8-27B (Fast)** | 2.5% | 2 / 81 | 13.2 | 25.5% | 20.5% | 20.0% | 29.9% | 5 (0.5%) | 0 | **64** | 17 |
| **Qwen3.8-27B-FP8** | 2.5% | 2 / 81 | 10.4 | 15.9% | 22.2% | 23.2% | 35.4% | 2 (0.2%) | 0 | **79** | 1 |
| **GLM-4.6V-Flash** | 2.5% | 2 / 81 | **775.7** | 63.9% | 0.0% | 0.2% | 0.1% | 59 (0.1%) | 26 | 55 | 0 |
| **Inkling-2-Mini** | 1.1% | 1 / 81 | 15.2 | 25.9% | 27.5% | 20.4% | 24.7% | **1 (0.1%)** | 0 | 2 | **76** |
| **Muse-Glimmer-30B** | 0.0% | 0 / 81 | 9.7 | 10.8% | 8.7% | 27.6% | 51.7% | **2 (0.3%)** | 0 | **72** | 6 |
| **GLM-4.6V-AWQ-4bit** | 0.0% | 0 / 81 | **850.1** | 26.5% | 0.0% | 0.0% | 0.5% | 5,597 (8.1%) | 16 | 60 | 0 |

Inspecting the 1,458 recorded agent trajectories (Chart 11, Panel B) explains why `Ministral-3-14B` (`8.4%`) and `Qwen3.6-35B (Thinking)` (`7.4%`) beat much larger models, and reveals **four distinct agentic failure modes**:
1. **Failure Mode 1: The 240-Second Wall-Clock Timeout Cliff (Dense 27B to 31B Models).** `Muse-Glimmer-30B` (`72/81` wall-clock timeouts), `Qwen3.8-27B-FP8` (`79/81`), `Qwen3.8-27B Thinking` (`78/81`), `Qwen3.8-27B Fast` (`64/81`), and `Gemma-4-31B-IT` (`63/81`) spend 25 to 45 seconds per turn prefilling multi-page contexts and decoding long reasoning blocks. They run out of the 240-second trial clock around Turn 6 to Turn 10 while still inspecting sheets, before ever executing `answer_write`.
2. **Failure Mode 2: Perpetual Inspection Loop Without Writing `/workspace/output.jsonl` (`Inkling-2-Mini`, `MiMo-V2.6-9B`).** `Inkling-2-Mini` is fast enough (`111.3 tok/s`) to complete all 15 turns inside 90 to 210 seconds, hitting `max_turns=15` on `76/81` trials. Yet across all 81 trials (`1,231` tool calls), `Inkling-2-Mini` spent `53.4%` of its calls rendering and viewing images (`27.5%` `crop_zoom`, `25.9%` `view_image`) and **only called `answer_write` once (`1/81` trials)**. Remarkably, on that single trial where it wrote `/workspace/output.jsonl` (`wpl-14-a702-medium`, seed `101`), it scored **`0.92`**.
3. **Failure Mode 3: Runaway Parallel Tool-Call Bursting (`GLM-4.6V-AWQ` and `GLM-4.6V-Flash`).** Both GLM-4.6V models exhibit a pathological tool-generation loop inside `NomicStirrupAgent`: in a single assistant turn, they emit hundreds of repetitive parallel tool calls (`850.1` mean tool calls per trial for `GLM-4.6V-AWQ`; `775.7` for `GLM-4.6V-Flash`), such as calling `view_image` `1,223` times on `reidhall-roof-deck-mismatch` or writing `134` redundant output lines on `easy-lcad-saferoom`.
4. **Failure Mode 4: Premature or Unverified Output (`Ministral-3-14B` and `Step3-VL-10B`).** `Ministral-3-14B` wins the pillar (`8.4%`) because it combines brisk `52.3 tok/s` decoding with compact `[THINK]` blocks (`569` mean output tokens) and decisive execution: `11.1%` of all its tool calls write `/workspace/output.jsonl`, and it exits cleanly via `finish_tool` on `40/81` trials. When it fails, it fails by writing an answer too early after inspecting only one detail view rather than cross-checking the full schedule.

### 7.2 Real Side-by-Side Trajectory Walkthroughs

To make these dynamics concrete, here are three real task trajectories from `results/*/nomic_aec/items.jsonl`:

- **Case 1: `reidhall-roof-deck-mismatch` (`intradrawing / cross-reference-resolution`).** The agent must detect a roof deck specification mismatch on the Reid Hall structural drawings.
  - **`Ministral-3-14B` (Seed `101`, `Reward: 1.00`, `7 turns`, `30.1s`, `finish_tool`):** Inspects `/workspace` (`2` calls), extracts PDF text via Python OCR (`1` call), renders and views the target structural detail crop (`1` `crop_zoom` + `1` `view_image`), writes the exact roof-deck discrepancy to `/workspace/output.jsonl` (`2` `answer_write` calls), and calls `finish` in **30.1 seconds** (`32.9s` on Seed `303`, also `1.00`).
  - **`Step3-VL-10B` (Seed `101`, `Reward: 1.00`, `8 turns`, `164.6s`, `finish_tool`):** Follows the same sequence (`2` `inspect`, `1` `ocr`, `1` `crop_zoom`, `2` `view_image`, `2` `answer_write`), solving the task in **164.6 seconds**.
  - **`Muse-Glimmer-30B` (Seed `101`, `Reward: 0.00`, `6 turns`, `240.0s`, `wall_clock_timeout`):** Executes `3` `inspect` calls, `1` `ocr` call, `1` `crop_zoom`, and `1` `view_image`, correctly locating the detail region, but hits the 240.0-second wall-clock deadline during Turn 6 reasoning with `0` `answer_write` calls.
  - **`Gemma-4-31B-IT` (Seed `202`, `Reward: 0.00`, `5 turns`, `152.9s`, `finish_tool`):** Renders 1 crop and writes `/workspace/output.jsonl` in 5 turns, but misidentifies the target detail callout without running text extraction (`0` `ocr` calls).

- **Case 2: `easy-lcad-saferoom` (`code-compliance`).** The agent must audit the storm saferoom design against code requirements across multiple sheets.
  - **`Qwen3.6-35B-A3B-FP8 (Thinking)` (Seed `202`, `Reward: 1.00`, `14 turns`, `130.0s`, `finish_tool`):** Leverages its `167.2 tok/s` MoE decode speed to run `8` targeted `ocr_text_extract` scripts across the PDF pages, renders `2` high-res crops, views `1` image, writes the compliant JSONL payload (`2` `answer_write` calls), and finishes at Turn 14 in **130.0 seconds**. Its `Non-Thinking` sibling (`Qwen3.6-35B Fast`) runs 15 turns in `93.1s` but fails to synthesize the multi-sheet code rule (`0` `answer_write`, `Reward: 0.00`).
  - **`Ministral-3-14B` (Seed `101`, `Reward: 1.00`, `15 turns`, `189.8s`):** Combines `8` file inspections, `3` OCR passes, `1` crop, `2` image views, and `1` `answer_write` call before Turn 15 to score **`1.00`**.
  - **`Gemma-4-31B-IT` & `Muse-Glimmer-30B` (Seeds `101` & `202`, `Reward: 0.00`, `240.0s`, `wall_clock_timeout`):** Both 30B dense models time out at 240.0 seconds between Turn 7 and Turn 11 with `0` `answer_write` calls.

- **Case 3: `wpl-14-a702-medium` (`detail-technical-review`).** A multi-defect technical review on sheet A702 requiring partial-credit matching across several architectural details.
  - **`Inkling-2-Mini` (Seed `101`, `Reward: 0.92`, `15 turns`, `208.4s`):** In its single trial out of 81 where it executed `answer_write`, `Inkling-2-Mini` performed `6` OCR extractions, `3` detail crop renders, `4` image views, and `2` file inspections before writing `/workspace/output.jsonl` on Turn 15, achieving **`0.92` reward** (the highest score on `wpl-14-a702-medium` across all 18 models, ahead of `Ministral-3-14B`'s `0.33` on Seed `303` and `MiMo-V2.6-9B`'s `0.25` on Seed `202`). This confirms that `Inkling-2-Mini`'s core bottleneck on `Nomic` is agentic turn-budget discipline rather than visual comprehension.

---

## 8. vLLM Inference Performance, Concurrency, GPU Power, and SM 8.0 Production Findings

### 8.1 Layer A (Single-Stream Multi-Sheet Latency) and Layer B (Stepped Concurrency & Power)

I benchmarked every qualified model on the exact same A100 GPU across three systems layers: **Layer A** (`c=1` single-stream payloads with 1 sheet / `~2K` text tokens, 5 sheets / `~16K` text tokens, and 15 sheets / `~48K` text tokens generating up to `512` output tokens under natural EOS), **Layer B** (`AA-SLT` stepped concurrency at $c \in \{1, 2, 4, 8, 16, 32\}$ with `4K` multimodal input, `512` forced output tokens via `ignore_eos: true`, and `1 Hz` `nvidia-smi` GPU power sampling), and **Layer C** (`aa-agentperf-local` single-wave replay of recorded `Nomic` trajectories at $c \in \{1, 2, 4\}$, or synthetic 6-turn AEC trajectories for the 3 tool-calling-unsupported models).

![Layer A Single-Stream Decode Speed and Multi-Sheet E2E Latency](charts/07_latency_speed_dashboard.png)

How to read the concurrency and GPU power frontier below: **upper-right is better** (faster per-agent decode speed and higher aggregate throughput per GPU and per kilowatt).

![Layer B Stepped Concurrency Scaling and GPU Power Efficiency](charts/08_concurrency_power_pareto.png)

How to read the compute proxy scatter plot on the left below: **upper-left is better** (higher AEC Open Intelligence Index using fewer active parameter-tokens per task).

![Token Anatomy and Compute Proxy Efficiency](charts/09_compute_proxy_tokens.png)

| Model Profile | Layer A `1-Sheet` TTFT (s) | Layer A `1-Sheet` Decode TPS | Layer A `1-Sheet` E2E (s) | Layer A `5-Sheet` E2E (s) | Layer A `15-Sheet` (`~48K`) E2E | Layer B Peak Batch TPS (`c`) | Mean GPU Power (W) | Peak Energy Efficiency (`TPS/kW`) | Mean Out Tokens / Task | Compute Proxy (`Active B × OutTok`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kimi-VL-A3B-Thinking** | **0.14s** | 147.9 | 3.60s | 5.07s | **11.49s** | **978.7** (`c=32`) | 264.2W | **3,281** | 318.8 | 893 |
| **Qwen3.6-35B (Fast)** | 0.23s | 167.0 | 3.29s | **5.02s** | `>64K` ctx* | 878.7 (`c=32`) | 276.6W | 2,949 | 850.2 | 2,551 |
| **Qwen3.6-35B (Thinking)** | 0.24s | **167.2** | 3.30s | **5.02s** | `>64K` ctx* | 874.5 (`c=32`) | 269.5W | 2,925 | 7,716.2 | 23,149 |
| **MiMo-V2.6-Distill-Qwen-9B** | 0.27s | 82.5 | 6.47s | 8.58s | `>64K` ctx* | 766.0 (`c=32`) | 300.9W | 2,566 | 2,879.8 | 27,071 |
| **Qwen3.5-9B** | 0.26s | 82.4 | 6.47s | 8.58s | `>64K` ctx* | 765.7 (`c=32`) | 296.5W | 2,576 | 6,515.1 | 62,871 |
| **GLM-4.6V-Flash** | 0.26s | 70.2 | 7.53s | 10.06s | **20.36s** | 698.6 (`c=32`) | 300.0W | 2,346 | 3,005.8 | 30,959 |
| **Gemma-4-26B-A4B-IT** | 0.33s | 121.9 | 4.52s | 10.53s | `>64K` ctx* | 590.8 (`c=32`) | **258.7W** | 1,987 | 6,800.9 | 27,204 |
| **Step3-VL-10B** | 0.26s | 83.0 | 6.41s | 9.96s | `>64K` ctx* | 589.6 (`c=32`) | 297.7W | 1,973 | 4,792.1 | 48,879 |
| **Inkling-2-Mini** | 0.33s | 111.3 | 4.92s | 7.26s | **14.21s** | 574.4 (`c=32`) | 276.9W | 1,952 | 6,011.3 | 32,461 |
| **InternVL3.5-30B-A3B-HF** | 0.26s | 124.8 | **2.76s**† | 6.03s† | `<48K` cap | 483.8 (`c=16`) | 290.8W | 1,612 | **150.2** | **541** |
| **Ministral-3-14B** | 0.82s | 52.3 | 10.59s | 15.53s | `>64K` ctx* | 324.7 (`c=32`) | 288.2W | 1,089 | 569.2 | 7,969 |
| **Muse-Glimmer-30B** | 0.81s | 25.8 | 20.61s | 25.25s | **37.41s** | 255.4 (`c=32`) | 298.1W | 852 | 3,228.9 | 96,222 |
| **Qwen3.8-27B (Fast)** | 0.78s | 27.5 | 18.71s | 25.77s | `>64K` ctx* | 237.1 (`c=32`) | 292.8W | 795 | 562.8 | 15,647 |
| **GLM-4.6V-AWQ-4bit** | 0.61s | 94.9 | 6.00s | 13.26s | `<48K` cap | 214.1 (`c=8`) | 298.1W | 721 | 2,889.9 | 34,679 |
| **Qwen3.8-27B (Thinking)** | 0.78s | 27.4 | 19.43s | 25.77s | `>64K` ctx* | 209.2 (`c=16`) | 297.4W | 706 | 6,107.0 | **169,776** |
| **Qwen3.8-27B-FP8** | 1.11s | 46.3 | 12.14s | 20.79s | `>64K` ctx* | 193.8 (`c=16`) | 289.8W | 656 | 5,957.0 | 165,604 |
| **Llama-4-Scout-W4A16** | 0.71s | 56.6 | 7.91s† | 9.93s† | `<48K` cap | 160.8 (`c=4`) | 301.0W | 534 | 183.3 | 3,116 |
| **Gemma-4-31B-IT** | 1.58s | 22.8 | 24.00s | 42.22s | `>64K` ctx* | 76.5 (`c=4`) | 298.5W | 257 | 2,363.6 | 73,980 |

*\*Note: Models marked `<48K cap` have `max_model_len` capped at `32,768` or `40,960`. Models marked `>64K ctx*` run at `65,536` context length, but combining `~48K` text tokens with 15 high-resolution PNG vision encodings exceeded `65,536` total input tokens (`HTTP 400: prompt contains at least 65537 input tokens`). †Layer A uses natural EOS (`max_tokens=512`): `InternVL3.5-30B` stopped naturally at `280–339` tokens on 1-sheet (`242–378` on 5-sheet) and `Llama-4-Scout` at `198–448` tokens on 1-sheet (`261–306` on 5-sheet), lowering their raw Layer A E2E times relative to full 512-token runs (Decode TPS remains directly comparable).*

Four systems takeaways stand out from the A100 telemetry:
1. **3B- to 5.4B-active MoEs deliver a 5x to 7x single-stream speed advantage over dense 30B VLMs.** `Qwen3.6-35B-A3B-FP8` (`167.2 tok/s`), `Kimi-VL-A3B` (`147.9 tok/s`), `InternVL3.5-30B-A3B` (`124.8 tok/s`), `Gemma-4-26B-A4B-IT` (`121.9 tok/s`), and `Inkling-2-Mini` (`111.3 tok/s`) all complete a 1-sheet engineering response (up to 512 output tokens) in **2.8 to 4.9 seconds** (`0.14s` to `0.33s` TTFT). By comparison, `Gemma-4-31B-IT` (`22.8 tok/s`, `24.00s` E2E) and `Muse-Glimmer-30B` (`25.8 tok/s`, `20.61s` E2E) require 20 to 24 seconds.
2. **Only four models fit the 15-sheet (`~48K` text + 15 PNGs) single-request stress test inside `65,536` tokens:** **`Kimi-VL-A3B-Thinking` (`11.49s`)**, **`Inkling-2-Mini` (`14.21s`)**, **`GLM-4.6V-Flash` (`20.36s`)**, and **`Muse-Glimmer-30B` (`37.41s`)**. Because each model encodes images at different token densities per PNG, those four compact vision tokenizers kept all 15 architectural sheets plus `~48K` text under the 65,536-token limit, while denser vision encoders returned `HTTP 400` context-length rejections (`>= 65,537` input tokens).
3. **Batch concurrency & power efficiency (`TPS/kW`):** Under `AA-SLT` load, almost every model drives the A100 PCIe board near its 300W thermal envelope (`258.7W` to `301.0W` mean power). Because power draw is nearly constant across architectures at saturation, energy efficiency scales directly with active parameter sparsity: `Kimi-VL-A3B` reaches **`978.7 tok/s` (`3,281 TPS/kW`)** and `Qwen3.6-35B-A3B-FP8 (Fast)` reaches **`878.7 tok/s` (`2,949 TPS/kW`)**, whereas `Gemma-4-31B-IT` (`58.25 GiB` weights leaving ~`14 GiB` for KV cache) saturates at `c=4` (`76.5 tok/s`, `257 TPS/kW`).
4. **A 66x spread in Compute Proxy (`Active Params × Output Tokens`):** Measuring active parameter-tokens per task (`Compute Proxy`, Chart 9), `Qwen3.6-35B (Fast)` consumes **`2,551 B·tok`** per task to reach an intelligence score of `34.5`. `Qwen3.8-27B (Thinking)` consumes **`169,776 B·tok`** per task (66.5x more compute) to score `30.6`, and `Muse-Glimmer-30B` consumes `96,222 B·tok` (37.7x more compute) to score `40.0`.

### 8.2 Engineering Field Notes: Running 21 Open-Weight VLMs on `vLLM 0.34.1rc1` (`SM 8.0`)

Running 21 diverse VLM architectures on a single pinned `vLLM` build exposed six concrete production engineering issues that self-hosting teams will encounter on A100 (`SM 8.0`):
1. **Upstream Startup Blockers (`MiniCPM-V-4.7`, `ERNIE-4.5-VL`, `DeepSeek-VL2`):** `MiniCPM-V-4.7-35B-A3B-FP8` loads its Marlin FP8 language weights cleanly (`35.40 GiB`) but crashes during vLLM's dummy multimodal warmup pass because `resampler.forward` leaves `pos_embed` on `cpu` while inputs sit on `cuda:0`. `ERNIE-4.5-VL-28B-A3B-Thinking` unconditionally imports `decord` inside its Hugging Face processor even when `--limit-mm-per-prompt '{"image":16,"video":0}'` disables video. `DeepSeek-VL2` hardcodes a 4,096-token context ceiling.
2. **`Inkling-2-Mini` Streaming Tool-Call Bug & Prefix-Caching Constraint on `SM 8.0`:** On `vLLM 0.34.1rc1`, `Inkling-2-Mini`'s `HummingExperts` runtime requires `--no-enable-prefix-caching` on `SM 8.0` (`vllm#70043`). In addition, when `stream: true` is combined with `--tool-call-parser inkling`, vLLM's delta streamer drops the closing `<|end_message|>` delimiter on tool calls. Using non-streaming requests for tool turns (which matches `NomicStirrupAgent`'s `Q5a` contract) resolves the parser bug cleanly.
3. **`Muse-Glimmer-30B` `reasoning_end_str` vs. `xgrammar` `response_format` Interaction:** In `vLLM 0.34.1rc1`, `MuseGlimmerReasoningParser` does not define a `reasoning_end_str` property. When a client sends `response_format: {"type": "json_schema", ...}`, vLLM logs a warning (`Structured output is disabled forreasoning parser MuseGlimmerReasoningParser because reasoning_end_str is not defined`) and silently drops grammar enforcement. On `AECV-Bench UC1`, when `Muse-Glimmer-30B` relied solely on `response_format` for the singular keys (`Door`, `Window`, `Space`, `Bedroom`, `Toilet`), it defaulted to pluralized JSON keys (`{"doors": ..., "windows": ..., "spaces": ..., "bedrooms": ..., "toilets": ...}`), scoring `0.0%` under strict singular-key matching despite achieving `49.6%` exact count accuracy on those plural keys. Spelling out the exact 5 singular JSON keys explicitly in the user prompt text restored `100%` singular-key compliance and yielded **`48.4%` (#1 overall on `AECV-Bench UC1`)** without needing `xgrammar` enforcement.
4. **`InternVL3.5-30B-A3B-HF` Dynamic-Tile Scheduler Livelock:** At `1536px` resolution, `InternVL3.5` slices each high-aspect-ratio floorplan into 10 to 13 dynamic `448×448` tiles (`2,560` to `3,328` image tokens per sheet). Under vLLM's default `--max-num-batched-tokens 2048` and encoder cache size, a single floorplan exceeds the scheduler's per-step token budget and causes the engine to livelock with zero progress. Setting both `--max-num-batched-tokens 16384` and `--encoder-cache-size 16384` alongside the model's native non-thinking chat template completely eliminates the livelock.
5. **`Ministral-3-14B-Reasoning-2512` Tekken Tokenizer Rejects `chat_template_kwargs`:** Unlike Hugging Face `PreTrainedTokenizerFast` models, vLLM's native Mistral `Tekken` tokenizer raises `HTTP 400 ValueError: Kwargs ['enable_thinking'] are not supported by this tokenizer` if `chat_template_kwargs` is passed in the payload. Omitting `chat_template_kwargs` (`send_chat_template_kwargs: false` in the recipe) allows `Ministral-3-14B` to emit its native `[THINK]...[/THINK]` reasoning blocks cleanly.
6. **`GLM-4.6V` Answer-Box Markup & NVIDIA Driver `580+` Power Telemetry:** Both `GLM-4.6V-AWQ` and `GLM-4.6V-Flash` wrap their final visible answers inside `<|begin_of_box|>...<|end_of_box|>` tokens after `</think>`; stripping these delimiters in the pre-extraction normalizer is essential for fair MCQ and JSON scoring. Separately, on NVIDIA driver `580.159.04`, `nvidia-smi --query-gpu=power.draw.average` returns `[N/A]` on A100 PCIe boards; polling instantaneous `power.draw` at `1 Hz` provides continuous Watt telemetry across all benchmarks.

---

## 9. Self-Hosted Replay Unit Economics (Azure `centralus` Single A100 Reference)

To translate GPU throughput and multi-turn latency into concrete self-hosting budget estimates, I computed unit economics from Layer C multi-turn trajectory replay waves using pinned Azure `centralus` pricing for `Standard_NC24ads_A100_v4` (`1× A100 80GB PCIe`, snapshot `2026-11-29T09:38:00Z`): **On-Demand PAYG (`$4.150/hr`)**, **1-Year Savings Plan (`$3.454/hr`)**, **1-Year Reserved Instance (`$2.713/hr`)**, **3-Year Savings Plan (`$2.560/hr`)**, **3-Year Reserved Instance (`$1.540/hr`)**, and **Spot (`$0.843/hr`)**.

Because Layer C executes `1` wave of `1` to `4` concurrently replayed trajectories per operating concurrency level (using each model's own recorded `Nomic AEC-Bench` trajectories, or standardized 6-turn synthetic AEC trajectories for the three tool-calling-unsupported models `Llama-4-Scout`, `InternVL3.5-30B`, and `Kimi-VL-A3B`), these figures represent **replay-estimated self-hosted cost per 100 multi-turn AEC tasks** rather than a multi-hour steady-state production queue. As defined in [`METHODOLOGY.md §6.3`](../METHODOLOGY.md), **Replay Paid GPU-Seconds per Task** divides elapsed paid wall GPU-seconds of the replay wave by the HTTP-completed trajectories in that wave, and applies the cluster utilization factor $u \in \{0.25, 0.50, 0.80\}$ exactly once:

$$\text{\$/100 Replay Tasks}(c, u) = 100 \times \frac{R_{\text{GPU}}(\$/\text{hr})}{3600 \times u} \times \text{GPU-Sec/Task}(c)$$

![Self-Hosted Replay Cost per 100 AEC Tasks Across Utilization and Commitment Tiers](charts/10_cost_utilization_curves.png)

| Model Profile | AEC Index (Macro) | Replay GPU-Sec / Task | Replay Batch TPS | **PAYG $/100 Replay Tasks (`u=50%`)** | 1-Yr RI $/100 (`u=50%`) | **3-Yr RI $/100 (`u=50%`)** | Spot $/100 (`u=50%`) | PAYG $/100 (`u=25%` / `u=80%`) | PAYG $/1M Out Tokens (`u=50%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Kimi-VL-A3B-Thinking** | 18.8 | **4.58s** | **335.4** | **$1.06** | $0.69 | **$0.39** | **$0.21** | $2.11 / $0.66 | **$6.87** |
| **InternVL3.5-30B-A3B-HF** | 25.1 | 6.90s | 222.6 | **$1.59** | $1.04 | **$0.59** | $0.32 | $3.18 / $0.99 | $10.36 |
| **Qwen3.6-35B-A3B-FP8 (Fast)** | **34.5** | 9.61s | 162.7 | **$2.21** | **$1.45** | **$0.82** | **$0.45** | $4.43 / $1.38 | $14.17 |
| **Llama-4-Scout-W4A16** | 31.9 | 10.37s | 148.1 | **$2.39** | $1.56 | **$0.89** | $0.49 | $4.78 / $1.49 | $15.56 |
| **Qwen3.6-35B-A3B-FP8 (Thk)** | 26.9 | 14.43s | 211.1 | $3.33 | $2.18 | $1.23 | $0.68 | $6.65 / $2.08 | $10.92 |
| **Qwen3.5-9B** | 25.7 | 14.58s | 126.0 | $3.36 | $2.20 | $1.25 | $0.68 | $6.72 / $2.10 | $18.30 |
| **MiMo-V2.6-Distill-Qwen-9B** | 27.3 | 15.31s | 101.7 | $3.53 | $2.31 | $1.31 | $0.72 | $7.06 / $2.21 | $22.67 |
| **Inkling-2-Mini** | 26.0 | 18.89s | 119.4 | $4.35 | $2.85 | $1.62 | $0.88 | $8.71 / $2.72 | $19.30 |
| **Step3-VL-10B** | **35.3** | 19.00s | 148.2 | **$4.38** | $2.86 | **$1.63** | $0.89 | $8.76 / $2.74 | $15.56 |
| **Ministral-3-14B-Reasoning** | 30.3 | 21.29s | 76.3 | $4.91 | $3.21 | $1.82 | $1.00 | $9.82 / $3.07 | $30.22 |
| **GLM-4.6V-Flash** | 31.4 | 22.05s | 278.7 | $5.08 | $3.32 | $1.89 | $1.03 | $10.17 / $3.18 | $8.27 |
| **GLM-4.6V-AWQ-4bit** | 32.1 | 30.74s | 187.3 | $7.09 | $4.63 | $2.63 | $1.44 | $14.18 / $4.43 | $12.31 |
| **Qwen3.8-27B (Thinking)** | 30.6 | 30.99s | 57.2 | $7.14 | $4.67 | $2.65 | $1.45 | $14.29 / $4.47 | $40.31 |
| **Qwen3.8-27B (Fast)** | 34.0 | 34.34s | 27.8 | $7.92 | $5.18 | $2.94 | $1.61 | $15.83 / $4.95 | $82.85 |
| **Muse-Glimmer-30B** | **40.0** | 36.44s | 69.6 | **$8.40** | $5.49 | **$3.12** | $1.71 | $16.80 / $5.25 | $33.14 |
| **Gemma-4-26B-A4B-IT** | 34.9 | 39.32s | 171.3 | $9.07 | $5.93 | $3.36 | $1.84 | $18.13 / $5.67 | $13.46 |
| **Gemma-4-31B-IT** | **40.4** | 40.49s | 56.8 | **$9.33** | $6.10 | **$3.46** | $1.90 | $18.67 / $5.83 | $40.62 |
| **Qwen3.8-27B-FP8** | 29.8 | 44.05s | 43.5 | $10.16 | $6.64 | $3.77 | $2.06 | $20.31 / $6.35 | $53.04 |

Three economic conclusions emerge from the replay cost data:
1. **Per-token cost (`$/1M OutTok`) and per-task replay cost (`$/100 Replay Tasks`) tell very different stories.** `Gemma-4-26B-A4B-IT` generates tokens cheaply (`$13.46 / 1M` output tokens at `171.3 tok/s` sustained replay throughput, beating `Qwen3.6-35B Fast` at `$14.17 / 1M`). However, in the `c=4` Layer C replay wave, `Gemma-4-26B-A4B-IT` averages **`6,735.2` output tokens per replayed task** (`26,941` tokens across 4 trajectories) versus **`1,562.8` output tokens** (`6,251` tokens across 4 trajectories) for `Qwen3.6-35B (Fast)`, making its replay-estimated per-task bill **4.1x higher (`$9.07` vs. `$2.21` per 100 replay tasks)**. Always budget VLMs by completed task rather than raw token price.
2. **`Qwen3.6-35B-A3B-FP8 (Fast)` and `Step3-VL-10B` anchor the high-value Pareto frontier.** At 50% utilization on a 3-year Reserved Instance (`$1.54/hr`), the Layer C replay estimate puts `Qwen3.6-35B (Fast)` at **`$0.82` per 100 replay tasks** (`$0.45` on Spot), and `Step3-VL-10B` at **`$1.63` per 100 replay tasks**.
3. **Offline precision with `Gemma-4-31B-IT` or `Muse-Glimmer-30B` remains highly affordable on reserved or spot capacity.** Under Layer C replay estimates, the top two dense 30B models cost `$8.40` to `$9.33` per 100 replay tasks on on-demand PAYG (`u=50%`), dropping to **`$3.12` to `$3.46` per 100 replay tasks** on a 3-year Reserved Instance and **`$1.71` to `$1.90` per 100 replay tasks** on Spot instances at 50% utilization (`$1.19` at 80% utilization).

---

## 10. Practical Deployment Recommendations, Limitations, and Outlook

### 10.1 Deployment Recommendations by AEC Workflow

| AEC Target Workflow | Primary Recommendation | Alternative / Backup | Why This Profile Wins |
|---|---|---|---|
| **Offline High-Precision Drawing & Spatial Audit** (no strict 60s latency cap) | **`Gemma-4-31B-IT`** (`40.4` Index, `75.0%` Fresh Img, `34.7%` `pass^3`) | **`Muse-Glimmer-30B`** (`40.0` Index, `71.6%` ArchSI, `48.4%` AECV) | Both achieve ~71% on `ArchSIBench` and ~48.4% on `AECV-Bench` with `0.0%` truncation. Choose `Gemma-4-31B-IT` for higher `pass^3` consistency (`34.7%`) and unseen metric generalization (`75.0%`); choose `Muse-Glimmer-30B` if you need 15-sheet (`~48K`) single-pass prefill (`37.4s`) and 3.3x higher batch throughput (`255.4` vs. `76.5 tok/s`). |
| **Interactive CAD / BIM Studio Copilot** ($\le 60\text{s}$ response SLA, high concurrency) | **`Qwen3.6-35B-A3B-FP8 (Non-Thinking)`** (`34.5` Studio Score, `167 tok/s`, `$2.21/100` replay) | **`Gemma-4-26B-A4B-IT`** (`27.1` Studio Score, `122 tok/s`, `0.0%` Zero-Target FPR) | `Qwen3.6-35B (Fast)` ranks #1 on the 60s studio leaderboard, #1 on fresh defect recall (`44.4%`), and has a Layer C replay estimate of `$0.82/100 replay tasks` on 3-Yr RI. Moreover, because both `Fast` and `Thinking` share the exact same `Qwen3.6-35B-A3B-FP8` deployment weights, one vLLM server can serve `enable_thinking: false` for element counting and `enable_thinking: true` (`54.6%` `FloorplanQA-Fresh`) for metric geometry queries. |
| **Multi-Turn Agentic PDF Construction Review** (`Stirrup` / Python sandbox) | **`Ministral-3-14B-Reasoning-2512`** (`8.4%` Nomic, `40/81` clean finishes) | **`Qwen3.6-35B-A3B-FP8 (Thinking)`** (`7.4%` Nomic, `33.3%` Fresh Defect Recall) | Both complete 12 to 15 tool-use turns comfortably inside a 4-minute deadline and actually write `/workspace/output.jsonl`. Pair either model with a deterministic post-verifier to filter out clean-sheet false positives. |
| **Low-VRAM Edge / Multi-Sheet Fast Triage** ($\le 20\text{ GiB}$ VRAM budget) | **`Step3-VL-10B`** (`18.95 GiB`, `35.3` Index) or **`GLM-4.6V-Flash`** (`19.17 GiB`, `31.4` Index) | **`Inkling-2-Mini`** (`18.78 GiB`, `58.8%` Fresh Img, `14.2s` 15-sheet E2E) | All three fit in ~19 GiB of VRAM. Use `Step3-VL-10B` for general architectural Q&A, `GLM-4.6V-Flash` for 15-sheet (`20.4s`) low-hallucination triage, and `Inkling-2-Mini` for zero-shot metric floorplan geometry (`58.8%`). |

### 10.2 Study Limitations and Caveats

1. **Single-A100 (`SM 8.0`, 80 GiB) hardware scope:** Restricting every model to one 80 GiB A100 PCIe GPU provides a clean, equal-hardware comparison for self-hosted deployments, but excludes multi-GPU flagship open-weight MoEs (such as 200B to 670B parameter models requiring `TP=4` or `TP=8` H100/B200 nodes). Furthermore, `SM 8.0` lacks native FP8 and FP4 Tensor Cores; relative throughput between BF16 and FP8 models will shift in favor of FP8 on Hopper (`SM 9.0`) and Blackwell (`SM 10.0`) GPUs.
2. **Stratified frozen manifests vs. exhaustive full-corpus sweeps:** Evaluating 18 models across `k=3` repeats plus invariance, counterfactual, and fresh-defect probes required 1,046 evaluated attempts per model (`~18,800` total model evaluations plus 3-layer perf suites). Using stratified frozen subsets (`102` `ArchSIBench` items, `60` `AECV-Bench` plans, `27` `Nomic` tasks, `80` `FloorplanQA-Fresh` rooms) enabled `k=3` `pass^3` measurement across every model at the cost of ±2.2 to ±3.5 point 95% bootstrap confidence intervals on the composite index.
3. **Fixed 240-second wall-clock timeout on `Nomic AEC-Bench`:** The 240-second per-trial deadline on `NomicStirrupAgent` reflects a realistic 4-minute interactive engineering wait limit, but heavily penalizes dense 30B models running at `23` to `27 tok/s` under `workers=8` load. Running `Gemma-4-31B-IT` or `Muse-Glimmer-30B` with a 15-minute offline timeout at `c=1` would likely recover several trials that timed out mid-inspection.

### 10.3 Analytical Outlook

I think the next twelve months of open-weight AEC model progress will be decided less by raw parameter scaling and more by **adaptive reasoning control** and **high-resolution vision token compression**. The paired `Qwen3.6-35B` and `Qwen3.8-27B` ablations demonstrate that a single model checkpoint already contains the visual capacity to score `41%` to `43%` on dense floorplan counting (in fast mode) and `55%` to `77%` on unseen metric room geometry (in thinking mode), yet static chat templates force practitioners to pick one failure mode or the other. Perhaps the most immediate win for open-weight VLM trainers is teaching reasoning models when *not* to ruminate: emitting a direct structured tally on perceptual counting tasks while reserving multi-thousand-token chain-of-thought for multi-hop spatial geometry and cross-sheet code verification.

I also expect agentic construction review scores on `Nomic AEC-Bench` to climb rapidly once open-weight post-training incorporates **explicit turn-budget awareness** and **negative (clean-sheet) training examples**. Today, even models that accurately read cropped structural details fail the end-to-end review loop because they either exhaust 15 turns cropping images without writing `/workspace/output.jsonl` (`Inkling-2-Mini`) or fabricate defects when handed a clean drawing (`80%` to `100%` clean-sheet FPR across four models). Closing that gap does not require a larger GPU; it requires training open-weight multimodal agents to treat "no defect found" and timely artifact serialization as first-class engineering outcomes.
