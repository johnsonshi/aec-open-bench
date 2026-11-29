# Master Plan: Open-Weight Multimodal Models for Physical Architecture & AEC on vLLM

**Status:** Phase 2 Hardened Plan (Gate-1 Fixes Applied — Ready for Final Gate-1 Approval → Commit 1 → Autonomous Execution)  
**Core Question:** *Among the most widely used open-weight multimodal models fitting an accessible **Single 80GB GPU (`vLLM`, `TP=1`)**, which models sit on the true Pareto frontier of **architectural intelligence, multi-run consistency (`pass^3`), robustness & held-out generalization, speed (`TTFT`/`TTFA`/`TPS`), GPU power efficiency, and self-hosted cost per task**?*

**Non-Negotiable Scope & Framing:**
- **Strictly `vLLM`-standardized** (`vllm/vllm-openai:nightly` pinned by exact image digest `@sha256:...` at launch; `SM 8.0` A100 80GB — zero SGLang, zero llama.cpp).
- **Strictly open-weight models** — zero closed or consumer API platforms (no Claude, OpenAI/GPT/ChatGPT, Gemini consumer/API surfaces, or serverless API aggregators).
- **About the benchmarks and models, NOT Kubernetes/AKS** — AKS on `Standard_NC24ads_A100_v4` (`centralus`) is strictly an execution detail & transparent compute price reference in the methodology appendix.
- **Native deterministic scoring + empirical robustness & fresh held-out audit** — every benchmark uses its native deterministic scoring (with upstream bugs audited and patched transparently), paired with item-validated invariance probes, clean-sheet false-positive traps, and freshly synthesized answer-free unseen floorplans.

---

## 1. Phase 1 Discovery Summary (14 Cloned Repos + 22 Open-Weight Labs Audited)

Three parallel Gemini discovery agents audited **14 Chinese open-weight labs**, **8 US/European open-weight labs**, **upstream `vllm-project/vllm` SM 8.0 kernel/parser source**, and **all 9 candidate AEC benchmark repositories + existing cluster runtime**:

- **Observed Cluster Runtime:** `2 × Standard_NC24ads_A100_v4` (`centralus`, `81,920 MiB` VRAM, NVIDIA driver `580.159.04`, `~811 GiB` free local `/mnt/nvme` per node), currently running `vllm 0.34.1rc1.dev319` (`torch 2.14.0+cu130`, `CUDA 13.0`) with `thinkingmachines/Inkling-2-Mini` pre-cached. *(Exact container digest will be pinned and recorded in `deployment.json` during Phase 4!)*
- **Critical Upstream Benchmark Bugs Audited & Patched Transparently:**
  1. **`ArchSIBench`:** Upstream `eval.py:104–112` crushes all 2,450 single-image floorplans to `256px` before the `1024px` branch, and `q1490` misspells `sub_task_type` as `sub_task_tye`. Fixed cleanly (`max_long_side=1024`, key normalized).
  2. **`Nomic AEC-Bench`:** **16/24** upstream `cross-reference-tracing` verifiers test `matches >= 2` on a 1-element keyword list (`11/24` have 0.0 max possible reward); all **14/14 `detail-technical-review`** tasks instruct `/workspace/sheet.pdf` while copying `<task>.pdf`; **134/196** omit `mkdir -p /logs/verifier`. Our frozen stratified 45-task core draws strictly from verified gradable tasks, symlinks `/workspace/sheet.pdf`, pre-creates `/logs/verifier`, runs verifiers outside the isolated agent sandbox, and logs both native reward and schema-valid reward.
  3. **`AECV-Bench UC1`:** `all-images/` has 120 broken symlinks (load from `1 - Full Datasets/`); 3 `.jpg` files are WebP (use magic-byte MIME detection); native `Mean Accuracy` averages all **5** fields (`Door`, `Window`, `Space`, `Bedroom`, `Toilet`); upstream MAPE skips `y=0, y_hat!=0` so we pair it with MAE, `plan_exact_5of5`, and zero-target false-positive rate.
  4. **`FloorplanQA-Fresh`:** Fix broken `src.qa_pairs_generation` imports, strip hardcoded `swapped_labels` file reads, replace salted `hash()` with deterministic `hashlib.md5`, and build a clean **answer-free procedural room-layout generator** (never using diagnostic debug plots that print answers!).
  5. **Confirmed Exclusions:** `BIM-Edit` (text-only 20-turn IfcOpenShell coding, 0.9–3.4% floor effect, no public eval repo), `FloorPlanBench` (classical NSGA-II/SA optimizer with zero LLM baseline), `EngDesign-Open` (only 7/63 tasks are structural), `MMArch` (8-file static page, unreleased), `StructureClaw-Bench` (deferred to v1.1 due to full `structureclaw` + OpenSees backend + two-stage vision wrapper), `AECBench` (text-only Chinese GB-code exam), `DS2D` (2024 LoRA fine-tune).

---

## 2. Candidate Single-A100 80GiB Open-Weight Model Roster (All Pinned; Live SM 8.0 Qualification Pending)

Every model below is ungated on Hugging Face, fits ≤ ~61 GiB loaded weights, and appears in upstream `vLLM` `main`. **Status of every row is `CANDIDATE — PENDING LIVE A100 QUALIFICATION (`Q1`–`Q5`)`** until verified live on the actual A100 node in Phase 4/5!

### Priority Wave 1 — Flagship Pilot & Core Cohort (10 Priority Models / 12 Rows across 8 Major Labs)

| # | Lab | Model (HF ID + Exact Pin) | Arch & Params | Loaded VRAM (GiB) | License | Candidate vLLM SM 8.0 Launch Policy |
|---:|---|---|---|---:|---|---|
| **P1** | Thinking Machines | `thinkingmachines/Inkling-2-Mini` (`c9d02830`) | Looped MoE 26.4B / 5.4B eff. (3× loop) | **18.78 GiB** | Apache-2.0 | **Pilot #1 (Fast MoE):** `HummingExperts`, `--no-enable-prefix-caching`, no DSpark, `--reasoning-parser inkling` *(pre-cached!)* |
| **P2** | Alibaba Qwen | `Qwen/Qwen3.8-27B` (`37561816`) *(Thinking + Non-Thinking)* | Dense Hybrid 27.8B | **51.75 GiB** (BF16) | Apache-2.0 | **Pilot #2 (Dense 27B):** Native `qwen3_5`, `--reasoning-parser qwen3 --tool-call-parser qwen3_coder` |
| **3** | Alibaba Qwen | `Qwen/Qwen3.8-27B-FP8` (`c3a462cc`) | Dense Hybrid 27.8B (FP8 Marlin) | **28.75 GiB** (FP8) | Apache-2.0 | Direct **BF16 vs. FP8 Endpoint-Accuracy** & throughput/KV parity check on SM 8.0 |
| **4** | Alibaba Qwen | `Qwen/Qwen3.6-35B-A3B-FP8` (`c653bba4`) *(Thinking + Non-Thinking)* | Hybrid MoE 35.9B / 3B | **34.89 GiB** (FP8) | Apache-2.0 | **`--moe-backend marlin`**, `VLLM_USE_DEEP_GEMM=0`, `--reasoning-parser qwen3 --tool-call-parser qwen3_coder` |
| **5** | Google | `google/gemma-4-31B-it` (`842da379`) | Dense 31.3B | **58.25 GiB** (BF16) | Apache-2.0 | `--reasoning-parser gemma4 --tool-call-parser gemma4 --mm-processor-kwargs '{"max_soft_tokens":1120}'` (+ `280` ablation) |
| **6** | Google | `google/gemma-4-26B-A4B-it` (`4d7ae498`) | Sparse MoE 25.8B / 4B | **48.07 GiB** (BF16) | Apache-2.0 | Same Gemma 4 flags; Western sparse-MoE peer |
| **7** | Meta | `meta-models/Muse-Glimmer-30B` (`1297fd7d`) | Dense 29.8B + ViT-G/14 | **55.46 GiB** (BF16) | Apache-2.0 | `--generation-config auto --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer` |
| **8** | OpenBMB | `openbmb/MiniCPM-V-4.7-35B-A3B-FP8` (`4b7b0537`) | Hybrid MoE 35.2B / 3B + LLaVA-UHD v4 | **35.40 GiB** (FP8) | Apache-2.0 | Native `MiniCPMV4_7`, `--moe-backend marlin`, zero `trust_remote_code` |
| **9** | Baidu | `baidu/ERNIE-4.5-VL-28B-A3B-Thinking` (`e7487b6f`) | Heterogeneous Text+Vision MoE 29.7B / 3B | **55.27 GiB** (BF16) | Apache-2.0 | `--trust-remote-code --enforce-eager --reasoning-parser ernie45 --tool-call-parser ernie45` |
| **10** | Shanghai AI Lab | `OpenGVLab/InternVL3_5-30B-A3B-HF` (`647fbc96`) | Sparse MoE 30.8B / 3.6B + InternViT | **57.46 GiB** (BF16) | Apache-2.0 | Native `-HF` (`auto_map=False`), `--reasoning-parser qwen3` |

### Priority Wave 2 — Compact Lab Anchors & 100B+ 4-Bit MoEs (Auto-Queued Dynamically After Pilot Timing!)
11. **`zai-org/GLM-4.6V-Flash`** (`411bb4d7`, 10.3B, **19.17 GiB** BF16, MIT)
12. **`moonshotai/Kimi-VL-A3B-Thinking-2506`** (`aa173098`, 16.4B/2.8B MLA MoE, **30.56 GiB** BF16, MIT — *verify raw `◁think▷` output during `Q3` before choosing parser vs. client-side normalizer!*)
13. **`cyankiwi/GLM-4.6V-AWQ-4bit`** (`bae3b086`, 107.7B/12B MoE W4A16 Marlin, **60.65 GiB**, MIT)
14. **`RedHatAI/Llama-4-Scout-17B-16E-Instruct-quantized.w4a16`** (`e8b8a7ca`, 109.4B/17B MoE W4A16 Marlin, **60.42 GiB**, `--max-model-len 32768`)
15. **`stepfun-ai/Step3-VL-10B`** (`5026053b`, 10.2B + 1.8B PE-Encoder, **18.95 GiB**, Apache-2.0)
16. **`XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B`** (`4ebd5043`, 9.4B, **17.53 GiB**, MIT)
17. **`Qwen/Qwen3.5-9B`** (`c2022362`, 9.65B, **17.98 GiB**, Apache-2.0)
18. **`mistralai/Ministral-3-14B-Reasoning-2512`** (`5d85865c`, 14B, **25.97 GiB** loaded, Apache-2.0)
19. **`deepseek-ai/deepseek-vl2`** (`f363772d`, 27.5B/4.5B MLA MoE, **51.19 GiB**, `--hf-overrides '{"architectures":["DeepseekVLV2ForCausalLM"]}'`)

### Transparently Disqualified Major Open-Weight Labs / Models (Published in Report)
- **Multi-GPU Giants (>80 GiB):** `DeepSeek-V4.1-Flash-1017` (475.25 GiB), `DeepSeek-V4-Flash-Vision-Exp` (156.29 GiB), `Kimi-K3.1-Pro` (1,454 GiB), `Kimi-K2.7-Code` (554 GiB), `Qwen3.8-Flash-Next-FP8` (172.78 GiB), `GLM-5.3-Flash` (305.79 GiB), `GLM-4.6V-FP8` (102.45 GiB), `Hy4-FP8` (732 GiB), `Hy4-flash-FP8` (267 GiB), `MiniMax-M3.1-Flash` (235.08 GiB), `Step-3.7-Flash-NVFP4` (120.37 GiB), `LongCat-2.5-W4A4` (1,244 GiB), `LongCat-Flash-Omni-FP8` (621 GiB), `Ling-3.2-air` (120.40 GiB), `ERNIE-4.5-VL-424B` (789 GiB), `Inkling-2-Small` (393 GiB), `Muse-Spark-Open-NVFP4` (533 GiB).
- **Borderline OOM / SM 8.0 Kernel Traps:** `Qwen3.5-122B-A10B-GPTQ-Int4` (73.45 GiB weights alone), `Nemotron-3.5-Super-VL-120B-NVFP4` (69.86 GiB, `vram_min=91 GiB`), `Ling-3.0-flash-VL-int4/fp4` (70.85 GiB OOM / SM 8.0 UE8M0 `[128,128]` trap), `InternVL3_5-38B-HF` (71.51 GiB).
- **Not in Upstream vLLM v0.34+:** `tencent/Hy-Embodied-VLM-1.0` (56.86 GiB, plugin pinned to legacy `vllm==0.14.1`), `inclusionAI/Ming-Lite-Omni-1.5`, `meituan-longcat/LongCat-Next`.
- **Non-Multimodal or Non-Generative:** `openai/gpt-oss-20b` & `120b` (text-only), `baselabs/{joey,elephant,mammoth,groundhog,bison}-1` (non-generative slot-decision classifiers), `ByteDance-Seed` (Doubao/Seed-VL closed API; `Seed-OSS-36B` text-only).

---

## 3. Pilot-Backed Execution Schedule & Multi-Phase Gates

Rather than guessing overnight wall-clock budgets upfront, **Phase 4 pilots two representative extremes simultaneously** (**Node 0: `Inkling-2-Mini` [fast looped MoE]** + **Node 1: `Qwen3.8-27B` [dense 27B BF16]**) to measure actual download, vLLM boot, `ArchSIBench`, `AECV-Bench UC1`, `Nomic AEC-Bench` (parallelized at 6–8 sandboxes/node), `FloorplanQA-Fresh`, and 3-layer perf durations. The overnight Wave 1/Wave 2 scheduler dynamically prioritizes the highest-value labs within the remaining wall-clock budget (reserving ≥ 60 minutes at the end for Phase 6 charts, blog generation, and Review Gate #3).

| Phase | Milestone & Independent Gate |
|---|---|
| **Phase 1 (DONE)** | 3 parallel Gemini discovery agents audited 22 labs, upstream vLLM SM 8.0 kernels/parsers, cluster runtime, and all 9 candidate AEC benchmarks. |
| **Phase 2 (Active)** | Hardened `METHODOLOGY.md`, `PLAN.md`, `AGENTS.md`, `tools/check_leaks.py` + `tests/test_check_leaks.py` → **Review Gate #1 (`rubber-duck`) Approval** → Install hooks → **Commit 1**. |
| **Phase 3** | Build modular `vLLM`-only harness (`recipes/`, `evals/`, `perf/`, `infra/aks/`): frozen dataset manifests, answer-free procedural `FloorplanQA-Fresh` generator, item-validated invariance & counterfactual generators, Pipette markup normalizer, native deterministic scorers, isolated pinned `Stirrup`-protocol `Nomic` runner (`NomicStirrupAgent` in `evals/nomic_aec.py`, mirroring `ArtificialAnalysis/Stirrup`'s 3-tool [`code_exec`, `view_image`, `finish`] & 70%-compaction contract), and 3-layer vLLM perf/power harness → full unit tests → **Review Gate #2 (`code-review` + `rubber-duck`)** → **Commit 2 & 3**. |
| **Phase 4 (Infra & Pilot)** | Populate gitignored `.env`, safely replace idle GPU worker pods via `kubectl` (cluster/node pools untouched), ensure Premium ACR token+scope-map & Blob backup container in supporting subscription, prefetch datasets to `/mnt/nvme`, and execute **2-Model Pilot (`Inkling-2-Mini` + `Qwen3.8-27B`)** to verify live SM 8.0 qualification + empirical timing budget. |
| **Phase 5 (Overnight Parallel Waves)** | Run qualified **Wave 1** models (and **Wave 2** as empirical budget allows) in parallel across Node 0 & Node 1; atomic `summary.json` checkpoint + Blob backup + sanitized git commit per wave; circuit breakers log and advance past any infeasible model. |
| **Phase 6 (Visuals, Blog & Final Audit)** | Reconcile all unrounded metrics + 10,000-resample paired cluster bootstrap CIs in `results/warehouse.json` → render **11 bespoke Artificial Analysis–style vector SVG + 2× Retina PNG diagrams** (custom SVG + headless Chrome, zero default Matplotlib) + interactive `report/index.html` + flagship `report/BLOG.md` → **Review Gate #3 (`rubber-duck`)** verifying every figure, claim, and `tools/check_leaks.py --history` → Final Commit! |

---

## 4. Bespoke Artificial Analysis–Style Visualization Portfolio (11 Charts)

Custom deterministic SVG + headless Chrome 2× Retina PNG (`2400×1350px` / `2400×1600px`) + interactive `report/index.html`:
1. **Hero 1 — AEC Open Intelligence Index vs. Self-Hosted Cost per 100 Tasks** (`centralus` PAYG $4.15/hr @ 50% util + 3-Yr RI $1.54/hr band, dashed Pareto frontier, `↖ Most attractive quadrant`)
2. **Hero 2 — AEC Open Intelligence Index vs. End-to-End Time per Task** (with 60s / 5-min studio interactive threshold)
3. **Overall AEC Index & Per-Pillar Grouped Leaderboard** (`ArchSIBench`, `AECV-Bench UC1`, `Nomic AEC-Bench`, paired bootstrap 95% CIs, macro vs. population-weighted toggle, Thinking vs. Non-Thinking)
4. **Robustness & Anti-Benchmaxing Audit** (Public vs. Perturbed/Permuted `Δ_inv` vs. Zero-Contamination `FloorplanQA-Fresh` + `Nomic` Clean-Sheet FPR w/ 95% Wilson CIs)
5. **Multi-Run Consistency (`pass@1` vs. `pass@3` vs. `pass^3`)** (VIALS-AA-style stacked `0/3`, `1/3`, `2/3`, `3/3` bars)
6. **Budget & Truncation Overrun Inversion** (64K uncapped vs. 60s/5m interactive budget + `Overruns %` & Pipette `_blanked_truncated`)
7. **Multimodal Latency & Speed Dashboard** (TTFT, TTFA incl. reasoning, Decode TPS, Output TPS across 1/5/15-sheet drawings)
8. **vLLM Concurrency & GPU Power Pareto Frontier (`AA-SLT` + `AA-AgentPerf`)** (`P25` per-agent speed vs. Aggregate TPS per GPU, per $/hr, and **per kW** measured power across `c=1..32` with SLO lines)
9. **Compute Proxy & Token Economy** (`AEC Index` vs. `Eff. Active Params × Mean OutTok/Task` + stacked input/image/reasoning/answer tokens)
10. **Self-Hosted Utilization & Commitment Cost Curves** (`$/100 AEC Tasks` across 25%–80% utilization for PAYG / 1-Yr RI / 3-Yr RI / Spot)
11. **Diagnostic Panels** (`ArchSIBench` 17-subtask heatmap, pinned `Stirrup`-protocol tool-call anatomy, `FloorplanQA-Fresh` JSON-vs-Image **Modality Gap** slope chart, and side-by-side annotated blueprint trajectory comparison)
