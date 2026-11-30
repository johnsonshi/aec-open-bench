# Open-Weight Physical Architecture & AEC Benchmark Methodology (v1.0)

**Version:** `1.0.0` (Gate-1 Hardened)  
**Inference Engine Standard:** Strictly **`vLLM`** (`vllm/vllm-openai:nightly`, pinned by exact image digest `@sha256:...` at Phase 4 launch; `TP=1`, no SGLang, no llama.cpp)  
**Hardware Envelope:** **Single NVIDIA A100 80GB PCIe (`SM 8.0`, `81,920 MiB = 80.00 GiB` HBM2e)**  
**Scope:** Open-weight multimodal models only. Closed/consumer API surfaces (Claude, OpenAI/GPT/ChatGPT, Gemini, and third-party serverless API platforms) are explicitly excluded; every comparison is strictly among self-hostable open-weight models under one equal 80 GiB GPU ceiling.  
**Methodology Lineage:** Synthesized from Artificial Analysis (*Mobile Device Benchmark Set*, *Intelligence Index v5.0.2*, *API Performance v3.0*, *System Load Test [AA-SLT]*, *AA-AgentPerf*, *Endpoint Accuracy Index v1.1*, *VIALS-AA*) and Liquid AI (*Pipette Scores / Calibration*).

---

## 1. Core Scientific Invariants

1. **Same pinned vLLM build across intelligence, robustness, and inference.** Every accuracy score, invariance drop, `pass^3` rate, token count, latency percentile, concurrency curve, and GPU Watt reading comes from the **exact same pinned vLLM container digest, HF commit SHA, safetensors SHA-256 checksums, quantization format, chat template, and vLLM parser flags**.
2. **Equal Single-80GiB GPU envelope (`SM 8.0`).** Heavily quantized 100B+ MoEs (107B–109B W4A16), FP8 mid-size MoEs (35B-A3B via Marlin W8A16), BF16 dense models (27B–31B), looped MoEs (26B / 5.4B eff. active via HummingExperts), heterogeneous multimodal MoEs (29.7B), and compact 9B–16B VLMs all compete inside **80.00 GiB VRAM** (weights + ViT + CUDA/runtime + BF16 KV cache).
3. **Native scoring + transparent bug auditing (zero LLM judge).** Every benchmark reports its **native deterministic scoring metric** alongside strengthened diagnostic checks (e.g., MAE + zero-target false-positive rate on `AECV-Bench UC1`; schema-valid JSONL check on `Nomic AEC-Bench`). Upstream dataset/verifier bugs are patched transparently and disclosed in §3.2.
4. **No silent rescue parsers.** Native vLLM tool-call parsing and native chat templates run verbatim. Malformed tool calls, OOMs, or mid-thought truncations are scored and reported transparently.
5. **Direct robustness & fresh held-out auditing.** Public benchmark scores are paired with item-validated invariance probes, clean-sheet false-positive traps, and freshly synthesized answer-free unseen floorplans.

---

## 2. Single-A100 80GiB vLLM Eligibility & Qualification Contract

### 2.1 Static Eligibility
1. Publicly downloadable (ungated) open weights natively accepting **image + text** inputs via `/v1/chat/completions`.
2. Natively registered in upstream `vLLM` `registry.py` without out-of-tree legacy plugins.
3. Loaded weights fit comfortably inside 80.00 GiB with BF16 KV cache at `max_model_len >= 32768` (standard target `65536`; models capped at `32768` due to native context or VRAM ceiling are explicitly tagged `reduced_context: true`).

### 2.2 Standardized SM 8.0 vLLM Policy (Resolving Cache & Fairness Invariants)
- **No native FP8/FP4 Tensor Cores on SM 8.0:** Prefer BF16 when weights ≤ ~58 GiB. For FP8 MoEs (`Qwen3.6-35B-A3B-FP8`, `MiniCPM-V-4.7-35B-A3B-FP8`), explicitly enforce `--moe-backend marlin` + `VLLM_USE_DEEP_GEMM=0` (`vllm#54318`). Keep **BF16 KV cache** on all models (never `--kv-cache-dtype fp8` on SM 8.0). Always cap `--max-model-len` and `--limit-mm-per-prompt '{"image": N, "video": 0, "audio": 0}'` (adapted per supported modality).
- **Apples-to-Apples Prefix-Caching Policy:**
  - **Primary Standardized Baseline (All Models — Equal Playing Field):** Disable prefix caching (`--no-enable-prefix-caching`) and speculative decoding (`DSpark`/`MTP`) across **all models** during Core 1, Core 2, Held-Out 4, Layer A, Layer B, and the primary Layer C / `Nomic` comparison so `Inkling-2-Mini` (which requires `--no-enable-prefix-caching` on SM 8.0 due to `vllm#70043`/`#70266`) competes under the exact same cache setting as every peer.
  - **Optional Native-Cache Production Lens (Reported Separately):** For models with bug-free APC on SM 8.0, run a secondary Layer C trajectory replay with prefix caching enabled and **one unique `cache_salt` per trajectory** (allowing natural intra-trajectory KV reuse while preventing cross-run leakage) to show production prefix-cache speedup transparently.

### 2.3 Two-Tier Pre-Run Live Qualification (`qualification.json`)
No model is marked SM 8.0–verified until it passes live probes on the actual A100 node:
- **Core VLM Gate (`Q1`–`Q4`, mandatory to enter study):**
  - `Q1`: `/v1/models` health & alias match
  - `Q2`: Observed `max_model_len` ≥ recipe target
  - `Q3`: Native multimodal PNG image call returns valid non-empty completion (verifies exact reasoning-tag contract—e.g., testing `Kimi-VL` raw `◁think▷` output before trusting any parser flag!)
  - `Q4`: Direct HTTP/1.1 streaming SSE (`direct-sse-no-retry-v1`) decodes cleanly with server `usage` token counts
  - *Failure handling:* Failing `Q1`–`Q4` (or 3 consecutive OOMs) marks the model **`infeasible_on_a100_vllm`** in `results/infeasible/` with exact logs; it is disclosed on the report's eligibility table.
- **Capability Sub-Gates (`Q5a`, `Q5b`, non-blocking for non-agentic tracks):**
  - `Q5a` (**Native Tool Calling**): `tool_choice: auto` produces valid structured tool call JSON. Models failing `Q5a` are **not** disqualified from the study; they run Core 1, Core 2, Held-Out 4, and Layer A/B perf in full, while transparently recording `0.0` (tagged `tool_calling_unsupported`) on agentic Core 3 (`Nomic AEC-Bench`), cleanly separating infrastructure/parser failure from task execution failure.
  - `Q5b` (**`ignore_eos` Exact-Length Replay**): Verified for both Layer B (`AA-SLT`) and Layer C (`aa-agentperf` replay). Failing `Q5b` runs Layer B and Layer C under `output_policy: natural_eos (non_comparable)` rather than silently comparing them against `ignore_eos: exact` models (matching `aa-agentperf-local`).

---

## 3. Core 3-Benchmark Intelligence Suite + Held-Out Benchmark

### 3.1 Estimands, Weighting & Exact Binary Pass Rules
The **AEC Open Intelligence Index (v1.0)** (0–100) is an equal-weighted blend (1/3 each) of **Core 1 (`ArchSIBench`)**, **Core 2 (`AECV-Bench UC1`)**, and **Core 3 (`Nomic AEC-Bench`)**, with **Held-Out 4 (`FloorplanQA-Fresh`)** reported side-by-side as the zero-contamination generalization score.

Because `ArchSIBench` subtasks vary in size (50–450 items upstream) and `Nomic AEC-Bench` eligible verified families vary in size (8–51 tasks across the **180 eligible verified tasks** after excluding the 16 broken `cross-reference-tracing` verifiers), every stratified benchmark explicitly freezes its item IDs and seed (`2026-11-29`) in `evals/manifests/` and reports **BOTH**:
1. **Macro-Balanced Score (Headline Estimand):** Equal weight per subtask/family (prevents a single large subtask from dominating architectural competence).
2. **Eligible-Population-Weighted Score (Horvitz-Thompson Estimand):** Re-weighted by eligible stratum sizes (`N_h / N_eligible` — e.g., `8/180` for `cross-reference-tracing` on Nomic's 180 eligible tasks, never pretending to estimate the 16 ungradable excluded tasks; the 16 excluded tasks are documented separately), validated empirically against the full 3,000-item `ArchSIBench` on fast anchor models (`Inkling-2-Mini`, `Qwen3.6-35B-A3B-FP8`).

| Track | Benchmark | Frozen Eval Set & Repeats | Native Metric & Explicit Binary Pass / `pass^3` Rule |
|---|---|---|---|
| **Core 1** | **ArchSIBench** (`HF: ArchSIBench/ArchSIBench`, `96c8aeef`, Apache-2.0) | **Stratified 510** (30 × 17 subtasks, frozen manifest) × **`k=3`** (`seeds {101, 202, 303}`) + Full 3,000 anchor calibration | **Primary:** Exact MCQ letter match (`A–D`) after reasoning-tag normalization (`macro_acc` & `pop_weighted_acc`). **Binary pass:** exact letter match; **`pass^3`** = exact in all 3 repeats. |
| **Core 2** | **AECV-Bench UC1** (`AECFoundry/AECV-Bench`, `e6f9364`) | **All 120 real floorplans** × **`k=3`** (`seeds {101, 202, 303}`) | **Primary (Native):** 5-field element exact-match accuracy (`Door`, `Window`, `Space`, `Bedroom`, `Toilet`, averaged across all 5 fields). **Diagnostics:** `plan_exact_5of5` (all 5 fields exact simultaneously), **`element_pass^3`** & **`plan_pass^3`**, **MAE**, **Zero-Target False-Positive Rate (`y=0, y_hat>0`)**, plus labeled native **MAPE** (explicitly noting upstream skips `y=0, y_hat!=0`). |
| **Core 3** | **Nomic AEC-Bench** (`nomic-ai/aec-bench`, `3f50ae8`, Apache-2.0) in pinned **`Stirrup`-protocol** constant agent harness (`NomicStirrupAgent` in `evals/nomic_aec.py`) | **Stratified 45 verified tasks** (5 × 9 families, frozen manifest, excluding 16 broken upstream verifiers) × **`k=3`** (`seeds {101, 202, 303}`) | **Primary (Native):** Mean upstream `tests/test.sh` continuous reward in `[0.0, 1.0]` (`macro` & `pop_weighted`). **Binary pass:** strict **`reward == 1.0`**; **`pass^3`** = `reward == 1.0` in all 3 repeats. **Strengthened diagnostic:** `schema_valid_reward` (zeros out malformed non-JSONL keyword dumps & invalid family field types!). Plus pinned `Stirrup`-protocol tool taxonomy. |
| **Held-Out 4** | **FloorplanQA-Fresh** (procedural answer-free generator, MIT, frozen seed `2026-11-29`) | **160 brand-new synthetic rooms** (20 × 8 geometry families), paired **`Image-Only`** vs. **`Structured-JSON`** (`k=3` on 40-room subset, `k=1` on all 160) | **Primary:** Unit-appropriate tolerances adapted from `arXiv:2507.07644v4` (explicitly extending the paper's 2%/5% relative rules with explicit zero-target floors): **`max(2% rel, 0.05 m)`** for lengths (`pair_distance`, `repositioning`), **`max(2% rel, 1.0°)`** for angles (`view_angle`), **`max(5% rel, 0.05 m²)`** for areas (`free_space`, `max_box`), exact `bool` (`placement`), exact set match (`obstruction`), and **valid collision-free path + ≤0.6 m Fréchet distance** (`shortest_path`, accepting any valid shortest path within tolerance). Reports **`Acc_heldout_img`** & **Modality Gap (`Score_JSON − Score_Image`)**. |

### 3.2 Audited Upstream Benchmark Bugs & Disclosed Fixes
1. **`ArchSIBench`:** Fix upstream `eval.py:104–112` bug that crushed all 2,450 single-image floorplans to `256px` (preserve `max_long_side=1024`) and normalize typo `"sub_task_tye"` on `q1490`.
2. **`AECV-Bench UC1`:** Load directly from `1 - Full Datasets/<folder>/` (bypassing 120 broken symlinks in `all-images/`); detect MIME type via magic bytes (3 `.jpg` files are WebP); log native image dimensions (37/120 >2048px, 24/120 >3000px) and any ViT max-side cap transparently.
3. **`Nomic AEC-Bench`:** Run inside **`NomicStirrupAgent` (`evals/nomic_aec.py`)**, our self-contained **pinned `Stirrup`-protocol constant agent harness** mirroring `ArtificialAnalysis/Stirrup`'s 3-tool (`code_exec`, `view_image`, `finish`) and 70%-compaction contract with hardened fail-closed sandbox isolation (never importing the upstream PyPI `stirrup` wheel). Exclude the **16/24 upstream `cross-reference-tracing` tasks** whose Python verifier tests `matches >= 2` on a 1-element `keywords` list (`11/24` have 0.0 max possible reward); draw our 5 `cross-reference-tracing` tasks strictly from the 8 verified gradable tasks; symlink `/workspace/sheet.pdf -> <task-name>.pdf` on all `detail-technical-review` tasks; pre-create `/logs/verifier`; keep `gt.json` and `tests/test.sh` strictly outside the agent sandbox (`0700` root-owned driver dir), terminate the entire child process group after every `code_exec` command, copy `/workspace/output.jsonl` to a separate verifier staging dir before grading, and run verifiers in a clean post-agent phase.
4. **`FloorplanQA-Fresh` (Answer-Free Provenance):** Build a clean **procedural rectilinear room-layout generator** (novel room polygons + non-overlapping furniture/doors/windows generated from seed `2026-11-29`, verified against overlap/boundary invariants and distinct from upstream HF layouts) rendered **strictly with answer-free clean metric-grid rendering** (`render_clean_floorplan.py` style—never diagnostic debug plots that print distances/angles/SUCCESS!).

### 3.3 Pilot-Calibrated Campaign Sizing Addendum (`2026-11-29`)
Live pilot measurements on `Inkling-2-Mini` (`515 tok/s` @ `c=8`, `2,535` mean reasoning+answer tokens/item on `ArchSIBench`) and `Qwen3.8-27B Thinking` (`203 tok/s` @ `c=8`) showed that running `510 × 3 + 340 = 1,870` single-turn `ArchSIBench` calls on dense 27B–31B thinking models consumes ~4–6 GPU-hours per model on Core 1 alone. To evaluate **10–14 open-weight models uniformly** under identical rules within a single multi-hour campaign while retaining tight paired cluster bootstrap CIs and `k=3` repeatability, the frozen v1.0 campaign manifests apply **Pilot-Calibrated Sizing** identically across every model (with single-turn batch concurrency raised to `c=24`):
- **Core 1 (`ArchSIBench` Stratified-102):** 6 items × all 17 subtasks = `102` frozen items × `k=3` repeats (`306` core attempts) + `51` option-permutation probes (3/subtask × 17) + direction-free 90° rotation probes (`max 3/subtask`).
- **Core 2 (`AECV-Bench UC1` Stratified-60):** `60` complexity-stratified real floorplans (20 per total-element tertile from the 120 verified plans, deterministic seed `2026-11-29`, `max_long_side=1536` so high-res `3840px` CAD scans fit cleanly inside every VLM's vision encoder cache, e.g., Inkling-2-Mini's 2,704-token cache, while preserving sharp door arcs and room labels) × `k=3` repeats (`180` core attempts) + `60` paired orientation/contrast robustness probes (`20 rot90`, `20 flip180`, `20 style_inv`).
- **Thinking Completion Budget (`12,288` single-turn / `6,144` per agent turn):** Live pilot measurements revealed that `max_tokens=4096` truncated `37%–55%` of `ArchSIBench` completions and `>90%` of `AECV-Bench` completions on thinking models mid-chain-of-thought (`Qwen3.6-35B-A3B-FP8` needed `8,117` tokens to finish counting all 5 fields on `0000-0001`). Accordingly, all thinking-enabled profiles automatically receive `max_tokens=12288` on single-turn evaluations (`6144` per multi-turn Nomic step) while non-thinking profiles use `4096`; any residual overruns are transparently logged and scored via Pipette `_blanked_truncated`.
- **Core 3 (`Nomic AEC-Bench` Stratified-27):** 3 verified gradable tasks × all 9 families = `27` frozen tasks (`9` Intra-Sheet, `9` Intra-Drawing, `9` Intra-Project) × `k=3` repeats (`81` agent trials, `max_turns=15`, `trial_timeout=240s`, `workers=8`), plus `12` verified clean-sheet twins + `9` fresh PyMuPDF-injected defects.
- **Held-Out 4 (`FloorplanQA-Fresh` 80):** `80` newly synthesized unseen rooms (`10` × 8 geometry families, seed `2026-11-29`), paired `Image-Only` vs. `Structured-JSON` (`k=3` on 24-room subset, `k=1` on all 80).
- **3-Layer vLLM Performance Suite:** Layer A (`3` warm requests/shape across 1/5/15 sheets), Layer B (`AA-SLT` `c ∈ {1,2,4,8,16,32}`, `25s` steady-state + `8s` ramp + `1 Hz` `nvidia-smi` power), Layer C (`aa-agentperf` real recorded AEC trajectories, `c ∈ {1,2,4}`, `1` wave + live GPU power).

---

## 4. Robustness, Overfitting & Anti-Benchmaxing Audit

We separate **empirical robustness & generalization checks** from overclaimed "contamination proofs":

1. **Check A — Item-Validated Invariance Probes (`Δ_inv`):**
   - **`ArchSIBench` Option-Order Permutation (170 items, 10/subtask across all 17 subtasks):** Permute A/B/C/D option assignments **for both text-option subtasks (13 subtasks: shuffle option strings) and image-option subtasks (4 subtasks: shuffle the 2×2 quadrant layout A/B/C/D of the four option images)** — 100% mathematically invariant across all 17 subtasks. Reports **Option-Permutation Flip Rate (%)** and **Position-Prior Bias** conditioned on the ground-truth answer distribution.
   - **`ArchSIBench` Direction-Free Geometric Rotation:** Apply 90° rotation **strictly to single-image items verified per-item** to contain zero directional, vertical, or handedness language (`left|right|north|south|east|west|top|bottom|above|below|upper|lower|front|back|behind|ahead|up|down|clockwise|counterclockwise|vertical|horizontal`) across the stem, every option, and any embedded compass/axis annotation (filtering out items such as `q0237`, `q0372`, and `q0800`).
   - **`AECV-Bench UC1` Orientation & Contrast Robustness (120 probes: 40 `rot90`, 40 `flip180`, 40 `style_inv`):** Door/window/space/bedroom/toilet counts are strictly invariant; explicitly framed as **orientation & OCR robustness** (acknowledging rotated text labels affect OCR alongside layout generalization), reporting **Accuracy Drop** and **Count Flip Rate (%)**.
2. **Check B — Fresh Unseen Procedural Rooms (`FloorplanQA-Fresh`):** Guaranteed post-cutoff synthetic rooms; reports **Held-Out Spatial Score**, **Rank Correlation vs. Public `ArchSIBench`**, and **JSON-vs-Image Modality Gap**.
3. **Check C — Clean-vs-Broken Specificity & Fresh Defects (`Nomic AEC-Bench`):**
   - **20 Verified Clean-Sheet Twins** (existing Nomic clean tasks + audited defect-free sheets from the same bid sets, verified for clean text layers and visual rendering) measuring **Clean-Sheet False-Positive Rate (`FPR_clean`)** with **exact 95% Wilson score confidence intervals**.
   - **15 Newly Injected Held-Out Defects** (programmatically edited callouts/notes verified on both PDF text layer and rendered PNG, with ground-truth keys isolated outside agent access) comparing **Fresh-Defect Recall** vs. **Original Nomic Recall**.
4. **Check D — Stochastic Repeat Stability (`pass@3 − pass^3`):** Measured across `k=3` independent-seed runs (`seeds {101, 202, 303}` at creator-recommended non-zero sampling temperature; deterministic `temp=0` baselines also logged where applicable).

---

## 5. Statistical Uncertainty & Reasoning-Markup Normalization

- **Paired Stratified Cluster Bootstrap CIs (Fixes `df=2` Student-t pitfall):** Headline 95% CIs on each benchmark, the composite AEC Open Intelligence Index, and pairwise model differences use **10,000 paired stratified item/document-cluster bootstrap resamples** over the frozen item set (capturing item sampling uncertainty and cross-model item correlation!). Repeat-to-repeat stochastic SD across `k=3` seeds is reported **separately** as a repeatability diagnostic.
- **Quantization Parity Check (AA Endpoint Accuracy Index Method):** Compare `Qwen3.8-27B` BF16 vs. `Qwen3.8-27B-FP8` on identical frozen items using paired bootstrap difference CIs (`95% CI` around `FP8 / BF16` ratio).
- **Reasoning-Markup Normalization (Liquid AI Pipette `scoring.md §7`):** Deterministic pre-extraction stripping covering `<think>…</think>`, `<|content_thinking|>…<|end_message|>` & `<|content_text|>` (Inkling 2), `<|channel>thought…<channel|>` (Gemma 4), `◁think▷…◁/think▷` (Kimi-VL — verified live in `Q3`!), `<|begin_of_box|>…<|end_of_box|>` (GLM-4.6V), and `[THINK]…[/THINK]` (Ministral 3). Report both raw score, `Context Budget Overruns (%)`, Pipette strict `_blanked_truncated` score, and **60s single-turn / 5-min agentic studio latency budget inversion**.

---

## 6. Three-Layer vLLM Inference, Power & Self-Hosted Cost Model

### 6.1 Execution Reference (Implementation Detail)
All measurements run on **1× NVIDIA A100 80GB PCIe (`Standard_NC24ads_A100_v4`, `SM 8.0`, 24 vCPU, 220 GiB RAM, local NVMe)** orchestrated via Kubernetes (`vLLM`, pinned digest). Every performance, power, and cost figure is normalized strictly per **1× A100 80GB GPU**.

### 6.2 Three-Layer vLLM Performance Suite
1. **Layer A — Single-Stream Multimodal Payloads (AA Performance v3.0):** `c=1`, 8 warm requests/shape (`cache_salt` isolated): 1-sheet (~2K in + 1 PNG → 512 out), 5-sheet (~16K in + 5 PNGs → 512 out), 15-sheet (~48K in + 15 PNGs → 512 out). Metrics: **TTFT**, **TTFA (incl. reasoning)**, **Full-Duration Output TPS**, **Decode TPS**, **E2E Time**.
2. **Layer B — Stepped Concurrency Load Test (AA-SLT):** 60s steady-state phases (15s ramp) at `c ∈ {1, 2, 4, 8, 16, 32}` until aggregate throughput plateaus (`4K` multimodal input, `512` output tokens, `ignore_eos: true`, unique `cache_salt`). Logs aggregate **System Output TPS**, median per-request TPS, **P95 TTFT**, response rate, and **`1 Hz` `nvidia-smi` GPU power (W)**.
3. **Layer C — Real AEC Agent Trajectory Replay (`aa-agentperf-local`):** Replay 6 recorded multi-turn `Nomic AEC-Bench` trajectories using pure zero-in-loop-parsing SSE (`direct-sse-no-retry-v1`), `ignore_eos: true`, and live GPU power telemetry—run in both **cache-off** (universal baseline) and **per-trajectory-salt APC** (for APC-safe models). SLO tiers: *Interactive Studio* (`P25 ≥ 30 tok/s, P95 TTFT ≤ 5s`) and *Batch Review* (`P25 ≥ 10 tok/s, P95 TTFT ≤ 15s`), normalized per GPU, per `$/hr`, and **per kW** measured GPU power.

### 6.3 Exact Shared-GPU Cost Formulas (Azure `centralus`, Snapshot `2026-11-29`)
Compute prices pinned to `infra/azure-centralus-pricing-2026-11-29.json` (`Standard_NC24ads_A100_v4`, Linux, `centralus`):
- **On-Demand PAYG (Headline):** `$4.150 / hr` · **1-Yr SP:** `$3.454 / hr` · **1-Yr RI:** `$2.713 / hr` · **3-Yr SP:** `$2.560 / hr` · **3-Yr RI:** `$1.540 / hr` · **Spot:** `$0.843 / hr`.

1. **Paid GPU-Seconds per Completed Task** at steady-state operating concurrency $c$ (explicitly accounting for concurrent batching—16 simultaneous 60s tasks consume `60/16 = 3.75` GPU-seconds/task, NOT 60!):
   $$\text{GPU-Sec/Task}(c) = \frac{\text{Elapsed Paid Wall GPU-Seconds of Steady-State Batch}(c)}{\text{Completed Tasks in Batch}}$$
2. **Self-Hosted Cost per 100 Completed AEC Tasks** at utilization $u \in \{0.25, 0.50, 0.80\}$ (headline: **$u = 0.50$ at Interactive SLO concurrency**, utilization applied **once**):
   $$\text{\$/100 Tasks}(c, u) = 100 \times \frac{R_{\text{GPU}}(\$/\text{hr})}{3600 \times u} \times \text{GPU-Sec/Task}(c)$$
3. **Effective Cost per 1M Output Tokens:**
   $$\text{\$/1M OutTok}(c, u) = \frac{R_{\text{GPU}}(\$/\text{hr})}{3600 \times \text{Sustained Aggregate Output TPS}(c) \times u} \times 10^6$$
4. **Compute Proxy (AA Inkling 2 Mini Standard):**
   $$\text{Compute Proxy} = \text{Effective Active Parameters (B)} \times \text{Mean Output Tokens per Task}$$

---

## 7. Auditable Artifact Schema
Every completed model × benchmark run writes an atomic directory with `summary.json` fsynced last: `deployment.json`, `measurement.json`, `qualification.json`, `items.jsonl` / `turns.jsonl`, `telemetry.jsonl`, `power.json`, and `summary.json`.
