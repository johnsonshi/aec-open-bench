# Open-Weight Physical Architecture & AEC Benchmark Methodology (v1.0)

*By Johnson Shi*

- **Version:** `1.0.0`
- **Inference Engine Standard:** Strictly **`vLLM`** (`vllm/vllm-openai@sha256:b9f6c249f4cc7868ef1b8c214be8ffe28460da910b08ddbd3608da908b530797`, `vllm 0.34.1rc1.dev319+g70b67cf80`, `torch 2.14.0+cu130`, `CUDA 13.0`; `TP=1`, no SGLang, no llama.cpp)
- **Hardware Envelope:** **Single NVIDIA A100 80GB PCIe (`SM 8.0`, `81,920 MiB = 80.00 GiB` HBM2e, driver `580.159.04`)**
- **Scope:** Open-weight multimodal models only. Closed/consumer API surfaces (Claude, OpenAI/GPT/ChatGPT, Gemini, and third-party serverless API platforms) are explicitly excluded; every comparison is strictly among self-hostable open-weight models under one equal 80 GiB GPU ceiling.
- **Methodology Lineage:** Synthesized from Artificial Analysis (*Mobile Device Benchmark Set*, *Intelligence Index v5.0.2*, *API Performance v3.0*, *System Load Test [AA-SLT]*, *AA-AgentPerf*, *Endpoint Accuracy Index v1.1*, *VIALS-AA*) and Liquid AI (*Pipette Scores / Calibration*).

---

## 1. Core Scientific Invariants

1. **Same pinned vLLM build across intelligence, robustness, and inference.** Every accuracy score, invariance drop, `pass^3` rate, token count, latency percentile, concurrency curve, and GPU Watt reading comes from the **exact same pinned vLLM container digest, HF commit SHA, quantization format, chat template, and vLLM parser flags**.
2. **Equal Single-80GiB GPU envelope (`SM 8.0`).** Quantized 100B+ MoEs (107B–109B W4A16), FP8 mid-size MoEs (35B-A3B via Marlin W8A16), BF16 dense models (9B–31B), looped MoEs (26.4B / 5.4B effective active via HummingExperts), and compact 9B–16B VLMs all compete inside **80.00 GiB VRAM** (weights + ViT + CUDA/runtime + BF16 KV cache).
3. **Native scoring + transparent bug auditing (zero LLM judge).** Every benchmark reports its **native deterministic scoring metric** alongside strengthened diagnostic checks (MAE + zero-target false-positive rate on `AECV-Bench UC1`; schema-valid JSONL check on `Nomic AEC-Bench`). Upstream dataset/verifier bugs are patched transparently and disclosed in §3.2.
4. **No silent rescue parsers.** Native vLLM tool-call parsing and native chat templates run verbatim. Malformed tool calls, OOMs, mid-thought truncations, or vLLM parser/grammar incompatibilities are scored and documented transparently.
5. **Direct robustness & fresh held-out auditing.** Public benchmark scores are paired with item-validated invariance probes, clean-sheet false-positive traps, freshly injected blueprint defects, and freshly synthesized answer-free unseen floorplans.

---

## 2. Single-A100 80GiB vLLM Eligibility & Qualification Contract

### 2.1 Static Eligibility
1. Publicly downloadable (ungated) open weights natively accepting **image + text** inputs via `/v1/chat/completions`.
2. Natively registered in upstream `vLLM` without out-of-tree legacy plugins.
3. Loaded weights fit comfortably inside 80.00 GiB with BF16 KV cache at `max_model_len >= 32768` (standard target `65536`; models capped at `32768` or native `40960` due to native position embeddings or VRAM ceiling are explicitly tagged `reduced_context: true`).

### 2.2 Standardized SM 8.0 vLLM Policy
- **No native FP8/FP4 Tensor Cores on SM 8.0:** Prefer BF16 when weights fit cleanly with headroom (`<= ~58 GiB`). For FP8 MoEs (`Qwen3.6-35B-A3B-FP8`, `MiniCPM-V-4.7-35B-A3B-FP8`), explicitly enforce `--moe-backend marlin` + `VLLM_USE_DEEP_GEMM=0` (`vllm#54318`). Keep **BF16 KV cache** (`--kv-cache-dtype auto`) on all models. Cap `--max-model-len` and `--limit-mm-per-prompt '{"image":16,"video":0,"audio":0}'`.
- **Model-Specific vLLM Compatibility Flags (Verified Live on `v0.34.1rc1`):**
  - `Inkling-2-Mini`: `HummingExperts` runtime, `--no-enable-prefix-caching` (SM 8.0 requirement, `vllm#70043`/`#70266`), no DSpark, `--reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling`.
  - `Muse-Glimmer-30B`: `--generation-config auto --reasoning-parser muse_glimmer --enable-auto-tool-choice --tool-call-parser muse_glimmer`.
  - `InternVL3.5-30B-A3B-HF`: native `max_model_len=40960` (`reduced_context: true`), non-thinking chat template (no `<think>` block), and `--max-num-batched-tokens 16384 --encoder-cache-size 16384` so dynamic-tiled floorplans (`2,560–3,328` image tokens) fit cleanly without scheduler livelock.
  - `Ministral-3-14B-Reasoning-2512`: `send_chat_template_kwargs: false` because vLLM's Mistral Tekken tokenizer rejects `chat_template_kwargs` with HTTP 400 while natively emitting `[THINK]…[/THINK]` reasoning blocks.
  - `Step3-VL-10B`: `--trust-remote-code` for Hugging Face custom vision modeling code, with `--reasoning-parser deepseek_r1 --enable-auto-tool-choice --tool-call-parser hermes`.
  - `Gemma 4` (`31B-it`, `26B-A4B-it`): `--mm-processor-kwargs '{"max_soft_tokens":1120}'` (high-detail visual token budget) with native `gemma4` reasoning and tool-call parsers.
- **Apples-to-Apples Prefix-Caching Policy:** Disable prefix caching (`--no-enable-prefix-caching`) and speculative decoding across **all models** for the primary baseline so every architecture competes under identical cache semantics.

### 2.3 Two-Tier Pre-Run Live Qualification (`qualification.json`)
Every candidate runs live qualification probes on the actual A100 node before evaluation:
- **Core VLM Gate (`Q1`–`Q4`, mandatory to enter study):**
  - `Q1`: `/v1/models` health & alias match
  - `Q2`: Observed `max_model_len >=` recipe target (`>= 32768`)
  - `Q3`: Native multimodal PNG image call returns valid non-empty completion (records exact reasoning-tag contract, e.g. `Kimi-VL` inline `◁think▷…◁/think▷`)
  - `Q4`: Direct HTTP/1.1 streaming SSE (`direct-sse-no-retry-v1`) decodes cleanly with server `usage` token counts
  - *Failure handling:* Models failing startup or `Q1`–`Q4` (or hitting 3 consecutive OOMs) are marked **`infeasible_on_a100_vllm`** in `results/infeasible/` with full vLLM error tails and disclosed transparently on the leaderboard.
- **Capability Sub-Gates (`Q5a`, `Q5b`, non-blocking for non-agentic tracks):**
  - `Q5a` (**Native Tool Calling**, non-streaming `tool_choice: auto` matching `NomicStirrupAgent`): verifies valid structured tool call JSON. Models failing `Q5a` run Core 1, Core 2, Held-Out 4, and Layer A/B perf in full while recording `0.0` (tagged `tool_calling_unsupported`) on agentic Core 3 (`Nomic AEC-Bench`).
  - `Q5b` (**`ignore_eos` Exact-Length Replay**): verifies exact output-length control for Layer B (`AA-SLT`) and Layer C (`aa-agentperf` replay). Models failing `Q5b` are tagged `output_policy: natural_eos_non_comparable`.

---

## 3. Core 3-Benchmark Intelligence Suite + Held-Out Benchmark

### 3.1 Estimands, Weighting, Token Budgets & Exact Pass Rules
The **AEC Open Intelligence Index (v1.0)** (0–100) is an equal-weighted blend (1/3 each) of **Core 1 (`ArchSIBench`)**, **Core 2 (`AECV-Bench UC1`)**, and **Core 3 (`Nomic AEC-Bench`)**, with **Held-Out 4 (`FloorplanQA-Fresh`)** reported side-by-side as the zero-contamination generalization score.

Because `ArchSIBench` subtasks vary in size (50–450 items upstream) and `Nomic AEC-Bench` eligible families vary in size (8–51 tasks across the **180 eligible verified tasks** after excluding 16 broken `cross-reference-tracing` verifiers), every stratified benchmark freezes its item IDs and seed (`2026-11-29`) with SHA-256 verification and reports **both**:
1. **Macro-Balanced Score (Headline Estimand):** Equal weight per subtask/family so no single large subtask dominates architectural competence.
2. **Eligible-Population-Weighted Score (Horvitz-Thompson Estimand):** Re-weighted by eligible stratum sizes (`N_h / N_eligible`, e.g., `8/180` for `cross-reference-tracing` on Nomic's 180 eligible tasks).

**Completion Token Budgets & Concurrency:** Architectural floorplan reasoning on thinking models routinely consumes 4K–10K chain-of-thought tokens before emitting a final letter or JSON object. Every thinking-enabled profile receives **`max_tokens=12288`** on single-turn evaluations (`6144` per multi-turn agent step in Nomic) while non-thinking profiles receive **`4096`**, evaluated uniformly at `c=24` single-turn batch concurrency (`workers=8` on Nomic). Residual cutoffs are logged and scored transparently via Liquid AI Pipette `_blanked_truncated`.

| Track | Benchmark | Frozen Eval Set & Repeats | Native Metric & Explicit Binary Pass / `pass^3` Rule |
|---|---|---|---|
| **Core 1** | **ArchSIBench** (`HF: ArchSIBench/ArchSIBench`, `96c8aeef`, Apache-2.0) | **Stratified-102** (`6 × 17` subtasks, SHA `20773f59…`) × **`k=3`** (`seeds {101, 202, 303}` → `306` core attempts) + `51` option-perm + `27` rot90 probes (`384` total) | **Primary:** Exact MCQ letter match (`A–D`) after reasoning-markup normalization (`macro_acc` & `pop_weighted_acc`). **Binary pass:** exact letter match; **`pass^3`** = exact in all 3 repeats. |
| **Core 2** | **AECV-Bench UC1** (`AECFoundry/AECV-Bench`, `e6f9364`) | **Stratified-60** (`20` per total-element complexity tertile from the `120` verified plans, seed `2026-11-29`, `max_long_side=1536`) × **`k=3`** (`180` core attempts) + `60` robustness probes (`240` total) | **Primary (Native):** 5-field element exact-match accuracy (`Door`, `Window`, `Space`, `Bedroom`, `Toilet`). **Diagnostics:** `plan_exact_5of5`, **`element_pass^3`**, **`plan_pass^3`**, **MAE**, **Zero-Target FPR (`y=0, y_hat>0`)**, plus labeled native **MAPE** (noting upstream skips `y=0, y_hat!=0`). |
| **Core 3** | **Nomic AEC-Bench** (`nomic-ai/aec-bench`, `3f50ae8`, Apache-2.0) in `NomicStirrupAgent` (`evals/nomic_aec.py`) | **Stratified-27 verified tasks** (`3 × 9` families from `180` eligible tasks, SHA `95762d6b…`) × **`k=3`** (`81` agent trials, `max_turns=15`, `trial_timeout=240s`, `workers=8`) + `12` clean twins + `9` fresh defects | **Primary (Native):** Mean upstream `tests/test.sh` continuous reward in `[0.0, 1.0]` (`macro` & `pop_weighted`). **Binary pass:** strict **`reward == 1.0`**; **`pass^3`** = `reward == 1.0` in all 3 repeats. **Diagnostics:** `schema_valid_reward` + 7-category Stirrup tool-call taxonomy. |
| **Held-Out 4** | **FloorplanQA-Fresh** (procedural answer-free generator, MIT, seed `2026-11-29`, SHA `2b9163b2…`) | **80 newly synthesized unseen rooms** (`10 × 8` geometry families), paired **`Image-Only`** vs. **`Structured-JSON`** (`k=3` on 40 rooms, `k=1` on remaining 40 → `320` total attempts) | **Primary:** Unit-appropriate tolerances adapted from `arXiv:2507.07644v4` with zero-target floors: **`max(2% rel, 0.05 m)`** (lengths), **`max(2% rel, 1.0°)`** (angles), **`max(5% rel, 0.05 m²)`** (areas), exact `bool` (`placement`), exact set (`obstruction`), and **valid collision-free path + ≤0.6 m Fréchet distance** (`shortest_path`). Reports **`Acc_heldout_img`** & **Modality Gap (`Score_JSON − Score_Image`)**. |

### 3.2 Audited Upstream Benchmark Bugs & Disclosed Fixes
1. **`ArchSIBench`:** Fix upstream `eval.py:104–112` bug that crushed single-image floorplans to `256px` (preserve `max_long_side=1024`) and normalize typo `"sub_task_tye"` on `q1490`.
2. **`AECV-Bench UC1`:** Load directly from `1 - Full Datasets/<folder>/` (bypassing 120 broken symlinks in `all-images/`); read `metadata.json` with `utf-8-sig` (17 BOM-prefixed files); detect MIME type via magic bytes (3 WebP files named `.jpg`); cap image long side uniformly at `max_long_side=1536` so `3840px` CAD scans fit cleanly inside every VLM's vision encoder cache while preserving sharp door arcs and room labels. On `Muse-Glimmer-30B`, vLLM `0.34.1rc1`'s `muse_glimmer` reasoning parser omits `reasoning_start_str`/`reasoning_end_str`, which silently disables xgrammar `response_format` enforcement; `Muse-Glimmer-30B` is therefore evaluated with `--no-structured-output` (embedding the exact `PlanElements` JSON schema in the prompt text while keeping the exact same strict `Door`/`Window`/`Space`/`Bedroom`/`Toilet` parser, with zero alias rescue).
3. **`Nomic AEC-Bench`:** Run inside **`NomicStirrupAgent` (`evals/nomic_aec.py`)**, a self-contained **pinned `Stirrup`-protocol constant agent harness** mirroring `ArtificialAnalysis/Stirrup`'s 3-tool (`code_exec`, `view_image`, `finish`) and 70%-compaction contract with hardened fail-closed sandbox isolation. Exclude the **16/24 upstream `cross-reference-tracing` tasks** whose verifier tests `matches >= 2` on a 1-element `keywords` list (`11/24` have 0.0 max possible reward); draw our 3 `cross-reference-tracing` tasks strictly from the 8 verified gradable tasks; symlink `/workspace/sheet.pdf -> <task-name>.pdf` on `detail-technical-review`; pre-create `/logs/verifier`; isolate `gt.json` and `tests/test.sh` inside root-owned `0700` driver directories while agent commands run inside `unshare --net --pid --fork --kill-child setpriv --reuid=65534` with per-trial deadline enforcement and process-group SIGKILL cleanup.
4. **`FloorplanQA-Fresh` (Answer-Free Provenance):** Procedural rectilinear room-layout generator (novel polygons + non-overlapping furniture/doors/windows from seed `2026-11-29`, verified against overlap/boundary invariants) rendered strictly with clean answer-free `1024×1024` metric-grid rendering.

---

## 4. Robustness, Overfitting & Anti-Benchmaxing Audit

We separate **empirical robustness & generalization checks** from overclaimed "contamination proofs":

1. **Check A — Item-Validated Invariance Probes (`Δ_inv`):**
   - **`ArchSIBench` Option-Order Permutation (51 items, 3/subtask across all 17 subtasks):** Permutes A/B/C/D option assignments for both text-option subtasks (13 subtasks) and image-option subtasks (4 subtasks: shuffles the 2×2 quadrant layout A/B/C/D of option images) — 100% mathematically invariant across all 17 subtasks. Reports **Option-Permutation Flip Rate (%)** and **Position-Prior Bias** conditioned on ground truth.
   - **`ArchSIBench` Direction-Free Geometric Rotation (27 items, up to 3/subtask):** Applies 90° rotation strictly to single-image items verified per-item to contain zero directional, vertical, or handedness language (`left|right|north|south|east|west|top|bottom|above|below|upper|lower|front|back|behind|ahead|up|down|clockwise|counterclockwise|vertical|horizontal`) across stem, options, and annotations (filtering out items such as `q0237`, `q0372`, and `q0800`).
   - **`AECV-Bench UC1` Orientation & Contrast Robustness (60 probes: 20 `rot90`, 20 `flip180`, 20 `style_inv`):** Door/window/space/bedroom/toilet counts are geometrically invariant; explicitly framed as **orientation & OCR robustness**, reporting **Accuracy Drop** and **Count Flip Rate (%)**.
2. **Check B — Fresh Unseen Procedural Rooms (`FloorplanQA-Fresh`):** Guaranteed post-cutoff synthetic rooms; reports **Held-Out Spatial Score (`Image-Only`)**, **Rank Correlation vs. Public `ArchSIBench`**, and **JSON-vs-Image Modality Gap**.
3. **Check C — Clean-vs-Broken Specificity & Fresh Defects (`Nomic AEC-Bench`):**
   - **12 Verified Clean-Sheet Twins** measuring **Clean-Sheet False-Positive Rate (`FPR_clean`)** with **exact 95% Wilson score confidence intervals** computed strictly over `valid_clean_trials` (separating `invalid_trials` where the agent emitted no `output.jsonl` from genuine false positives).
   - **9 Newly Injected Held-Out Defects** (programmatically edited callouts/notes verified on both PDF text layer and rendered PNG, with ground truth isolated outside agent access) comparing **Fresh-Defect Recall** vs. **Original Nomic Recall**.
4. **Check D — Stochastic Repeat Stability (`pass@3 − pass^3`):** Measured across `k=3` independent-seed runs (`seeds {101, 202, 303}` at creator-recommended sampling settings).

---

## 5. Statistical Uncertainty, Reasoning-Markup Normalization & Studio Budget Inversion

- **Paired Stratified Cluster Bootstrap CIs:** Headline 95% CIs on each benchmark, the composite AEC Open Intelligence Index, and pairwise differences use **10,000 paired stratified item/document-cluster bootstrap resamples** over the frozen item set. Repeat-to-repeat stochastic SD across `k=3` seeds is reported separately as a repeatability diagnostic.
- **Quantization Parity Check (AA Endpoint Accuracy Index Method):** Compares `Qwen3.8-27B` BF16 vs. `Qwen3.8-27B-FP8` on identical frozen items using paired bootstrap difference CIs.
- **Reasoning-Markup Normalization (Liquid AI Pipette `scoring.md §7`):** Deterministic pre-extraction stripping covering `<think>…</think>`, `<|content_thinking|>…<|end_message|>` & `<|content_text|>` (Inkling 2), `<|channel>thought…<channel|>` (Gemma 4), `◁think▷…◁/think▷` (Kimi-VL), `<|begin_of_box|>…<|end_of_box|>` (GLM-4.6V), and `[THINK]…[/THINK]` (Ministral 3). Reports raw score, `Context Overruns (%)`, and Pipette strict `_blanked_truncated` score.
- **Interactive Studio Latency Budget Inversion (`60s` Single-Turn / `5m` Agentic):** Evaluates every single-turn item against a 60-second single-stream workstation budget using each model's measured `c=1` Layer A `TTFT` and `decode_tps` ($t_{\text{studio}} = \text{TTFT}_{1\text{-sheet}} + \text{completion\_tokens} / \text{decode\_tps}_{c=1} \le 60\text{s}$) and every Nomic agent trial against a 300-second budget, separating uncapped offline reasoning ceilings from real-time studio usability.

---

## 6. Three-Layer vLLM Inference, Power & Self-Hosted Cost Model

### 6.1 Execution Reference (Implementation Detail)
All measurements run on **1× NVIDIA A100 80GB PCIe (`Standard_NC24ads_A100_v4`, `SM 8.0`, 24 vCPU, 220 GiB RAM, local NVMe)** orchestrated via Kubernetes (`vLLM`, pinned digest). Every performance, power, and cost figure is normalized strictly per **1× A100 80GB GPU**.

### 6.2 Three-Layer vLLM Performance Suite
1. **Layer A — Single-Stream Multimodal Payloads (AA Performance v3.0):** `c=1`, `3` warm requests/shape (`1` warmup, `cache_salt` isolated): 1-sheet (`~2K` in + 1 PNG → up to `512` out, natural EOS), 5-sheet (`~16K` in + 5 PNGs → up to `512` out), 15-sheet (`~48K` in + 15 PNGs → up to `512` out, skipped cleanly on `<64K` reduced-context models and failing with context-length HTTP 400 when 15 encoded images plus text exceed `65,536` tokens). Metrics: **TTFT**, **TTFA (incl. reasoning)**, **Full-Duration Output TPS**, **Decode TPS**, **E2E Time**.
2. **Layer B — Stepped Concurrency Load Test (AA-SLT):** `25s` steady-state phases (`8s` ramp) at `c ∈ {1, 2, 4, 8, 16, 32}` (`4K` multimodal input, `512` forced output tokens, `ignore_eos: true`, unique `cache_salt`). Logs aggregate **System Output TPS**, median/P25 per-request TPS, **P95 TTFT**, error rate, and **`1 Hz` `nvidia-smi` GPU power (W)** (auto-falling back from `power.draw.average` `[N/A]` to live `power.draw` Watts on A100 driver `580+`).
3. **Layer C — Multi-Turn AEC Agent Trajectory Replay (`aa-agentperf-local`):** Replays `1` wave of `c ∈ {1, 2, 4}` concurrent multi-turn `Nomic AEC-Bench` trajectories (or 6-turn synthetic AEC trajectories for models failing `Q5a` tool calling) using pure zero-in-loop-parsing SSE (`direct-sse-no-retry-v1`), `ignore_eos: true`, and live GPU power telemetry. SLO tiers: *Interactive Studio* (`P25 ≥ 30 tok/s, P95 TTFT ≤ 5s`) and *Batch Review* (`P25 ≥ 10 tok/s, P95 TTFT ≤ 15s`), normalized per GPU, per `$/hr`, and **per kW** measured GPU power.

### 6.3 Shared-GPU Replay Cost Formulas (Azure `centralus`, Snapshot `2026-11-29`)
Compute prices pinned to `infra/azure-centralus-pricing-2026-11-29.json` (`Standard_NC24ads_A100_v4`, Linux, `centralus`):
- **On-Demand PAYG (Headline):** `$4.150 / hr` · **1-Yr SP:** `$3.454 / hr` · **1-Yr RI:** `$2.713 / hr` · **3-Yr SP:** `$2.560 / hr` · **3-Yr RI:** `$1.540 / hr` · **Spot:** `$0.843 / hr`.

1. **Replay-Estimated Paid GPU-Seconds per Multi-Turn Task** at Layer C operating concurrency $c$ (1 wave of $1\text{–}4$ HTTP-completed replayed trajectories, explicitly dividing elapsed paid wall GPU-seconds across concurrently executing trajectories):
   $$\text{GPU-Sec/Task}(c) = \frac{\text{Elapsed Paid Wall GPU-Seconds of Replay Wave}(c)}{\text{Completed Replay Trajectories in Wave}}$$
2. **Replay-Estimated Self-Hosted Cost per 100 Multi-Turn AEC Tasks** at utilization $u \in \{0.25, 0.50, 0.80\}$ (headline: **$u = 0.50$ at operating SLO concurrency**, utilization applied **once**):
   $$\text{\$/100 Tasks}(c, u) = 100 \times \frac{R_{\text{GPU}}(\$/\text{hr})}{3600 \times u} \times \text{GPU-Sec/Task}(c)$$
3. **Effective Cost per 1M Output Tokens:**
   $$\text{\$/1M OutTok}(c, u) = \frac{R_{\text{GPU}}(\$/\text{hr})}{3600 \times \text{Sustained Aggregate Output TPS}(c) \times u} \times 10^6$$
4. **Compute Proxy (AA Inkling 2 Mini Standard):**
   $$\text{Compute Proxy} = \text{Effective Active Parameters (B)} \times \text{Mean Output Tokens per Task}$$

---

## 7. Auditable Artifact Schema
Every completed model × benchmark run writes an atomic directory with `summary.json` fsynced last (`COMPLETE.json` written only after all 6 stages succeed): `deployment.json`, `measurement.json`, `qualification.json`, `items.jsonl`, `telemetry.jsonl`, `power.json`, and `summary.json`, aggregated and verified within `1e-6` into canonical `results/warehouse.json`.
