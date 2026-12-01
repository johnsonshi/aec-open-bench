# aec-open-bench

An independent, Artificial Analysis-style benchmark suite and dataset evaluating **21 open-weight multimodal model profiles across 13 labs** on **Physical Architecture and AEC (Architecture, Engineering, and Construction)** workflows, standardized strictly on **`vLLM`** under an accessible **Single NVIDIA A100 80GB (`SM 8.0`, `TP=1`)** hardware envelope.

Closed and consumer API platforms are excluded. Every accuracy score, invariance drop, repeatability rate (`pass^3`), token count, latency percentile, concurrency curve, GPU Watt measurement, and self-hosted cost figure comes from the exact same pinned `vLLM` container digest (`v0.34.1rc1.dev319+g70b67cf80`) and Hugging Face commit SHA.

- **Live site (Article homepage):** [https://johnsonshi.com/aec-open-bench/](https://johnsonshi.com/aec-open-bench/)
- **Read the high-level AEC article (non-technical audience):** [`report/ARTICLE.md`](report/ARTICLE.md)
- **Open the interactive explorer (zero CDN, offline HTML):** [`report/index.html`](report/index.html) ([live](https://johnsonshi.com/aec-open-bench/explorer.html))
- **Read the in-depth technical report:** [`report/TECHNICAL_REPORT.md`](report/TECHNICAL_REPORT.md) ([live](https://johnsonshi.com/aec-open-bench/technical-report.html))
- **Read the normative v1.0 methodology:** [`METHODOLOGY.md`](METHODOLOGY.md) ([live](https://johnsonshi.com/aec-open-bench/methodology.html))
- **Inspect reconciled unrounded data:** [`results/warehouse.json`](results/warehouse.json)

![AEC Open Intelligence Index vs Self-Hosted Cost Pareto Frontier](report/charts/01_hero_pareto_cost.png)

## Headline Results (18 Qualified Models + 3 Documented Infeasible on 1x A100 80GB)

All scores below are reconciled within `1e-6` from `results/warehouse.json`. Self-hosted costs are Layer C trajectory-replay estimates using Azure `centralus` `Standard_NC24ads_A100_v4` On-Demand PAYG (`$4.15/hr`) at `50%` utilization and operating SLO concurrency (`3-Yr RI $1.54/hr` cuts every cost by `62.9%`).

| Rank | Model | Lab | Arch & Params | AEC Index (Macro ± 95% CI) | ArchSIBench | AECV UC1 | Nomic AEC | FloorplanQA-Fresh (Img / JSON) | 60s/5m Studio Score | PAYG $/100 Replay Tasks | Peak TPS |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Gemma 4 31B** | Google | Dense 31.3B BF16 | **40.4 ± 3.2** | 70.3 | 48.3 | 2.5 | 75.0 / 85.0 | 18.6 | $9.33 | 76.5 |
| 2 | **Muse-Glimmer-30B**† | Meta | Dense 29.8B BF16 | **40.0 ± 2.5** | **71.6** | **48.4**† | 0.0 | 61.7 / 75.0 | 16.0 | $8.40 | 255.4 |
| 3 | **Step3-VL-10B** | StepFun | Dense 10.2B BF16 | **35.3 ± 3.1** | 63.1 | 37.8 | 4.9 | 23.3 / 56.2 | 22.1 | $4.38 | 589.6 |
| 4 | **Gemma 4 26B-A4B** | Google | Sparse MoE 25.8B/4B | **34.9 ± 3.2** | 64.7 | 36.3 | 3.7 | 56.2 / 72.1 | 27.1 | $9.07 | 590.8 |
| 5 | **Qwen3.6-35B (Fast)** | Alibaba Qwen | FP8 MoE 35.9B/3B | **34.5 ± 2.8** | 58.8 | 41.1 | 3.7 | 41.7 / 67.9 | **34.5** | **$2.21** | 878.7 |
| 6 | **Qwen3.8-27B (Fast)** | Alibaba Qwen | Dense 27.8B BF16 | **34.0 ± 2.9** | 56.9 | 42.6 | 2.5 | 48.3 / 71.2 | 33.0 | $7.92 | 237.1 |
| 7 | **GLM-4.6V AWQ** | Z.ai GLM | W4A16 MoE 107.7B/12B | **32.1 ± 3.0** | 59.5 | 36.8 | 0.0 | 37.5 / 74.6 | 31.9 | $7.09 | 214.1 |
| 8 | **Llama 4 Scout** | Meta | W4A16 MoE 109.4B/17B | **31.9 ± 3.1** | 55.2 | 40.4 | 0.0* | 15.8 / 50.0 | 31.9 | $2.39 | 160.8 |
| 9 | **GLM-4.6V-Flash** | Z.ai GLM | Dense 10.3B BF16 | **31.4 ± 2.9** | 54.2 | 37.3 | 2.5 | 27.9 / 63.7 | 31.3 | $5.08 | 698.6 |
| 10 | **Qwen3.8-27B (Thk)** | Alibaba Qwen | Dense 27.8B BF16 | **30.6 ± 3.5** | 59.8 | 27.1 | 4.9 | 72.9 / 68.8 | 8.4 | $7.14 | 209.2 |
| 11 | **Ministral-3-14B** | Mistral | Dense 14.0B BF16 | **30.3 ± 3.1** | 50.3 | 32.2 | **8.4** | 22.9 / 59.2 | 30.3 | $4.91 | 324.7 |
| 12 | **Qwen3.8-27B FP8** | Alibaba Qwen | Dense 27.8B FP8 | **29.8 ± 3.1** | 59.8 | 27.0 | 2.5 | **77.1** / 66.2 | 11.0 | $10.16 | 193.8 |
| 13 | **MiMo-v2.6-9B** | Xiaomi MiMo | Dense 9.4B BF16 | **27.3 ± 2.6** | 45.4 | 32.3 | 4.0 | 19.6 / 50.4 | 25.0 | $3.53 | 766.0 |
| 14 | **Qwen3.6-35B (Thk)** | Alibaba Qwen | FP8 MoE 35.9B/3B | **26.9 ± 3.5** | 58.2 | 15.1 | 7.4 | 54.6 / 56.7 | 23.6 | $3.33 | 874.5 |
| 15 | **Inkling-2-Mini** | Thinking Machines | Looped MoE 26.4B/5.4B | **26.0 ± 3.0** | 63.7 | 13.2 | 1.1 | 58.8 / 71.2 | 20.1 | $4.35 | 574.4 |
| 16 | **Qwen3.5-9B** | Alibaba Qwen | Dense 9.7B BF16 | **25.7 ± 2.9** | 59.5 | 12.7 | 4.9 | 38.7 / 38.3 | 17.6 | $3.36 | 765.7 |
| 17 | **InternVL3.5-30B** | Shanghai AI Lab | Sparse MoE 30.8B/3.6B | **25.1 ± 2.3** | 46.4 | 29.0 | 0.0* | 19.6 / 50.8 | 25.1 | $1.59 | 483.8 |
| 18 | **Kimi-VL-A3B** | Moonshot Kimi | Sparse MoE 16.4B/2.8B | **18.8 ± 2.2** | 47.4 | 8.9 | 0.0* | 29.6 / 62.5 | 18.8 | **$1.06** | **978.7** |

*\*`Llama 4 Scout`, `InternVL3.5-30B`, and `Kimi-VL-A3B` failed `Q5a` native tool calling, are scored `0.0` (`tool_calling_unsupported`) on agentic Nomic AEC-Bench, and use 6-turn synthetic AEC trajectories for Layer C replay cost estimates. †`Muse-Glimmer-30B` ran `AECV-Bench UC1` with `--no-structured-output` (explicit `PlanElements` JSON schema in the prompt text, strict singular-key scoring) because `vLLM 0.34.1rc1`'s `muse_glimmer` reasoning parser omits `reasoning_end_str` and silently disables xgrammar `response_format` enforcement. Three additional pinned profiles are transparently recorded in `results/infeasible/` on this A100 SM 8.0 vLLM image: `MiniCPM-V-4.7-35B-A3B-FP8` (35.2B, vLLM `minicpmv4_6.py:1716` device mismatch), `ERNIE-4.5-VL-28B-A3B-Thinking` (29.7B, missing `decord`), and `DeepSeek-VL2` (27.5B, native `4096` context below the `32768` minimum).*

### Key Takeaways

- **Two-headed single-A100 frontier:** `Gemma 4 31B` (`40.4`) and `Muse-Glimmer-30B` (`40.0` macro, `40.1` pop-weighted) statistically tie for #1 uncapped architectural intelligence, with `Muse-Glimmer-30B` taking #1 on both single-turn visual pillars (`71.6%` ArchSIBench, `48.4%` AECV-Bench). Under a real-time 60-second workstation budget, both dense 30B giants drop by more than 21 points while **`Qwen3.6-35B (Fast)`** inverts to #1 (`34.5` studio score at `$2.21 / 100 tasks` PAYG, `$0.82` 3-Yr RI, and `2,949 TPS/kW`).
- **The Overthinking Trap on floorplan counting:** Turning thinking *off* on identical Qwen weights boosts `AECV-Bench UC1` by `+26.0 pp` on `Qwen3.6-35B` (`15.1%` to `41.1%`) and `+15.5 pp` on `Qwen3.8-27B` (`27.1%` to `42.6%`) by eliminating `48%` to `71%` mid-thought truncations. Turning thinking *on* pays off heavily on zero-contamination metric geometry (`FloorplanQA-Fresh` Image-Only: `+24.6 pp` on `Qwen3.8-27B`, `+12.9 pp` on `Qwen3.6-35B`) and multi-turn PDF review (`2.0x` on `Nomic`).
- **Strong aggregate generalization with sharp per-model traps:** Public `ArchSIBench` correlates strongly with freshly generated zero-contamination `FloorplanQA-Fresh (Image-Only)` (`Spearman rho = 0.764`, `p = 0.00022`). However, compact models like `Step3-VL-10B` (`63.1%` public ArchSI vs `23.3%` fresh unseen images, `+32.9 pt` JSON-to-Image modality gap) expose a wide visual-to-symbolic bottleneck that `Gemma 4 31B` (`75.0%` fresh image) and `Qwen3.8-27B FP8` (`77.1%` fresh image) avoid.
- **Agentic PDF plan review remains wide open (`0.0%` to `8.4%`):** `Ministral-3-14B` (`8.4%`) and `Qwen3.6-35B (Thk)` (`7.4%`) lead `Nomic AEC-Bench` because dense 30B models hit the `240s` trial clock (`63–72/81` timeouts) while `GLM-4.6V` models spiral into 776–850 tool-call loops per trial.

## Chart Gallery (`report/charts/`)

All 11 charts are generated as pure vector SVGs and rendered to 2x Retina PNGs (`2400px` wide) via headless Chrome (zero default Matplotlib):

1. [`01_hero_pareto_cost.png`](report/charts/01_hero_pareto_cost.png) (AEC Index vs. Self-Hosted Cost per 100 Tasks)
2. [`02_hero_pareto_speed.png`](report/charts/02_hero_pareto_speed.png) (AEC Index vs. End-to-End Task Time)
3. [`03_leaderboard_pillars.png`](report/charts/03_leaderboard_pillars.png) (Composite & 3-Pillar Leaderboard + Infeasible Table)
4. [`04_anti_benchmaxing_audit.png`](report/charts/04_anti_benchmaxing_audit.png) (Public vs. Perturbed vs. Fresh Held-Out + Clean-Sheet FPR + Flip Rate)
5. [`05_consistency_pass_pow3.png`](report/charts/05_consistency_pass_pow3.png) (Multi-Run Consistency `3/3`..`0/3` & `pass^3`)
6. [`06_budget_overrun_inversion.png`](report/charts/06_budget_overrun_inversion.png) (60s/5m Interactive Studio Budget Inversion & Pipette Truncation)
7. [`07_latency_speed_dashboard.png`](report/charts/07_latency_speed_dashboard.png) (Layer A `TTFT`, `TTFA`, Decode TPS, Output TPS across 1/5/15 Sheets)
8. [`08_concurrency_power_pareto.png`](report/charts/08_concurrency_power_pareto.png) (vLLM Concurrency Scaling `c=1..32` & Measured `TPS/kW` GPU Power)
9. [`09_compute_proxy_tokens.png`](report/charts/09_compute_proxy_tokens.png) (Compute Proxy Efficiency & Per-Task Token Economy)
10. [`10_cost_utilization_curves.png`](report/charts/10_cost_utilization_curves.png) (Self-Hosted Utilization x Commitment Tier Cost Sensitivity)
11. [`11_diagnostic_panels.png`](report/charts/11_diagnostic_panels.png) (5-Dimension Spatial Heatmap, `NomicStirrupAgent` Tool Anatomy & FloorplanQA Modality Gap)

## What the suite measures

1. **Domain Intelligence (`AEC Open Intelligence Index`, 0–100):** Equal-weighted composite across three deterministic public AEC benchmarks (`k=3` repeats each, `10,000`-resample paired stratified cluster bootstrap 95% CIs):
   - **Core 1 — `ArchSIBench` (`Stratified-102` × `k=3`):** Spatial reasoning across all 17 architectural subtasks (2D floorplans, spatial scale, route planning, 3D transformations).
   - **Core 2 — `AECV-Bench UC1` (`Stratified-60` × `k=3`):** Real-world multilingual floorplan object counting (`Door`, `Window`, `Space`, `Bedroom`, `Toilet`, capped uniformly at `1536px`).
   - **Core 3 — `Nomic AEC-Bench` (`Stratified-27` × `k=3`):** Multi-turn PDF construction-drawing defect review inside `NomicStirrupAgent` (`evals/nomic_aec.py`), a self-contained pinned `Stirrup`-protocol 3-tool (`code_exec`, `view_image`, `finish`) sandboxed agent harness with `unshare` network/PID isolation and root-isolated verifier staging.
2. **Robustness & Anti-Benchmaxing Audit:** Option-order permutation across text and 2×2 image-option subtasks (`51` items), direction-free 90° rotation (`27` items), floorplan orientation/contrast probes (`60` items), clean-sheet false-positive traps (`12` verified clean twins with 95% Wilson CIs), newly injected blueprint defects (`9` PyMuPDF edits), and **`FloorplanQA-Fresh`** (`80` newly synthesized answer-free unseen rooms paired across `Image-Only` vs. `Structured-JSON` to measure the visual-to-symbolic modality gap).
3. **Multi-Run Consistency & Studio Budget Inversion:** `pass@1`, `pass@3`, `pass^3`, repeat histograms (`3/3`..`0/3`), Liquid AI Pipette `_blanked_truncated` scoring, and **60s single-turn / 5m agentic interactive studio latency budget inversion**.
4. **3-Layer vLLM Inference & GPU Power:** Layer A single-stream multimodal payloads (`1`/`5`/`15` sheets: `TTFT`, `TTFA`, `Decode TPS`, `Output TPS`), Layer B stepped concurrency (`AA-SLT`, `c=1..32`), Layer C recorded AEC trajectory replay (`aa-agentperf`), and live `1 Hz` `nvidia-smi` power draw (Watts & `TPS/kW`).
5. **Self-Hosted Unit Economics:** Paid shared-GPU seconds per completed AEC task, `$/100 AEC tasks`, `$/1M output tokens`, and `Compute Proxy` (`Eff. Active Params × Mean OutTok/Task`) grounded in Azure `centralus` `Standard_NC24ads_A100_v4` reference pricing across PAYG, 1-Yr RI, 3-Yr RI, Spot, and 25%–80% utilization.

## Repository layout

- `PLAN.md` — Model roster (21 pinned profiles + disqualified multi-GPU models), benchmark audit, and execution phases.
- `METHODOLOGY.md` — Normative v1.0 specification covering SM 8.0 vLLM policy, frozen manifests, upstream bug fixes, anti-benchmaxing probes, cluster bootstrap stats, 3-layer perf, and cost formulas.
- `AGENTS.md` — Infrastructure safety guardrails, sandbox isolation, and zero-leak rules.
- `recipes/` — 21 pinned per-model vLLM serving recipes (`recipes/<profile_id>.yaml`), catalog, queues, and validator (`recipes/loader.py`).
- `evals/` — Deterministic runners, perturbation/counterfactual generators, Pipette markup normalizer, cluster bootstrap stats, and multi-wave orchestrator.
- `perf/` — Live `Q1`–`Q5b` qualification probes, zero-in-loop-parsing SSE client, `1 Hz` `nvidia-smi` power telemetry, and 3-layer perf suite.
- `infra/` — Parameterized Kubernetes GPU pod templates, ACR/Blob setup scripts, and pinned Azure `centralus` pricing snapshot (`infra/azure-centralus-pricing-2026-11-29.json`).
- `results/` — Completed auditable run artifacts (`deployment.json`, `qualification.json`, `items.jsonl`, `summary.json`, `COMPLETE.json`, `infeasible/`) and canonical reconciled `results/warehouse.json`.
- `viz/` & `report/` — Deterministic pure-SVG + headless Chrome 2× Retina PNG charting system (`7` accessible article charts in `report/article_charts/` with official lab logos + `11` deep technical charts in `report/charts/`), interactive explorer (`report/index.html`), accessible AEC article (`report/ARTICLE.md`), and in-depth technical report (`report/TECHNICAL_REPORT.md`).

## Setup & Reproduction

```bash
cp .env.example .env
# Populate .env with your local cluster context, registry, and storage parameters.
bash tools/install_hooks.sh
python3 tools/check_leaks.py --worktree

# Run unit and schema contract tests
python -m unittest discover -s tests -p "test_*.py"

# Reconcile results/ into canonical warehouse.json and regenerate all charts + HTML
python -m viz.warehouse --results-dir results --verify-reconciliation
python -m viz.charts --warehouse results/warehouse.json --out-dir report/charts
python -m viz.render_png --in-dir report/charts --out-dir report/charts --scale 2
python -m viz.article_charts --warehouse results/warehouse.json --out-dir report/article_charts
python -m viz.render_png --in-dir report/article_charts --out-dir report/article_charts --scale 2
python -m viz.build_interactive --warehouse results/warehouse.json --out report/index.html
```

All environment-specific identifiers remain strictly inside gitignored `.env`.
