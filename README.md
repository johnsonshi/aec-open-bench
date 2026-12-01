# aec-open-bench

An independent, Artificial Analysis–style benchmark suite evaluating **21 open-weight multimodal model profiles across 13 labs** on **Physical Architecture and AEC (Architecture, Engineering, and Construction)** workflows, standardized strictly on **`vLLM`** under an accessible **Single NVIDIA A100 80GB (`SM 8.0`, `TP=1`)** hardware envelope.

Closed and consumer API platforms are excluded; every accuracy score, robustness drop, latency percentile, concurrency curve, GPU Watt measurement, and self-hosted cost figure is measured on the exact same pinned `vLLM` container digest and Hugging Face commit SHA.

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
- `viz/` & `report/` — Deterministic pure-SVG + headless Chrome 2× Retina PNG charting system (`11` Artificial Analysis–style charts), interactive explorer (`report/index.html`), and flagship report (`report/BLOG.md`).

## Setup & Reproduction

```bash
cp .env.example .env
# Populate .env with your local cluster context, registry, and storage parameters.
bash tools/install_hooks.sh
python3 tools/check_leaks.py --worktree

# Run unit and schema contract tests
python -m unittest discover -s tests -p "test_*.py"

# Reconcile results/ into canonical warehouse.json and regenerate all 11 charts + HTML
python -m viz.warehouse --results-dir results --verify-reconciliation
python -m viz.charts --warehouse results/warehouse.json --out-dir report/charts
python -m viz.render_png --in-dir report/charts --out-dir report/charts --scale 2
python -m viz.build_interactive --warehouse results/warehouse.json --out report/index.html
```

All environment-specific identifiers remain strictly inside gitignored `.env`.
