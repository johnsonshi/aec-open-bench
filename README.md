# aec-open-bench

An independent, Artificial Analysis–style benchmark suite evaluating **open-weight multimodal models** on **Physical Architecture and AEC (Architecture, Engineering, and Construction)** workflows under an accessible **Single 80GB GPU** hardware budget.

The suite measures five dimensions simultaneously on identical pinned model builds:

1. **Domain Intelligence** across three deterministic public AEC benchmarks (`ArchSIBench`, `AECV-Bench UC1`, and `Nomic AEC-Bench` inside our pinned `Stirrup`-protocol constant agent harness `NomicStirrupAgent` in `evals/nomic_aec.py`, mirroring `ArtificialAnalysis/Stirrup`'s 3-tool [`code_exec`, `view_image`, `finish`] & 70%-compaction contract with hardened sandbox isolation rather than importing the upstream PyPI `stirrup` wheel).
2. **Anti-Benchmaxing & Generalization Integrity** via rotation/flip/permutation invariance probes, clean-vs-broken false-positive checks, and a freshly synthesized zero-contamination floorplan held-out suite.
3. **Multi-Run Reliability** (`pass@1`, `pass@3`, `pass^3`, and 95% Student-t confidence intervals).
4. **Real-World Inference Performance** (`TTFT`, `TTFA`, `Output TPS`, `AA-SLT` concurrency scaling, `aa-agentperf`-style AEC trajectory replay, and live GPU power draw).
5. **Self-Hosted Unit Economics** (`$/100 AEC tasks`, `$/1M output tokens`, and `Compute Proxy` grounded in transparent cloud A100 80GB reference pricing).

## Repository layout

- `PLAN.md` — Full study plan, 9-benchmark code audit, verified open-weight model matrix, anti-benchmaxing design, bespoke SVG/HTML charting system, and 12-hour execution schedule.
- `METHODOLOGY.md` — Normative v1.0 evaluation, perturbation, statistical CI, inference, and self-hosted cost specification.
- `AGENTS.md` — Infrastructure safety guardrails, leak hygiene, and autonomous execution rules.
- `recipes/` — Pinned per-model serving recipes (HF revision SHA, weight checksums, container digest, KV-cache memory geometry, parsers).
- `evals/` — Deterministic runners, perturbation generators, and scorers for all three core benchmarks + held-out stress tests.
- `perf/` — Multimodal latency, stepped concurrency (`AA-SLT`), and AEC agent trajectory replay (`aa-agentperf-local`) harness.
- `infra/` — Implementation-detail execution manifests (Kubernetes GPU pod templates + timestamped cloud pricing snapshots).
- `viz/` & `report/` — Bespoke vector SVG / 2x PNG chart generator, interactive HTML explorer, and flagship benchmark report.

## Setup

```bash
cp .env.example .env
# Populate .env with your local cluster context, registry, and storage parameters.
bash tools/install_hooks.sh
python3 tools/check_leaks.py --worktree
```

All environment-specific identifiers remain strictly inside gitignored `.env`.
