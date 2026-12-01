# Execution Guardrails & Benchmarking Rules

These rules govern every autonomous and human-assisted run in `aec-open-bench`.

## 1. Infrastructure Safety Guardrails (Hard Rules)

1. **Cluster and node pools are untouchable:** NEVER delete, stop, deallocate, or `az aks` scale-in the existing GPU cluster or its node pools—even on crashes, OOMs, or quota errors.
2. **Kubernetes data-plane scope only:** Only create, update, or delete our own labeled workload objects (`pods`, `jobs`, `deployments`, `services`, `configmaps`, and our own labeled `imagePullSecrets`) inside `${BENCH_NAMESPACE}` (`default`) with label `app.kubernetes.io/part-of=aec-open-bench`. Never touch `kube-system`, `gatekeeper-system`, or unrelated secrets.
3. **Supporting cloud resources in separate subscription:** Create all new supporting Azure resources (Premium ACR, Blob Storage for datasets/results) exclusively in `${BENCH_AZ_SUBSCRIPTION}` in `${BENCH_CLOUD_REGION}`. Never create supporting resources in the cluster's subscription.
4. **Registry authentication:** Always authenticate cluster image pulls to the Premium ACR strictly via a pull-only **ACR scope map + token** stored in Kubernetes secret `${BENCH_PULL_SECRET}` (never ACR admin credentials).
5. **macOS Token Protection constraint:** Never run Microsoft Graph-dependent `az ad ...` commands or `az role assignment list` name resolution on macOS. Use object IDs and `--fill-principal-name false` if ever needed.
6. **Zero-leak repository hygiene:** Never commit real cluster names, resource groups, subscription names/IDs, ACR names, VMSS node hostnames, local user paths, MS aliases, credentials, or verbatim personal chat prompts into tracked files or git history. Install and keep `tools/check_leaks.py` pre-commit/pre-push hooks active, run `tests/test_check_leaks.py`, and always commit with a `@users.noreply.github.com` email.

## 2. Sandbox Isolation for Agentic Runs (`Nomic AEC-Bench`)

Every `NomicStirrupAgent` `code_exec` command (`evals/nomic_aec.py`) runs under enforced fail-closed isolation:
1. Eval runner pods set `automountServiceAccountToken: false` and run agent subprocesses inside `unshare --net --pid --fork --kill-child setpriv --reuid=65534 --regid=65534 --clear-groups` with a stripped environment (no cloud tokens, no kubeconfig, no proxy vars; only the read-only Python venv `bin/` directory added to `PATH` for `pymupdf`/`PIL`).
2. Ground-truth files (`gt.json`, `tests/test.sh`) live strictly outside the agent workspace directory in a root-owned `0700` driver path; `/workspace/output.jsonl` is copied to a separate verifier staging directory and graded in a clean post-agent phase after the agent exits.
3. Task input PDFs are copied read-only (`0444`), per-command `rlimit` CPU/memory/file-size caps and strict timeouts (`60s` per shell call, `240s` per trial, `15` max turns, enforced inside multi-tool-call loops with process-group `SIGKILL` cleanup) are applied, and outbound network access is blocked inside the isolated network namespace.

## 3. Benchmarking & Anti-Benchmaxing Integrity Rules

1. **Strictly `vLLM` + Open-Weight Self-Hosted Only:** Standardize 100% on `vLLM` (no SGLang, no llama.cpp) and self-hosted open-weight models under the Single-A100 80GiB envelope. Do not compare against closed/consumer API platforms (Claude, OpenAI/GPT/ChatGPT, Gemini, or serverless API aggregators).
2. **Same build for intelligence, held-out audit, and inference:** Accuracy, perturbation invariance, token counts, TTFT/TTFA/TPS, concurrency curves, and GPU power MUST come from the exact same pinned recipe (`recipes/<profile_id>.yaml`).
3. **No silent rescue parsers:** Native vLLM tool-call parsing and chat templates run verbatim. Failures (`Q1`–`Q5`, malformed tool JSON, OOMs, truncations, parser/grammar limitations) are recorded transparently.
4. **Constant agent harness:** Every model on `Nomic AEC-Bench` runs inside the exact same `NomicStirrupAgent` (`evals/nomic_aec.py`) 3-tool (`code_exec`, `view_image`, `finish`) loop, container tooling, system prompt, and turn/time caps.
5. **Zero-leak fresh held-out integrity:** Fresh synthetic `FloorplanQA-Fresh` layouts are generated strictly via an **answer-free renderer** from frozen seed `2026-11-29` with SHA-256 manifest verified before evaluating any model.
6. **Orchestration & circuit breakers:**
   - Startup timeout: 20 minutes per model (excluding first-time HF weight download to `/mnt/nvme`).
   - If a model fails startup, `Q1`–`Q4`, or hits 3 consecutive OOMs/server crashes, write full diagnostics to `results/infeasible/<profile_id>/infeasible.json` and advance to the next queued model.
   - Write `deployment.json`, `measurement.json`, and `qualification.json` before inference; stream per-item JSONL incrementally; fsync `summary.json` last; write `COMPLETE.json` only after all 6 stages succeed.
   - Reconcile all unrounded JSON aggregates via `python -m viz.warehouse --results-dir results --verify-reconciliation` before rendering any SVG/PNG chart or prose table.
