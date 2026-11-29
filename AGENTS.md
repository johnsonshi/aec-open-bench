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

Every `Stirrup` `code_exec` command runs under enforced isolation:
1. Eval runner pods set `automountServiceAccountToken: false` and run agent subprocesses as an unprivileged non-root UID/GID with stripped environment (no cloud tokens, no kubeconfig, no proxy vars).
2. Ground-truth files (`gt.json`, `tests/test.sh`) live strictly outside the agent workspace directory (in a root/driver-only path); the verifier runs in a separate clean post-run phase after the agent exits.
3. Task input PDFs are mounted/copied read-only (`0444`), per-command `rlimit` CPU/memory/file-size caps and wall-clock timeouts (`60s` per shell call, `600s` per trial) are enforced, and agent subprocesses run without outbound internet access (`unshare --net` / isolated network namespace or network policy).

## 3. Benchmarking & Anti-Benchmaxing Integrity Rules

1. **Strictly `vLLM` + Open-Weight Self-Hosted Only:** Standardize 100% on `vLLM` (no SGLang, no llama.cpp) and self-hosted open-weight models under the Single-A100 80GiB envelope. Do not compare against closed/consumer API platforms (Claude, OpenAI/GPT/ChatGPT, Gemini, or serverless API aggregators).
2. **Same build for intelligence, held-out audit, and inference:** Accuracy, perturbation invariance, token counts, TTFT/TTFA/TPS, concurrency curves, and GPU power MUST come from the exact same pinned recipe (`recipes/<model>/single-a100-80gb/<profile>.yaml`).
3. **No silent rescue parsers:** Native vLLM tool-call parsing and chat templates run verbatim. Failures (`Q1`–`Q5`, malformed tool JSON, OOMs, truncations) are recorded transparently.
4. **Constant agent harness:** Every model on `Nomic AEC-Bench` runs inside the exact same `ArtificialAnalysis/Stirrup` loop, container tooling, system prompt, and turn/time caps.
5. **Zero-leak fresh held-out integrity:** Generate fresh synthetic `FloorplanQA` layouts strictly via an **answer-free renderer** (never diagnostic debug plots) from a frozen seed (`2026-11-29`) with SHA-256 manifest written before evaluating any model.
6. **Pilot-first budgeting & overnight circuit breakers:**
   - Pilot 1 fast MoE (`Inkling-2-Mini`) + 1 dense 27B (`Qwen3.8-27B`) first to measure empirical GPU-minutes per benchmark before locking the full Wave 1/Wave 2 overnight run queue.
   - Startup timeout: 20 minutes per model (excluding first-time HF weight download to `/mnt/nvme`).
   - If a model fails `Q1`–`Q4` or hits 3 consecutive OOMs/server crashes, write full diagnostics to `results/infeasible/` and advance to the next queued model.
   - Write `deployment.json`, `measurement.json`, and `qualification.json` before inference; stream per-item JSONL incrementally; fsync `summary.json` last; sync completed runs to Blob Storage immediately after each model completes.
   - Reconcile all unrounded JSON aggregates before rendering any SVG/PNG chart or prose table.
