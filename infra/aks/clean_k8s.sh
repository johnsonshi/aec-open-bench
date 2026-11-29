#!/usr/bin/env bash
# Clean ONLY objects labeled app.kubernetes.io/part-of=aec-open-bench in ${BENCH_NAMESPACE}.
#
# Guardrails (AGENTS.md):
#   - NEVER touches cluster, node pools, kube-system, gatekeeper-system, or unrelated workloads.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/.env}"

INCLUDE_SECRET=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --include-secret)
      INCLUDE_SECRET=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--include-secret]"
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "error: env file not found at ${ENV_FILE}; copy .env.example to .env first." >&2
  exit 1
fi

set -a
# shellcheck source=/dev/null
source "${ENV_FILE}"
set +a

if [[ -z "${BENCH_KUBE_CONTEXT:-}" || -z "${BENCH_NAMESPACE:-}" ]]; then
  echo "error: BENCH_KUBE_CONTEXT and BENCH_NAMESPACE must be set in ${ENV_FILE}." >&2
  exit 1
fi

case "${BENCH_NAMESPACE}" in
  kube-system|gatekeeper-system|kube-public|kube-node-lease)
    echo "error: refusing to clean protected namespace '${BENCH_NAMESPACE}'." >&2
    exit 1
    ;;
esac

LABEL_SELECTOR="app.kubernetes.io/part-of=aec-open-bench"
echo "Deleting ONLY ${LABEL_SELECTOR} workloads in namespace ${BENCH_NAMESPACE}..."

kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" \
  delete pods,jobs,deployments,services,configmaps \
  -l "${LABEL_SELECTOR}" \
  --ignore-not-found=true \
  --wait=true

if [[ "${INCLUDE_SECRET}" == "1" ]]; then
  echo "Deleting labeled pull secrets (${LABEL_SELECTOR}) in namespace ${BENCH_NAMESPACE}..."
  kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" \
    delete secrets \
    -l "${LABEL_SELECTOR}" \
    --ignore-not-found=true
fi

echo "Cleanup complete (cluster and node pools untouched)."
