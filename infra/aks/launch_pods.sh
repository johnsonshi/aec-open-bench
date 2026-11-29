#!/usr/bin/env bash
# Launch the two single-A100 GPU worker pods from pod_worker.tmpl.yaml.
#
# Guardrails (AGENTS.md):
#   - NEVER touches cluster or node pools.
#   - Only manages pods labeled app.kubernetes.io/part-of=aec-open-bench in ${BENCH_NAMESPACE}.
#   - Zero temporary files written to /tmp.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/.env}"
TEMPLATE_FILE="${SCRIPT_DIR}/pod_worker.tmpl.yaml"

REPLACE=0
WAIT_READY=1
IMAGE_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --replace)
      REPLACE=1
      shift
      ;;
    --no-wait)
      WAIT_READY=0
      shift
      ;;
    --image)
      IMAGE_OVERRIDE="${2:?--image requires a value}"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $0 [--replace] [--no-wait] [--image <registry/repo@sha256:...>]"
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

required_vars=(
  BENCH_KUBE_CONTEXT
  BENCH_NAMESPACE
  BENCH_NODE_0
  BENCH_NODE_1
  BENCH_PULL_SECRET
  BENCH_ACR_LOGIN_SERVER
  BENCH_VLLM_IMAGE_REPO
  BENCH_VLLM_IMAGE_TAG
)
for var_name in "${required_vars[@]}"; do
  if [[ -z "${!var_name:-}" ]]; then
    echo "error: required environment variable ${var_name} is unset or empty." >&2
    exit 1
  fi
done

case "${BENCH_NAMESPACE}" in
  kube-system|gatekeeper-system|kube-public|kube-node-lease)
    echo "error: refusing to deploy into protected namespace '${BENCH_NAMESPACE}'." >&2
    exit 1
    ;;
esac

CANDIDATE_IMAGE="${IMAGE_OVERRIDE:-${BENCH_VLLM_IMAGE_REF:-}}"
if [[ -n "${CANDIDATE_IMAGE}" ]]; then
  if [[ "${CANDIDATE_IMAGE}" != *@sha256:* ]]; then
    echo "error: image override '${CANDIDATE_IMAGE}' must be pinned by immutable @sha256:... digest." >&2
    exit 1
  fi
  IMAGE_DIGEST="${CANDIDATE_IMAGE##*@}"
  if [[ ! "${IMAGE_DIGEST}" =~ ^sha256:[0-9a-fA-F]{64}$ ]]; then
    echo "error: invalid sha256 digest in image '${CANDIDATE_IMAGE}'." >&2
    exit 1
  fi
  RESOLVED_IMAGE="${CANDIDATE_IMAGE}"
else
  for acr_var in BENCH_AZ_SUBSCRIPTION BENCH_ACR_NAME; do
    if [[ -z "${!acr_var:-}" ]]; then
      echo "error: required environment variable ${acr_var} is unset or empty (needed to resolve ACR digest)." >&2
      exit 1
    fi
  done
  TARGET_IMAGE="${BENCH_VLLM_IMAGE_REPO}:${BENCH_VLLM_IMAGE_TAG}"
  echo "Resolving exact immutable manifest digest from ACR for ${TARGET_IMAGE}..."
  IMAGE_DIGEST="$(
    az acr repository show \
      --subscription "${BENCH_AZ_SUBSCRIPTION}" \
      --name "${BENCH_ACR_NAME}" \
      --image "${TARGET_IMAGE}" \
      --query digest \
      --output tsv | tr -d '[:space:]'
  )"
  if [[ ! "${IMAGE_DIGEST}" =~ ^sha256:[0-9a-fA-F]{64}$ ]]; then
    echo "error: failed to resolve valid sha256 digest for ${TARGET_IMAGE} (got '${IMAGE_DIGEST}')." >&2
    exit 1
  fi
  RESOLVED_IMAGE="${BENCH_ACR_LOGIN_SERVER}/${BENCH_VLLM_IMAGE_REPO}@${IMAGE_DIGEST}"
fi

echo "Using pinned immutable image digest: ${BENCH_VLLM_IMAGE_REPO}@${IMAGE_DIGEST}"

if [[ "${REPLACE}" == "1" ]]; then
  echo "Deleting existing aec-open-bench GPU worker pods in namespace ${BENCH_NAMESPACE}..."
  kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" \
    delete pod \
    -l app.kubernetes.io/part-of=aec-open-bench,app.kubernetes.io/component=gpu-worker \
    --ignore-not-found=true \
    --wait=true
fi

render_and_apply() {
  local pod_name="$1"
  local worker_slot="$2"
  local node_name="$3"

  python3 - "${TEMPLATE_FILE}" "${pod_name}" "${BENCH_NAMESPACE}" "${worker_slot}" "${node_name}" "${BENCH_PULL_SECRET}" "${RESOLVED_IMAGE}" "${IMAGE_DIGEST}" <<'PY' \
    | kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" apply -f -
import pathlib, sys

tmpl_path, pod_name, namespace, worker_slot, node_name, pull_secret, image, image_digest = sys.argv[1:9]
text = pathlib.Path(tmpl_path).read_text(encoding="utf-8")
replacements = {
    "__POD_NAME__": pod_name,
    "__NAMESPACE__": namespace,
    "__WORKER_SLOT__": worker_slot,
    "__NODE__": node_name,
    "__PULL_SECRET__": pull_secret,
    "__IMAGE__": image,
    "__IMAGE_DIGEST__": image_digest,
}
for token, value in replacements.items():
    text = text.replace(token, value)
sys.stdout.write(text)
PY
}

render_and_apply "aec-open-bench-worker-0" "node0" "${BENCH_NODE_0}"
render_and_apply "aec-open-bench-worker-1" "node1" "${BENCH_NODE_1}"

if [[ "${WAIT_READY}" == "1" ]]; then
  echo "Waiting for worker pods to pass readiness probe (poppler-utils, jq, /mnt/nvme/aec-venv)..."
  kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" \
    wait --for=condition=Ready pod/aec-open-bench-worker-0 pod/aec-open-bench-worker-1 \
    --timeout=600s
fi

kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" \
  get pods -l app.kubernetes.io/part-of=aec-open-bench -o wide
