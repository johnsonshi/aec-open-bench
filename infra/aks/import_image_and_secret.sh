#!/usr/bin/env bash
# Mirror (or reuse with SKIP_IMPORT=1) the pinned vLLM serving image in Premium ACR,
# provision a pull-only ACR scope map + token (never ACR admin credentials), and apply
# a labeled Kubernetes docker-registry imagePullSecret in ${BENCH_NAMESPACE}.
#
# Guardrails (AGENTS.md):
#   - Supporting ACR operations run strictly in ${BENCH_AZ_SUBSCRIPTION}.
#   - Zero `az ad` calls (macOS Token Protection compliant).
#   - Zero cluster/node-pool modifications; only labeled secret in ${BENCH_NAMESPACE}.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/.env}"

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
  BENCH_AZ_SUBSCRIPTION
  BENCH_ACR_RG
  BENCH_ACR_NAME
  BENCH_ACR_LOGIN_SERVER
  BENCH_ACR_SCOPE_MAP
  BENCH_ACR_TOKEN
  BENCH_PULL_SECRET
  BENCH_VLLM_SOURCE_IMAGE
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
    echo "error: refusing to touch protected namespace '${BENCH_NAMESPACE}'." >&2
    exit 1
    ;;
esac

verify_pull_secret_ownership() {
  local existing_secret_info existing_secret_owner
  existing_secret_info="$(
    kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" \
      get secret "${BENCH_PULL_SECRET}" \
      --ignore-not-found \
      -o 'jsonpath={.metadata.name}|{.metadata.labels.app\.kubernetes\.io/part-of}'
  )"
  if [[ -n "${existing_secret_info}" ]]; then
    existing_secret_owner="${existing_secret_info#*|}"
    if [[ "${existing_secret_owner}" != "aec-open-bench" ]]; then
      echo "error: secret '${BENCH_PULL_SECRET}' already exists in namespace '${BENCH_NAMESPACE}' without label app.kubernetes.io/part-of=aec-open-bench (found '${existing_secret_owner:-<unset>}'); refusing to overwrite unrelated secret." >&2
      unset TOKEN_PASSWORD 2>/dev/null || true
      exit 1
    fi
  fi
}

echo "[0/4] Verifying Kubernetes secret '${BENCH_PULL_SECRET}' ownership in namespace ${BENCH_NAMESPACE}"
verify_pull_secret_ownership

SKIP_IMPORT="${SKIP_IMPORT:-0}"
TARGET_IMAGE="${BENCH_VLLM_IMAGE_REPO}:${BENCH_VLLM_IMAGE_TAG}"

if [[ "${SKIP_IMPORT}" == "1" ]]; then
  echo "[1/4] SKIP_IMPORT=1: reusing existing ACR tag ${TARGET_IMAGE}"
else
  echo "[1/4] Importing ${BENCH_VLLM_SOURCE_IMAGE} into ACR as ${TARGET_IMAGE}"
  az acr import \
    --subscription "${BENCH_AZ_SUBSCRIPTION}" \
    --name "${BENCH_ACR_NAME}" \
    --source "${BENCH_VLLM_SOURCE_IMAGE}" \
    --image "${TARGET_IMAGE}" \
    --force \
    --output none
fi

echo "[2/4] Resolving exact pinned manifest digest for ${TARGET_IMAGE}"
IMAGE_DIGEST="$(
  az acr repository show \
    --subscription "${BENCH_AZ_SUBSCRIPTION}" \
    --name "${BENCH_ACR_NAME}" \
    --image "${TARGET_IMAGE}" \
    --query digest \
    --output tsv
)"
if [[ -z "${IMAGE_DIGEST}" || "${IMAGE_DIGEST}" != sha256:* ]]; then
  echo "error: failed to resolve sha256 digest for ${TARGET_IMAGE}." >&2
  exit 1
fi

echo "[3/4] Ensuring pull-only ACR scope map (${BENCH_ACR_SCOPE_MAP}) and token (${BENCH_ACR_TOKEN})"
PULL_ACTION="repositories/${BENCH_VLLM_IMAGE_REPO}/content/read"
if az acr scope-map show \
  --subscription "${BENCH_AZ_SUBSCRIPTION}" \
  --resource-group "${BENCH_ACR_RG}" \
  --registry "${BENCH_ACR_NAME}" \
  --name "${BENCH_ACR_SCOPE_MAP}" >/dev/null 2>&1; then
  az acr scope-map update \
    --subscription "${BENCH_AZ_SUBSCRIPTION}" \
    --resource-group "${BENCH_ACR_RG}" \
    --registry "${BENCH_ACR_NAME}" \
    --name "${BENCH_ACR_SCOPE_MAP}" \
    --add-repository "${BENCH_VLLM_IMAGE_REPO}" content/read \
    --output none
else
  az acr scope-map create \
    --subscription "${BENCH_AZ_SUBSCRIPTION}" \
    --resource-group "${BENCH_ACR_RG}" \
    --registry "${BENCH_ACR_NAME}" \
    --name "${BENCH_ACR_SCOPE_MAP}" \
    --description "Pull-only scope map for aec-open-bench vLLM image" \
    "${PULL_ACTION}" \
    --output none
fi

if az acr token show \
  --subscription "${BENCH_AZ_SUBSCRIPTION}" \
  --resource-group "${BENCH_ACR_RG}" \
  --registry "${BENCH_ACR_NAME}" \
  --name "${BENCH_ACR_TOKEN}" >/dev/null 2>&1; then
  az acr token update \
    --subscription "${BENCH_AZ_SUBSCRIPTION}" \
    --resource-group "${BENCH_ACR_RG}" \
    --registry "${BENCH_ACR_NAME}" \
    --name "${BENCH_ACR_TOKEN}" \
    --scope-map "${BENCH_ACR_SCOPE_MAP}" \
    --status enabled \
    --output none
  TOKEN_PASSWORD="$(
    az acr token credential generate \
      --subscription "${BENCH_AZ_SUBSCRIPTION}" \
      --resource-group "${BENCH_ACR_RG}" \
      --registry "${BENCH_ACR_NAME}" \
      --name "${BENCH_ACR_TOKEN}" \
      --password1 \
      --query 'passwords[0].value' \
      --output tsv
  )"
else
  TOKEN_PASSWORD="$(
    az acr token create \
      --subscription "${BENCH_AZ_SUBSCRIPTION}" \
      --resource-group "${BENCH_ACR_RG}" \
      --registry "${BENCH_ACR_NAME}" \
      --name "${BENCH_ACR_TOKEN}" \
      --scope-map "${BENCH_ACR_SCOPE_MAP}" \
      --status enabled \
      --query 'credentials.passwords[0].value' \
      --output tsv
  )"
fi

if [[ -z "${TOKEN_PASSWORD}" ]]; then
  echo "error: failed to retrieve pull-only ACR token password." >&2
  exit 1
fi

echo "[4/4] Applying labeled Kubernetes imagePullSecret ${BENCH_PULL_SECRET} in namespace ${BENCH_NAMESPACE}"
verify_pull_secret_ownership
kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" \
  create secret docker-registry "${BENCH_PULL_SECRET}" \
  --docker-server="${BENCH_ACR_LOGIN_SERVER}" \
  --docker-username="${BENCH_ACR_TOKEN}" \
  --docker-password="${TOKEN_PASSWORD}" \
  --dry-run=client \
  -o yaml \
  | kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" apply -f - >/dev/null

unset TOKEN_PASSWORD

kubectl --context "${BENCH_KUBE_CONTEXT}" --namespace "${BENCH_NAMESPACE}" \
  label secret "${BENCH_PULL_SECRET}" \
  app.kubernetes.io/part-of=aec-open-bench \
  app.kubernetes.io/component=registry-pull-secret \
  --overwrite >/dev/null

echo "Pinned image digest ready: ${BENCH_VLLM_IMAGE_REPO}@${IMAGE_DIGEST}"
