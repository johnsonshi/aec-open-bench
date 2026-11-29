#!/usr/bin/env bash
# Sync completed benchmark results/ directories to Azure Blob Storage in ${BENCH_AZ_SUBSCRIPTION}.
#
# Guardrails (AGENTS.md):
#   - Zero hardcoded subscription, resource group, storage account, or container names.
#   - Uses --auth-mode login by default (no SAS/account keys written to tracked files).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/.env}"

SRC_DIR="${REPO_ROOT}/results"
DEST_PREFIX="results"
AUTH_MODE="${BENCH_STORAGE_AUTH_MODE:-login}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source)
      SRC_DIR="${2:?--source requires a directory path}"
      shift 2
      ;;
    --prefix)
      DEST_PREFIX="${2:?--prefix requires a blob prefix}"
      shift 2
      ;;
    --auth-mode)
      AUTH_MODE="${2:?--auth-mode requires login or key}"
      shift 2
      ;;
    --dryrun|--dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--source <dir>] [--prefix <blob-prefix>] [--auth-mode login|key] [--dryrun]"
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
  BENCH_AZ_SUBSCRIPTION
  BENCH_STORAGE_RG
  BENCH_STORAGE_ACCOUNT
  BENCH_STORAGE_CONTAINER
)
for var_name in "${required_vars[@]}"; do
  if [[ -z "${!var_name:-}" ]]; then
    echo "error: required environment variable ${var_name} is unset or empty." >&2
    exit 1
  fi
done

if [[ ! -d "${SRC_DIR}" ]]; then
  echo "error: source directory does not exist: ${SRC_DIR}" >&2
  exit 1
fi

echo "Ensuring blob container exists in supporting subscription..."
az storage container create \
  --subscription "${BENCH_AZ_SUBSCRIPTION}" \
  --account-name "${BENCH_STORAGE_ACCOUNT}" \
  --name "${BENCH_STORAGE_CONTAINER}" \
  --auth-mode "${AUTH_MODE}" \
  --output none

UPLOAD_ARGS=(
  --subscription "${BENCH_AZ_SUBSCRIPTION}"
  --account-name "${BENCH_STORAGE_ACCOUNT}"
  --destination "${BENCH_STORAGE_CONTAINER}"
  --destination-path "${DEST_PREFIX}"
  --source "${SRC_DIR}"
  --overwrite true
  --auth-mode "${AUTH_MODE}"
)

if [[ "${DRY_RUN}" == "1" ]]; then
  UPLOAD_ARGS+=(--dryrun)
fi

echo "Uploading ${SRC_DIR} -> container ${BENCH_STORAGE_CONTAINER}/${DEST_PREFIX}..."
az storage blob upload-batch "${UPLOAD_ARGS[@]}"
echo "Blob sync complete."
