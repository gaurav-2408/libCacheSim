#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/_build"

TRACE_PATH="${1:-../data/cloudPhysicsIO.vscsi}"
TRACE_TYPE="${2:-vscsi}"
CACHE_SIZE="${3:-1gb}"
NUM_REQ="${4:-}"
TRACE_TYPE_PARAMS="${TRACE_TYPE_PARAMS:-}"

if [[ ! -x "${BUILD_DIR}/bin/cachesim" ]]; then
  echo "error: ${BUILD_DIR}/bin/cachesim not found. Build the project first." >&2
  exit 1
fi

cd "${BUILD_DIR}"

COMMON_ARGS=("${TRACE_PATH}" "${TRACE_TYPE}" "3lcache" "${CACHE_SIZE}")
if [[ -n "${NUM_REQ}" ]]; then
  COMMON_ARGS=("--num-req=${NUM_REQ}" "${COMMON_ARGS[@]}")
fi
if [[ -n "${TRACE_TYPE_PARAMS}" ]]; then
  COMMON_ARGS=("-t" "${TRACE_TYPE_PARAMS}" "${COMMON_ARGS[@]}")
fi

for model in lightgbm xgboost randomforest hybrid; do
  echo "=== Running 3LCache with ${model} ==="
  ./bin/cachesim "${COMMON_ARGS[@]}" "${model}"
done

echo
echo "Raw run log:"
echo "  ${BUILD_DIR}/result/$(basename "${TRACE_PATH}").cachesim.3lcache-comparison.csv"
echo "Aggregate comparison:"
echo "  ${BUILD_DIR}/result/$(basename "${TRACE_PATH}").cachesim.3lcache-side-by-side.csv"
