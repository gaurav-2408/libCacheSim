#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DATA_DIR="${REPO_ROOT}/data/paper"
INCLUDE_LARGE="${1:-}"

mkdir -p "${DATA_DIR}"

download_if_missing() {
  local url="$1"
  local out="$2"
  local tmp=""
  if [[ -f "${out}" ]]; then
    echo "skip: $(basename "${out}") already exists"
    return
  fi
  mkdir -p "$(dirname "${out}")"
  echo "download: $(basename "${out}")"
  tmp="$(mktemp)"
  trap 'rm -f "${tmp}"' RETURN
  curl -L --fail --output "${tmp}" "${url}"
  mv -f "${tmp}" "${out}"
  trap - RETURN
}

# Wikipedia CDN and Meta CDN come from the oracleGeneral links referenced by the
# open-source cache-trace repositories.
download_if_missing \
  "https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/cacheDatasets/wiki/wiki_2019t.oracleGeneral.zst" \
  "${DATA_DIR}/wiki_2019t.oracleGeneral.zst"

download_if_missing \
  "https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/cacheDatasets/metaCDN/meta_reag.oracleGeneral.zst" \
  "${DATA_DIR}/meta_reag.oracleGeneral.zst"

# Tencent CBS / Alibaba / Meta KV use manageable representative oracleGeneral
# files from the curated cache dataset mirror.
download_if_missing \
  "https://cache-datasets.s3.amazonaws.com/cache_dataset_oracleGeneral/2020_tencentBlock/100K/tencentBlock_25909.oracleGeneral.zst" \
  "${DATA_DIR}/tencentBlock_25909.oracleGeneral.zst"

download_if_missing \
  "https://cache-datasets.s3.amazonaws.com/cache_dataset_oracleGeneral/2020_alibabaBlock/100K/alibabaBlock_961.oracleGeneral.zst" \
  "${DATA_DIR}/alibabaBlock_961.oracleGeneral.zst"

download_if_missing \
  "https://cache-datasets.s3.amazonaws.com/cache_dataset_oracleGeneral/2022_metaKV/meta_kvcache_traces_1.oracleGeneral.bin.zst" \
  "${DATA_DIR}/meta_kvcache_traces_1.oracleGeneral.bin.zst"

if [[ "${INCLUDE_LARGE}" == "--include-large" ]]; then
  download_if_missing \
    "https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/cacheDatasets/tencentPhoto/tencent_photo2.oracleGeneral.zst" \
    "${DATA_DIR}/tencent_photo2.oracleGeneral.zst"
else
  echo "skip: tencent_photo2.oracleGeneral.zst not downloaded by default because it is about 32 GB compressed."
  echo "      rerun with --include-large if you want to fetch it."
fi
