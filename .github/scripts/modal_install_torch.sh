#!/usr/bin/env bash
# Install CUDA torch for Modal GPU CI images (cu126 -> cu130 -> cu128) with fallback spec.
set -euo pipefail

TORCH_SPEC="${TORCH_SPEC:-torch>=2.12.0,<2.13}"
FALLBACK_TORCH_SPEC="${FALLBACK_TORCH_SPEC:-torch>=2.8.0,<2.15}"
PYPI_INDEX="${PYPI_INDEX:-https://pypi.org/simple}"

ok=0
for spec in "${TORCH_SPEC}" "${FALLBACK_TORCH_SPEC}"; do
  for index in \
    "https://download.pytorch.org/whl/cu126" \
    "https://download.pytorch.org/whl/cu130" \
    "https://download.pytorch.org/whl/cu128"; do
    if pip install --no-cache-dir "${spec}" \
      --index-url "${index}" \
      --extra-index-url "${PYPI_INDEX}"; then
      echo "Installed ${spec} from ${index}"
      ok=1
      break 2
    fi
    echo "Torch install (${spec}) failed from ${index}; trying next option"
  done
done

if [ "${ok}" != 1 ]; then
  echo "Failed to install torch from all CUDA indexes" >&2
  exit 1
fi
