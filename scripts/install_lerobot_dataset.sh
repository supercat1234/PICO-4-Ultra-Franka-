#!/usr/bin/env bash
set -euo pipefail

TELEOP_PREFIX="/home/k324/miniconda3/envs/teleop"
PYTHON="${TELEOP_PREFIX}/bin/python"
ACTIVE_PREFIX="$("${PYTHON}" -c 'import sys; print(sys.prefix)')"
if [[ "${ACTIVE_PREFIX}" != "${TELEOP_PREFIX}" ]]; then
  echo "expected teleop prefix ${TELEOP_PREFIX}; got ${ACTIVE_PREFIX}" >&2
  exit 1
fi

env -u PYTHONPATH PYTHONNOUSERSITE=1 "${PYTHON}" -m pip install \
  --index-url https://download.pytorch.org/whl/cpu \
  "torch==2.11.0" "torchvision==0.26.0"
env -u PYTHONPATH PYTHONNOUSERSITE=1 "${PYTHON}" -m pip install \
  "lerobot[dataset]==0.6.0"
