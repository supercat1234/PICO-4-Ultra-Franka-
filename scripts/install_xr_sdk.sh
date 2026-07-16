#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TELEOP_PREFIX="/home/k324/miniconda3/envs/teleop"
SDK_TAG="v1.0.2"
SDK_DIR="${ROOT}/.deps/XRoboToolkit-PC-Service-Pybind"
ACTIVE_PYTHON="$(command -v python)"
ACTIVE_PREFIX="$("${ACTIVE_PYTHON}" -c 'import sys; print(sys.prefix)')"

if [[ "${ACTIVE_PREFIX}" != "${TELEOP_PREFIX}" ]]; then
  echo "install_xr_sdk.sh requires sys.prefix exactly ${TELEOP_PREFIX}; got ${ACTIVE_PREFIX}" >&2
  exit 1
fi
if [[ -e "${SDK_DIR}" ]]; then
  echo "refusing to overwrite existing ${SDK_DIR}" >&2
  exit 1
fi

mkdir -p "${ROOT}/.deps"
git clone --branch "${SDK_TAG}" --depth 1 \
  https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind.git "${SDK_DIR}"
(
  cd "${SDK_DIR}"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 \
    PATH="$(dirname "${ACTIVE_PYTHON}"):${PATH}" \
    PYTHON="${ACTIVE_PYTHON}" bash setup_ubuntu.sh
)
env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  /home/k324/miniconda3/envs/teleop/bin/python -c \
  "import xrobotoolkit_sdk; print(xrobotoolkit_sdk.__file__)"
