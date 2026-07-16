#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TELEOP_PREFIX="/home/k324/miniconda3/envs/teleop"
SDK_TAG="v1.0.2"
PC_SERVICE_COMMIT="85bac4dbc1fd5cef42c74a160d9c30aa3491f122"
SDK_DIR="${ROOT}/.deps/XRoboToolkit-PC-Service-Pybind"
PC_SERVICE_DIR="${SDK_DIR}/tmp/XRoboToolkit-PC-Service"
ACTIVE_PYTHON="$(command -v python)"
ACTIVE_PREFIX="$("${ACTIVE_PYTHON}" -c 'import sys; print(sys.prefix)')"

if [[ "${ACTIVE_PREFIX}" != "${TELEOP_PREFIX}" ]]; then
  echo "install_xr_sdk.sh requires sys.prefix exactly ${TELEOP_PREFIX}; got ${ACTIVE_PREFIX}" >&2
  exit 1
fi
if [[ ! -d "${SDK_DIR}/.git" ]]; then
  mkdir -p "${ROOT}/.deps"
  git clone --branch "${SDK_TAG}" --depth 1 \
    https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind.git "${SDK_DIR}"
fi

if [[ ! -d "${PC_SERVICE_DIR}/.git" ]]; then
  mkdir -p "${SDK_DIR}/tmp"
  git clone --filter=blob:none --sparse \
    https://github.com/XR-Robotics/XRoboToolkit-PC-Service.git \
    "${PC_SERVICE_DIR}"
fi
git -C "${PC_SERVICE_DIR}" checkout --detach "${PC_SERVICE_COMMIT}"
git -C "${PC_SERVICE_DIR}" sparse-checkout set \
  RoboticsService/PXREARobotSDK \
  RoboticsService/PXREAService \
  RoboticsService/Redistributable/linux \
  RoboticsService/SDK/linux \
  RoboticsService/SDK/include

SDK_SOURCE="${PC_SERVICE_DIR}/RoboticsService/PXREARobotSDK"
bash "${SDK_SOURCE}/build.sh" --clean
mkdir -p "${SDK_DIR}/include/nlohmann" "${SDK_DIR}/lib" "${TELEOP_PREFIX}/lib"
cp "${SDK_SOURCE}/PXREARobotSDK.h" "${SDK_DIR}/include/"
cp -r "${SDK_SOURCE}/nlohmann/." "${SDK_DIR}/include/nlohmann/"
cp "${SDK_SOURCE}/build/libPXREARobotSDK.so" "${SDK_DIR}/lib/"
cp "${SDK_SOURCE}/build/libPXREARobotSDK.so" "${TELEOP_PREFIX}/lib/"

env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  "${ACTIVE_PYTHON}" -m pip install --no-build-isolation "${SDK_DIR}"
env -u PYTHONPATH PYTHONNOUSERSITE=1 \
  LD_LIBRARY_PATH="${TELEOP_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${ACTIVE_PYTHON}" -c \
  "import xrobotoolkit_sdk; print(xrobotoolkit_sdk.__file__)"
