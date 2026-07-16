#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TELEOP_PREFIX="/home/k324/miniconda3/envs/teleop"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${ROOT}/python"
exec "${TELEOP_PREFIX}/bin/python" "$@"
