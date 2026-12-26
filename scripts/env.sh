#!/usr/bin/env bash
# Source this file to use the same environment for individual steps.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$ROOT"
umask 077
export INK="${INKLING_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/inkling2-volta}"
if [[ "$INK" != /* || "$(realpath -m "$INK")/" == "$ROOT/"* ]]; then
    echo 'Set INKLING_HOME to an absolute directory outside the code checkout.' >&2
    exit 2
fi
export HF="$INK/checkpoint" PACKS="$INK/pack" GOLDEN="$INK/reference"
export LIBS="$INK/build/server" PY="$INK/venv/bin/python"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}" CXX="${CXX:-g++-13}"
export PATH="$CUDA_HOME/bin:$PATH" CUDA_PATH="$CUDA_HOME"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export INKLING_PORT="${INKLING_PORT:-18046}"
