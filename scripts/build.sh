#!/usr/bin/env bash
# Compile without touching a GPU. Keep a failed build for diagnosis.
source "$(dirname "$0")/env.sh"
[[ -x "$CUDA_HOME/bin/nvcc" ]] && "$CUDA_HOME/bin/nvcc" --version | grep -F 'release 12.4,' || {
    echo 'CUDA 12.4 is required. Point CUDA_HOME at its toolkit.' >&2
    exit 1
}
for program in "$CXX" cuobjdump nvdisasm uv; do
    command -v "$program" >/dev/null || { echo "Missing $program." >&2; exit 1; }
done
if [[ ! -x "$PY" ]]; then
    uv venv --python 3.12 "$INK/venv"
fi
uv pip install --python "$PY" -r requirements.txt
"$PY" -c 'import sys, torch
if sys.version_info[:2] != (3,12) or "sm_70" not in torch._C._cuda_getArchFlags().split():
    raise SystemExit("Use CPython 3.12 and a PyTorch wheel with sm_70 support.")'
mkdir -p "$INK/build"
out=$(mktemp -d "$INK/build/compile.XXXXXXXX")
"$PY" -m models.inkling2.build "$out/server" --define KV8=1
if [[ -e "$LIBS" && ! -L "$LIBS" ]]; then
    echo "Cannot replace directory $LIBS. Use a clean INKLING_HOME." >&2
    exit 1
fi
ln -s "$out/server" "$out/current"
mv -T "$out/current" "$LIBS"
echo "Serving libraries ready in $LIBS."
