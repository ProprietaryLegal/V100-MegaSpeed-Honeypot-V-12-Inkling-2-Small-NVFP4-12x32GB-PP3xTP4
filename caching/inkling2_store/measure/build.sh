#!/bin/bash
# build.sh OUT: the three measurements as programs for sm_70 and, for a trial on the test card, sm_86.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd) out=${1:?usage: build.sh OUT}; mkdir -p "$out"
for p in ${ONLY:-before pages roads}; do
  nice "${NVCC:-nvcc}" -ccbin "${CXX:-g++-13}" -std=c++17 -O3 -gencode arch=compute_70,code=sm_70 -gencode arch=compute_86,code=sm_86 -Xcompiler=-static-libstdc++,-static-libgcc,-pthread \
    "$here/$p.cu" -lcuda -o "$out/$p"
done
