#!/usr/bin/env bash
# [SM=86] build.sh OUT [nvcc options, e.g. -DBREAK=3 -DTRACE]: libinkling2_stage.so for the V100 (or a card of sm_86, for tests) and its header into the folder OUT. For the V100
# a kernel that keeps registers in memory is an error.
set -euo pipefail
here=$(dirname "$(readlink -f "$0")") out=$1; shift
mkdir -p "$out"
nvcc -ccbin="${CXX:-g++-13}" -std=c++17 -O3 -gencode arch=compute_"${SM:-70}",code=sm_"${SM:-70}" -Xcompiler=-fPIC,-Werror=return-type -Xptxas=-v -shared -I"$here/../../../models/inkling2/include" \
  "$@" "$here/stage.cu" -o "$out/libinkling2_stage.so" > "$out/build.log" 2>&1 || { cat "$out/build.log"; exit 1; }
cp "$here/stage.h" "$out/stage.h"
grep -E 'Used|spill' "$out/build.log"
if [ "${SM:-70}" = 70 ] && grep -qE ' [1-9][0-9]* bytes spill' "$out/build.log"; then echo "a kernel keeps registers in memory"; exit 1; fi
