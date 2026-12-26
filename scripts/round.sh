#!/usr/bin/env bash
# Research path. Keep this output apart from the published, checked packs.
source "$(dirname "$0")/env.sh"
out=${1:?Supply a new absolute folder for the calibration experiment}
[[ "$out" == /* && ! -e "$out" ]] || { echo 'Choose a new absolute folder.' >&2; exit 2; }
mkdir "$out"
"$PY" -m tools.model --bench
"$PY" tools/rounding/learn_text.py "$out/learn.json"
layers=({0..47})
"$PY" tools/rounding/measure.py "$out" --text "$out/learn.json" --pack "$PACKS" \
    --stages "${layers[@]}" --last 48 --here "${layers[@]}" --in-turn --cards 0 --slot 1 \
    --arms all --passes read --bits 11 --libs "$LIBS" --far-bits 8
"$PY" tools/rounding/learn.py "$out/learn" "$out/numbers" inf --piece 1 --bits 8,out=9 --damp 0.3
"$PY" -m models.inkling2.pack.lay "$PACKS" "$out/pack-89" --library "$LIBS/libinkling2_dense.so" \
    --bits 8/9 --numbers "$out/numbers"
"$PY" -m models.inkling2.pack.lay "$PACKS" "$out/pack-89" --links
echo "Experimental dense matrices in $out/pack-89. Compare with config/weights.sha256 before using them."
