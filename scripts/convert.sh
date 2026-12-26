#!/usr/bin/env bash
# Alternate install. Build the base files locally. Use the exact calibrated matrices and heads.
source "$(dirname "$0")/env.sh"
"$PY" -m tools.model --checkpoint
mkdir -p "$PACKS"
"$PY" -m models.inkling2.pack.pack "$PACKS" --layers 0-47 --parts embed,head,draft --device cpu
exec "$PY" -m tools.model --converted
