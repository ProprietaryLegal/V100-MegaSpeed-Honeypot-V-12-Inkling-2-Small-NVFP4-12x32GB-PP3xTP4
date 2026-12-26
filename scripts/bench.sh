#!/usr/bin/env bash
# A new file per run. Pass the names of individual sections to narrow the bench.
source "$(dirname "$0")/env.sh"
"$PY" -m tools.model --bench
if (( $# == 0 )); then set -- write reads chats more beside back; fi
mkdir -p "$INK/results"
folder=$(mktemp -d "$INK/results/bench.XXXXXXXX")
echo "Writing $folder/bench.jsonl"
"$PY" -m models.inkling2.house.bench "http://127.0.0.1:$INKLING_PORT" "$INK/title28.txt" "$folder/bench.jsonl" "$@"
"$PY" -m models.inkling2.house.bench --show "$folder/bench.jsonl"
