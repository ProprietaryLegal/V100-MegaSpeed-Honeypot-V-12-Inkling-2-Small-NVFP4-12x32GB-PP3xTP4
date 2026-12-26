#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec "$PY" -m tools.serve start "$@"
