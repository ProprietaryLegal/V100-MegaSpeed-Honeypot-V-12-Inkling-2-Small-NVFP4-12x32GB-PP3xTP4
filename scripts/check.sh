#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
case "${1:-}" in
    --hardware) exec python3 -m tools.hardware ;;
    "") exec "$PY" -m tools.smoke ;;
    *) echo "Usage: scripts/check.sh [--hardware]" >&2; exit 2 ;;
esac
