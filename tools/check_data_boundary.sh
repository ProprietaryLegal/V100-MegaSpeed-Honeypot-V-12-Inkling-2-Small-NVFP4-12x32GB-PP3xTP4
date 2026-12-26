#!/usr/bin/env bash
# Check all files in this distribution, including untracked additions.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -I tools/boundary.py
