#!/usr/bin/env bash
# Install the release on the specified twelve cards.
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check.sh --hardware
scripts/build.sh
scripts/model.sh
scripts/test.sh
scripts/start.sh
scripts/check.sh
