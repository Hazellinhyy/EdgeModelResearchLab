#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
exec ./install_macos.sh --group benchmark "$@"
