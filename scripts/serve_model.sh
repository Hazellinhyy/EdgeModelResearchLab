#!/usr/bin/env bash
set -euo pipefail
if [ $# -lt 1 ]; then echo "Usage: $0 path/to/model.gguf [port]"; exit 2; fi
MODEL="$1"; PORT="${2:-8080}"
exec llama-server -m "$MODEL" --host 127.0.0.1 --port "$PORT" -c 4096 -ngl 99
