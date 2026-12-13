#!/usr/bin/env bash
set -euo pipefail
lm-eval ls tasks | grep -Ei 'ceval|cmmlu|mmlu.?pro|gpqa|ifeval|gsm8k|bbh|humaneval|mbpp' || true
