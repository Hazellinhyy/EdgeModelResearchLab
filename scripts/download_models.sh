#!/usr/bin/env bash
set -euo pipefail
# Known exact MNN-Pocket QAT GGUF file. Other models are intentionally not hard-coded.
mkdir -p models/MNN-Pocket-0.3B
hf download taobao-mnn/MNN-Pocket-0.3B-GGUF \
  MNN-Pocket-0.3B-Instruct-Q4_1.gguf \
  --local-dir models/MNN-Pocket-0.3B
python scripts/scan_models.py
