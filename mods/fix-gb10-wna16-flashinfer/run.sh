#!/bin/bash
# Diagnostic mod for GB10/GX10: force WNA16 MoE away from Marlin and try
# FlashInfer TRT-LLM MxInt4 instead. This is intentionally opt-in via recipe env.
set -euo pipefail

MOD_DIR="$(dirname "$0")"
python3 "$MOD_DIR/patch_wna16_flashinfer.py"
