#!/usr/bin/env bash
# Setup Google AI Edge LiteRT + MediaTek NeuroPilot AOT Compiler inside WSL2 Ubuntu (or Colab)
# Targets: Dimensity 9400 / 9400+ (MT6991) and Dimensity 9500 (MT6993)

set -euo pipefail

echo "=== 1. Creating Python venv for MediaTek LiteRT AOT Compiler ==="
python3 -m venv .venv_mtk
source .venv_mtk/bin/activate
pip install --upgrade pip

echo "=== 2. Installing LiteRT + MediaTek NeuroPilot SDK (No NDA required) ==="
pip install ai-edge-litert ai-edge-litert-sdk-mediatek
pip install torch safetensors litert-torch numpy

echo "=== 3. Verifying Available MediaTek SocModel Targets ==="
python3 -c "from ai_edge_litert.aot.vendors.mediatek import target; print([x for x in dir(target.SocModel) if x.startswith('MT')])"

echo "=== 4. Optional: AOT-compiling the 1-Block Anima DiT Probe for MT6991 & MT6993 ==="
PROBE="../android-app/app/src/main/assets/probes/anima_dit_1block_probe.tflite"
if [ -f "$PROBE" ]; then
  python3 export_anima_full.py --aot-only "$PROBE" --out-dir ./out/probes_aot --targets MT6991 MT6993
fi

echo "Done! Next, convert your Anima-Turbo.safetensors with:"
echo "  python3 export_anima_full.py --anima-safetensors /path/to/Anima-Turbo.safetensors --width 512 --height 512 --num-segments 4 --targets MT6991 MT6993"
