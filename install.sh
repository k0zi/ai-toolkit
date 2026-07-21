#!/usr/bin/env bash
# Simple install script for AI Toolkit (Linux, ROCm)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# scipy/other deps need python 3.10-3.12; the system "python3" may be newer
PYTHON_BIN="python3"
for candidate in python3.12 python3.11 python3.10; do
    if command -v "$candidate" >/dev/null 2>&1; then
        PYTHON_BIN="$candidate"
        break
    fi
done

"$PYTHON_BIN" -m venv venv
source venv/bin/activate

pip install --upgrade pip

# install torch first (ROCm build)
pip install --no-cache-dir torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/rocm6.4
pip install -r requirements.txt

echo "Install complete. Run ./start.sh to start the UI."
