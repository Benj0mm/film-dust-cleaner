#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

PY=python3
if ! command -v "$PY" >/dev/null 2>&1; then
    echo "python3 not found. Install Python 3.10+ first."
    exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
    echo "Creating .venv ..."
    "$PY" -m venv .venv
fi

".venv/bin/python" -m pip install --upgrade pip
".venv/bin/python" -m pip install -r requirements.txt
".venv/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu

echo
echo "Optional LaMa weights:"
echo "  .venv/bin/python download_lama.py"
echo
echo "Done. Start with: ./run_dust.sh"
