#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
    exec ".venv/bin/python" film_dust.py "$@"
fi

exec python3 film_dust.py "$@"
