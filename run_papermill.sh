#!/usr/bin/env bash
set -euo pipefail

# Determine script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR=".venv"
PYTHON_BIN="$VENV_DIR/bin/python3"
PIP_BIN="$VENV_DIR/bin/pip"

# 1. Setup virtual environment if missing
if [ ! -d "$VENV_DIR" ]; then
    echo "=== [Setup] Creating virtual environment ==="
    python3 -m venv "$VENV_DIR" --without-pip
    
    echo "=== [Setup] Installing pip ==="
    curl -sS https://bootstrap.pypa.io/get-pip.py | "$PYTHON_BIN"
    
    echo "=== [Setup] Installing requirements ==="
    "$PIP_BIN" install -r requirements.txt
    
    echo "=== [Setup] Installing pytest for tests ==="
    "$PIP_BIN" install pytest
fi

# 2. Parse mode argument
MODE="${1:-web-ui}"

case "$MODE" in
    web-ui|api)
        echo "=== Running PaperMill Web UI Server ==="
        exec "$PYTHON_BIN" run_api.py
        ;;
    cli)
        echo "=== Running PaperMill CLI REPL ==="
        exec "$PYTHON_BIN" run_cli.py
        ;;
    test)
        echo "=== Running PaperMill Tests ==="
        exec "$PYTHON_BIN" -m pytest
        ;;
    *)
        echo "Usage: $0 [web-ui|cli|test]"
        exit 1
        ;;
esac
