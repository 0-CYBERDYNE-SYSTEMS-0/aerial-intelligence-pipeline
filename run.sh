#!/bin/bash
# Ag Vision Pipeline — start server
# Usage: ./run.sh [--port 8765]

cd "$(dirname "$0")"

source .venv/bin/activate
exec python server.py "$@"
