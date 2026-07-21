#!/usr/bin/env bash
# Simple start script for AI Toolkit UI
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

source venv/bin/activate

cd ui
npm run build_and_start
