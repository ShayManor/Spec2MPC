#!/usr/bin/env bash
set -euo pipefail

PAPER_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PAPER_DIR"

mkdir -p build

echo "[build] Compiling main.tex with tectonic..."
tectonic -X compile main.tex --outdir .

echo "[build] Rendering PDF pages to PNG for visual inspection..."
rm -f build/page-*.png
pdftoppm -png -r 150 main.pdf build/page

echo "[build] Running ai-slop-audit scanner..."
python3 /Users/shay/.claude/skills/ai-slop-audit/slop_scan.py main.tex || true

echo "[build] Page count:"
ls -1 build/page-*.png | wc -l
