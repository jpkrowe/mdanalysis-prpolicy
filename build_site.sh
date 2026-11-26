#!/usr/bin/env bash
# Build an interactive, self-running (WASM) copy of the notebook into site/.
# Code is hidden from the page UI, but is still embedded in the HTML source.
set -euo pipefail
cd "$(dirname "$0")"
rm -rf site
uv run --no-project --with marimo marimo export html-wasm pr_analysis.py -o site --mode run --no-show-code
cp -r data site/data
rm -f site/CLAUDE.md
touch site/.nojekyll
echo "Built site/ — preview with: uv run --no-project python -m http.server -d site 8000"
