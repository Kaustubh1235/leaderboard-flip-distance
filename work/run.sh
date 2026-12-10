#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
py=./.venv/bin/python
"$py" work/inspect_inputs.py > work/results/input_inventory.txt
"$py" work/prepare.py > work/results/preparation.txt
"$py" work/analyze.py > work/results/computation.json
"$py" work/secondary.py
"$py" work/publication.py
"$py" work/figures.py
"$py" work/verify.py
