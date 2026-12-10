#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

echo "[1/5] Running Axis A kernel sweep..."
"${PYTHON_BIN}" -m vexor.runner --config configs/kernel_sweep.yaml --resume

echo "[2/5] Running Axis B batch geometry & neighbor perturbation sweep..."
"${PYTHON_BIN}" -m vexor.runner --config configs/batch_geometry.yaml --resume

echo "[3/5] Running Axis C cross-runtime differential (skips gracefully if llama.cpp absent)..."
"${PYTHON_BIN}" -m vexor.runner --config configs/runtime_diff.yaml --resume

echo "[4/5] Computing differential statistics..."
for exp in kernel_sweep batch_geometry runtime_diff; do
  if [ -d "results/${exp}" ]; then
    "${PYTHON_BIN}" -m vexor.analysis --results-dir "results/${exp}" --out "results/${exp}/summary.json"
    "${PYTHON_BIN}" scripts/make_tables.py --summary "results/${exp}/summary.json" --out-dir "results/${exp}/tables"
    "${PYTHON_BIN}" scripts/plot_figures.py --summary "results/${exp}/summary.json" --out-dir "results/${exp}/figures"
  fi
done

echo "[5/5] Reproduction pipeline complete. Artifacts written under results/."
