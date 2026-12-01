#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODE="${1:-verify}"
PYTHON_BIN="${PYTHON_BIN:-python}"

case "${MODE}" in
  verify)
    echo "[Level 1] Verifying SHA-256 checksums of precomputed CSV artifacts..."
    sha256sum -c results/CHECKSUMS.sha256
    echo "[Level 1] Regenerating publication figures..."
    "${PYTHON_BIN}" experiments/analysis/generate_paper_figures.py
    echo "[OK] Level 1 verification completed."
    ;;
  paper)
    echo "[Paper] Compiling paper/main.pdf..."
    make -C paper pdf
    ;;
  fault)
    echo "[Level 2] Running head-to-head fault tolerance suite (CPG-RL & DM2-CPG-RL)..."
    bash experiments/pipelines/run_fault_and_zeroshot.sh cpg fault
    bash experiments/pipelines/run_fault_and_zeroshot.sh dm2 fault
    "${PYTHON_BIN}" experiments/analysis/summarize_extended.py
    ;;
  zeroshot)
    echo "[Level 2] Running full 216-run coupling zero-shot matrix..."
    bash experiments/pipelines/run_fault_and_zeroshot.sh cpg zeroshot
    bash experiments/pipelines/run_fault_and_zeroshot.sh dm2 zeroshot
    "${PYTHON_BIN}" experiments/analysis/summarize_extended.py
    ;;
  *)
    echo "Usage: bash experiments/reproduce_all.sh <verify|paper|fault|zeroshot>"
    exit 1
    ;;
esac
