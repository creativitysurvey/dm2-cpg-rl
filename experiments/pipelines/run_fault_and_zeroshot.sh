#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

METHOD="${1:-dm2}"       # cpg | dm2
STAGE="${2:-fault}"      # fault | zeroshot | all
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-1024}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [ "${METHOD}" = "cpg" ]; then
  EXP_DIR="logs/rsl_rl/cpg_unitree_a1_flat"
  PREFIX="cpg"
  FLAT_TASK="CPG-Flat-Unitree-A1-K1-Eval-v0"
  ROUGH_PREFIX="CPG-Rough-Unitree-A1-K1-Eval"
elif [ "${METHOD}" = "dm2" ]; then
  EXP_DIR="logs/rsl_rl/dm2_cpg_unitree_a1_flat"
  PREFIX="dm2"
  FLAT_TASK="DM2-CPG-Flat-Unitree-A1-K1-Eval-v0"
  ROUGH_PREFIX="DM2-CPG-Rough-Unitree-A1-K1-Eval"
else
  echo "Usage: $0 <cpg|dm2> <fault|zeroshot|all>"
  exit 1
fi

get_latest_run() {
  ls -1 "${EXP_DIR}" | grep "_${1}$" | sort | tail -n 1
}

if [ "${STAGE}" = "fault" ] || [ "${STAGE}" = "all" ]; then
  echo "=== [${METHOD}] Dynamic Fault Tolerance & Lateral Push (3 seeds x 5 modes) ==="
  for SEED in 42 43 44; do
    LOAD_DIR="$(get_latest_run "${PREFIX}_K1_seed${SEED}")"
    for MODE in sensor_noise sensor_blackout torque_loss lock_knee push_lat; do
      "${PYTHON_BIN}" scripts/rsl_rl/eval_extended.py \
        --task "${FLAT_TASK}" \
        --device "${DEVICE}" \
        --load_run "${LOAD_DIR}" \
        --eval_name "fault_${MODE}" \
        --fault_mode "${MODE}" \
        --fault_step 500 \
        --save_eval_logs \
        --num_envs "${NUM_ENVS}" \
        --headless
    done
  done
fi

if [ "${STAGE}" = "zeroshot" ] || [ "${STAGE}" = "all" ]; then
  echo "=== [${METHOD}] Full Coupling Matrix K in {0,1,2,4} Zero-Shot Rough Evaluation ==="
  for PAIR in "flat_default:0.0" "K1:1.0" "K2:2.0" "K4:4.0"; do
    TAG="${PAIR%%:*}"
    KVAL="${PAIR##*:}"
    for SEED in 42 43 44; do
      LOAD_DIR="$(get_latest_run "${PREFIX}_${TAG}_seed${SEED}")"
      for ESEED in 100 101 102; do
        for LEVEL in Mild Moderate; do
          "${PYTHON_BIN}" scripts/rsl_rl/eval_extended.py \
            --task "${ROUGH_PREFIX}-${LEVEL}-v0" \
            --device "${DEVICE}" \
            --load_run "${LOAD_DIR}" \
            --coupling_override "${KVAL}" \
            --eval_name "zeroshot_${LEVEL}_seed${ESEED}" \
            --eval_seed "${ESEED}" \
            --save_eval_logs \
            --num_envs "${NUM_ENVS}" \
            --headless
        done
        "${PYTHON_BIN}" scripts/rsl_rl/eval_extended.py \
          --task "${ROUGH_PREFIX}-v0" \
          --device "${DEVICE}" \
          --load_run "${LOAD_DIR}" \
          --coupling_override "${KVAL}" \
          --eval_name "zeroshot_rough_seed${ESEED}" \
          --eval_seed "${ESEED}" \
          --save_eval_logs \
          --num_envs "${NUM_ENVS}" \
          --headless
      done
    done
  done
fi
