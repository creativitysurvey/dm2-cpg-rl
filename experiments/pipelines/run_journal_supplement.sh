#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

METHOD="${1:-dm2}"          # cpg | dm2
DEVICE="${DEVICE:-cuda:0}"
NUM_ENVS="${NUM_ENVS:-1024}"
PYTHON_BIN="${PYTHON_BIN:-python}"

if [ "${METHOD}" = "cpg" ]; then
  EXP_DIR="logs/rsl_rl/cpg_unitree_a1_flat"
  PREFIX="cpg"
  FLAT_K1_TASK="CPG-Flat-Unitree-A1-K1-Eval-v0"
elif [ "${METHOD}" = "dm2" ]; then
  EXP_DIR="logs/rsl_rl/dm2_cpg_unitree_a1_flat"
  PREFIX="dm2"
  FLAT_K1_TASK="DM2-CPG-Flat-Unitree-A1-K1-Eval-v0"
else
  echo "Usage: $0 <cpg|dm2>"
  exit 1
fi

get_latest_run() {
  ls -1 "${EXP_DIR}" | grep "_${1}$" | sort | tail -n 1
}

run_if_missing() {
  local load_dir="$1"
  local eval_name="$2"
  shift 2
  local metrics_file="${EXP_DIR}/${load_dir}/eval_logs/${eval_name}/metrics.txt"
  if [ -f "${metrics_file}" ]; then
    echo "[SKIP] Already done: ${load_dir}/${eval_name}"
    return 0
  fi
  "${PYTHON_BIN}" scripts/rsl_rl/eval_extended.py \
    --device "${DEVICE}" \
    --load_run "${load_dir}" \
    --eval_name "${eval_name}" \
    --save_eval_logs \
    --num_envs "${NUM_ENVS}" \
    --headless \
    "$@"
}

echo "=== [${METHOD} | ${DEVICE}] E1: Cross-Coupling FR Knee Lock (K in {0, 2, 4}, 9 runs) ==="
for PAIR in "flat_default:0.0" "K2:2.0" "K4:4.0"; do
  TAG="${PAIR%%:*}"
  KVAL="${PAIR##*:}"
  for SEED in 42 43 44; do
    LOAD_DIR="$(get_latest_run "${PREFIX}_${TAG}_seed${SEED}")"
    run_if_missing "${LOAD_DIR}" "fault_lock_knee" \
      --task "${FLAT_K1_TASK}" \
      --coupling_override "${KVAL}" \
      --fault_mode lock_knee \
      --fault_leg FR \
      --fault_step 500
  done
done

echo "=== [${METHOD} | ${DEVICE}] E2: Cross-Limb RL Rear-Left Knee Lock (K=1, 3 runs) ==="
for SEED in 42 43 44; do
  LOAD_DIR="$(get_latest_run "${PREFIX}_K1_seed${SEED}")"
  run_if_missing "${LOAD_DIR}" "fault_lock_knee_RL" \
    --task "${FLAT_K1_TASK}" \
    --fault_mode lock_knee \
    --fault_leg RL \
    --fault_step 500
done

echo "=== [${METHOD} | ${DEVICE}] E3: Extreme Encoder Bias +3.0 rad on FR (K=1, 3 runs) ==="
for SEED in 42 43 44; do
  LOAD_DIR="$(get_latest_run "${PREFIX}_K1_seed${SEED}")"
  run_if_missing "${LOAD_DIR}" "fault_sensor_bias3" \
    --task "${FLAT_K1_TASK}" \
    --fault_mode sensor_bias \
    --fault_leg FR \
    --bias_val 3.0 \
    --fault_step 500
done

echo "=== [${METHOD} | ${DEVICE}] E4: Graduated Torque/Gain Loss (scale=0.80, 0.70, 6 runs) ==="
for TPAIR in "80:0.80" "70:0.70"; do
  TLAB="${TPAIR%%:*}"
  TSCALE="${TPAIR##*:}"
  for SEED in 42 43 44; do
    LOAD_DIR="$(get_latest_run "${PREFIX}_K1_seed${SEED}")"
    run_if_missing "${LOAD_DIR}" "fault_torque_loss_${TLAB}" \
      --task "${FLAT_K1_TASK}" \
      --fault_mode torque_loss \
      --fault_leg FR \
      --torque_scale "${TSCALE}" \
      --fault_step 500
  done
done

echo "=== [${METHOD} | ${DEVICE}] All 21 supplement evaluations COMPLETED ==="
