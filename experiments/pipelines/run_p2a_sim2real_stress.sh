#!/bin/bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
METHOD="${1:-dm2}"
DEVICE="${DEVICE:-cuda:0}"
if [ "${METHOD}" = "cpg" ]; then
  EXP_DIR="logs/rsl_rl/cpg_unitree_a1_flat"; PREFIX="cpg"; TASK="CPG-Flat-Unitree-A1-K1-Eval-v0"
else
  EXP_DIR="logs/rsl_rl/dm2_cpg_unitree_a1_flat"; PREFIX="dm2"; TASK="DM2-CPG-Flat-Unitree-A1-K1-Eval-v0"
fi
for SEED in 42 43 44; do
  LOAD_DIR="$(ls -1 "${EXP_DIR}" | grep "_${PREFIX}_K1_seed${SEED}$" | sort | tail -n 1)"
  # S1: Delay 10ms + IMU drift/noise + FR Knee Lock
  if [ ! -f "${EXP_DIR}/${LOAD_DIR}/eval_logs/stress_delay_imu_lock/metrics.txt" ]; then
    python scripts/rsl_rl/eval_extended.py \
      --task "${TASK}" --device "${DEVICE}" --load_run "${LOAD_DIR}" \
      --eval_name stress_delay_imu_lock --fault_mode lock_knee --fault_leg FR --fault_step 500 \
      --obs_delay 1 --imu_bias 0.05 --imu_noise 0.05 --save_eval_logs --num_envs 1024 --headless
  fi
  # S2: Delay 10ms + IMU drift/noise + FR Knee Lock (5s) + Lateral Push 0.8 m/s (8s)
  if [ ! -f "${EXP_DIR}/${LOAD_DIR}/eval_logs/stress_compound_lock_push/metrics.txt" ]; then
    python scripts/rsl_rl/eval_extended.py \
      --task "${TASK}" --device "${DEVICE}" --load_run "${LOAD_DIR}" \
      --eval_name stress_compound_lock_push --fault_mode lock_knee --fault_leg FR --fault_step 500 \
      --obs_delay 1 --imu_bias 0.05 --imu_noise 0.05 --second_push_step 800 --second_push_vel 0.8 \
      --save_eval_logs --num_envs 1024 --headless
  fi
done
echo "=== [${METHOD} | ${DEVICE}] P2-A Sim-to-Real stress tests COMPLETED ==="
