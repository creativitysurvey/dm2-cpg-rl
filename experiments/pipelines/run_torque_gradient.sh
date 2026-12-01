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
for TPAIR in "fault_torque_loss:0.50" "fault_torque_loss_25:0.25" "fault_torque_loss_00:0.00"; do
  ENAME="${TPAIR%%:*}"; TSCALE="${TPAIR##*:}"
  for SEED in 42 43 44; do
    LOAD_DIR="$(ls -1 "${EXP_DIR}" | grep "_${PREFIX}_K1_seed${SEED}$" | sort | tail -n 1)"
    python scripts/rsl_rl/eval_extended.py \
      --task "${TASK}" --device "${DEVICE}" --load_run "${LOAD_DIR}" \
      --eval_name "${ENAME}" --fault_mode torque_loss --fault_leg FR \
      --torque_scale "${TSCALE}" --fault_step 500 --save_eval_logs --num_envs 1024 --headless
  done
done
echo "=== [${METHOD} | ${DEVICE}] Torque gradient (0.50, 0.25, 0.00) COMPLETED ==="
