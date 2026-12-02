#!/bin/bash
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU_ROLE="${1:-gpu0}"
DEVICE="${DEVICE:-cuda:0}"

# 等待同卡上的 P2-A 完成再启动训练，防止显存竞争
if [ "${GPU_ROLE}" = "gpu0" ]; then
  WAIT_PAT="run_p2a_sim2real_stress.sh cpg"
else
  WAIT_PAT="run_p2a_sim2real_stress.sh dm2"
fi
while pgrep -f "${WAIT_PAT}" > /dev/null 2>&1; do
  echo "[$(date +%H:%M:%S)] [${GPU_ROLE}] Waiting for P2-A (${WAIT_PAT}) to finish..."
  sleep 30
done
echo "[$(date +%H:%M:%S)] [${GPU_ROLE}] P2-A finished! Starting P2-B & P2-C on ${DEVICE}..."

train_and_eval_k1() {
  local exp_dir="$1" run_tag="$2" train_task="$3" eval_task="$4" mod_task="$5" seed="$6" is_mlp="$7"
  local existing
  existing="$(ls -1 "${exp_dir}" 2>/dev/null | grep "_${run_tag}_seed${seed}$" | sort | tail -n 1 || true)"
  if [ -z "${existing}" ] || [ ! -f "${exp_dir}/${existing}/model_999.pt" ]; then
    echo "[$(date +%H:%M:%S)] Training ${run_tag}_seed${seed} on ${DEVICE}..."
    python scripts/rsl_rl/train.py \
      --task "${train_task}" --device "${DEVICE}" --num_envs 4096 --max_iterations 1000 \
      --seed "${seed}" --run_name "${run_tag}_seed${seed}" --headless
  fi
  local load_dir
  load_dir="$(ls -1 "${exp_dir}" | grep "_${run_tag}_seed${seed}$" | sort | tail -n 1)"

  # 1. Clean Flat
  if [ ! -f "${exp_dir}/${load_dir}/eval_logs/eval_flat/metrics.txt" ]; then
    python scripts/rsl_rl/eval_extended.py --task "${eval_task}" --device "${DEVICE}" --load_run "${load_dir}" \
      --eval_name eval_flat --fault_mode none --save_eval_logs --num_envs 1024 --headless
  fi
  # 2. FR Knee Lock
  if [ ! -f "${exp_dir}/${load_dir}/eval_logs/fault_lock_knee/metrics.txt" ]; then
    python scripts/rsl_rl/eval_extended.py --task "${eval_task}" --device "${DEVICE}" --load_run "${load_dir}" \
      --eval_name fault_lock_knee --fault_mode lock_knee --fault_leg FR --fault_step 500 --save_eval_logs --num_envs 1024 --headless
  fi
  # 3. RL Knee Lock
  if [ ! -f "${exp_dir}/${load_dir}/eval_logs/fault_lock_knee_RL/metrics.txt" ]; then
    python scripts/rsl_rl/eval_extended.py --task "${eval_task}" --device "${DEVICE}" --load_run "${load_dir}" \
      --eval_name fault_lock_knee_RL --fault_mode lock_knee --fault_leg RL --fault_step 500 --save_eval_logs --num_envs 1024 --headless
  fi
  # 4. Lateral Push 1.0 m/s
  if [ ! -f "${exp_dir}/${load_dir}/eval_logs/fault_push_lat/metrics.txt" ]; then
    python scripts/rsl_rl/eval_extended.py --task "${eval_task}" --device "${DEVICE}" --load_run "${load_dir}" \
      --eval_name fault_push_lat --fault_mode push_lat --fault_step 500 --save_eval_logs --num_envs 1024 --headless
  fi
  # 5. P2-A S1: 10ms Delay + IMU Drift/Noise + FR Knee Lock
  if [ ! -f "${exp_dir}/${load_dir}/eval_logs/stress_delay_imu_lock/metrics.txt" ]; then
    python scripts/rsl_rl/eval_extended.py --task "${eval_task}" --device "${DEVICE}" --load_run "${load_dir}" \
      --eval_name stress_delay_imu_lock --fault_mode lock_knee --fault_leg FR --fault_step 500 \
      --obs_delay 1 --imu_bias 0.05 --imu_noise 0.05 --save_eval_logs --num_envs 1024 --headless
  fi
  # 6. P2-A S2: 10ms Delay + IMU Drift/Noise + FR Lock (5s) + Push 0.8 m/s (8s)
  if [ ! -f "${exp_dir}/${load_dir}/eval_logs/stress_compound_lock_push/metrics.txt" ]; then
    python scripts/rsl_rl/eval_extended.py --task "${eval_task}" --device "${DEVICE}" --load_run "${load_dir}" \
      --eval_name stress_compound_lock_push --fault_mode lock_knee --fault_leg FR --fault_step 500 \
      --obs_delay 1 --imu_bias 0.05 --imu_noise 0.05 --second_push_step 800 --second_push_vel 0.8 \
      --save_eval_logs --num_envs 1024 --headless
  fi
  # Extra evals for DM2-MLP ablation: 75% torque loss + Zero-Shot Moderate terrain (3 terrain seeds)
  if [ "${is_mlp}" = "1" ]; then
    if [ ! -f "${exp_dir}/${load_dir}/eval_logs/fault_torque_loss_25/metrics.txt" ]; then
      python scripts/rsl_rl/eval_extended.py --task "${eval_task}" --device "${DEVICE}" --load_run "${load_dir}" \
        --eval_name fault_torque_loss_25 --fault_mode torque_loss --fault_leg FR --torque_scale 0.25 --fault_step 500 \
        --save_eval_logs --num_envs 1024 --headless
    fi
    for TSEED in 100 101 102; do
      if [ ! -f "${exp_dir}/${load_dir}/eval_logs/zeroshot_moderate_seed${TSEED}/metrics.txt" ]; then
        python scripts/rsl_rl/eval_extended.py --task "${mod_task}" --device "${DEVICE}" --load_run "${load_dir}" \
          --eval_name "zeroshot_moderate_seed${TSEED}" --fault_mode none --fault_seed "${TSEED}" \
          --save_eval_logs --num_envs 1024 --headless
      fi
    done
  fi
}

if [ "${GPU_ROLE}" = "gpu0" ]; then
  # GPU 0: P2-B CPG-RL seeds 45, 46 + P2-C DM2-MLP seeds 42, 43
  train_and_eval_k1 "logs/rsl_rl/cpg_unitree_a1_flat" "cpg_K1" "CPG-Flat-Unitree-A1-K1-v0" "CPG-Flat-Unitree-A1-K1-Eval-v0" "" 45 0
  train_and_eval_k1 "logs/rsl_rl/cpg_unitree_a1_flat" "cpg_K1" "CPG-Flat-Unitree-A1-K1-v0" "CPG-Flat-Unitree-A1-K1-Eval-v0" "" 46 0
  train_and_eval_k1 "logs/rsl_rl/dm2_mlp_cpg_unitree_a1_flat" "dm2_mlp_K1" "DM2-MLP-CPG-Flat-Unitree-A1-K1-v0" "DM2-MLP-CPG-Flat-Unitree-A1-K1-Eval-v0" "DM2-MLP-CPG-Rough-Unitree-A1-K1-Eval-Moderate-v0" 42 1
  train_and_eval_k1 "logs/rsl_rl/dm2_mlp_cpg_unitree_a1_flat" "dm2_mlp_K1" "DM2-MLP-CPG-Flat-Unitree-A1-K1-v0" "DM2-MLP-CPG-Flat-Unitree-A1-K1-Eval-v0" "DM2-MLP-CPG-Rough-Unitree-A1-K1-Eval-Moderate-v0" 43 1
else
  # GPU 1: P2-B DM2-CPG-RL seeds 45, 46 + P2-C DM2-MLP seed 44
  train_and_eval_k1 "logs/rsl_rl/dm2_cpg_unitree_a1_flat" "dm2_K1" "DM2-CPG-Flat-Unitree-A1-K1-v0" "DM2-CPG-Flat-Unitree-A1-K1-Eval-v0" "" 45 0
  train_and_eval_k1 "logs/rsl_rl/dm2_cpg_unitree_a1_flat" "dm2_K1" "DM2-CPG-Flat-Unitree-A1-K1-v0" "DM2-CPG-Flat-Unitree-A1-K1-Eval-v0" "" 46 0
  train_and_eval_k1 "logs/rsl_rl/dm2_mlp_cpg_unitree_a1_flat" "dm2_mlp_K1" "DM2-MLP-CPG-Flat-Unitree-A1-K1-v0" "DM2-MLP-CPG-Flat-Unitree-A1-K1-Eval-v0" "DM2-MLP-CPG-Rough-Unitree-A1-K1-Eval-Moderate-v0" 44 1
fi

echo "[$(date +%H:%M:%S)] [${GPU_ROLE}] Re-running clean S1/S2 for seeds 42-44 with physical-sensor-only delay..."
if [ "${GPU_ROLE}" = "gpu0" ]; then
  rm -rf logs/rsl_rl/cpg_unitree_a1_flat/*_cpg_K1_seed4[234]/eval_logs/stress_*
  DEVICE="${DEVICE}" bash experiments/pipelines/run_p2a_sim2real_stress.sh cpg
else
  rm -rf logs/rsl_rl/dm2_cpg_unitree_a1_flat/*_dm2_K1_seed4[234]/eval_logs/stress_*
  DEVICE="${DEVICE}" bash experiments/pipelines/run_p2a_sim2real_stress.sh dm2
fi
echo "=== [${GPU_ROLE} | ${DEVICE}] ALL P2-B & P2-C JOBS COMPLETED at $(date) ==="
