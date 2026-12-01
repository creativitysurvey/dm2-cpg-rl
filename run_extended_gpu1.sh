#!/bin/bash
set -e
source /data/liwei/envs/isaaclab/etc/conda/activate.d/env_vars.sh
cd /data/liwei/dm2-cpg-rl

get_latest_run() {
  ls -1 "logs/rsl_rl/dm2_cpg_unitree_a1_flat" | grep "_${1}$" | sort | tail -n 1
}

echo "=== [GPU 1 | Batch 1] DM2-CPG (K=1) 动态故障容错与平地抗推对照 (seed 42, 43, 44) ==="
for SEED in 42 43 44; do
  LOAD_DIR=$(get_latest_run "dm2_K1_seed${SEED}")
  for MODE in sensor_noise sensor_blackout torque_loss lock_knee push_lat; do
    python scripts/rsl_rl/eval_extended.py \
      --task DM2-CPG-Flat-Unitree-A1-K1-Eval-v0 \
      --device cuda:1 \
      --load_run "${LOAD_DIR}" \
      --eval_name "fault_${MODE}" \
      --fault_mode "${MODE}" \
      --fault_step 500 \
      --save_eval_logs \
      --num_envs 1024 \
      --headless
  done
done

echo "=== [GPU 1 | Batch 2] DM2-CPG 完整耦合矩阵 K in {0, 2, 4} 零样本崎岖地形评估 ==="
for PAIR in "flat_default:0.0" "K2:2.0" "K4:4.0"; do
  TAG="${PAIR%%:*}"
  KVAL="${PAIR##*:}"
  for SEED in 42 43 44; do
    LOAD_DIR=$(get_latest_run "dm2_${TAG}_seed${SEED}")
    for ESEED in 100 101 102; do
      for LEVEL in Mild Moderate; do
        python scripts/rsl_rl/eval_extended.py \
          --task "DM2-CPG-Rough-Unitree-A1-K1-Eval-${LEVEL}-v0" \
          --device cuda:1 \
          --load_run "${LOAD_DIR}" \
          --coupling_override "${KVAL}" \
          --eval_name "zeroshot_${LEVEL}_seed${ESEED}" \
          --eval_seed "${ESEED}" \
          --save_eval_logs \
          --num_envs 1024 \
          --headless
      done
      python scripts/rsl_rl/eval_extended.py \
        --task "DM2-CPG-Rough-Unitree-A1-K1-Eval-v0" \
        --device cuda:1 \
        --load_run "${LOAD_DIR}" \
        --coupling_override "${KVAL}" \
        --eval_name "zeroshot_rough_seed${ESEED}" \
        --eval_seed "${ESEED}" \
        --save_eval_logs \
        --num_envs 1024 \
        --headless
    done
  done
done

echo "=== [GPU 1] 全部扩展评估已完成！ ==="
