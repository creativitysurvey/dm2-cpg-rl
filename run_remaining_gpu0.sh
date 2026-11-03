#!/bin/bash
set -e
source /data/liwei/envs/isaaclab/etc/conda/activate.d/env_vars.sh
cd /data/liwei/dm2-cpg-rl

get_latest_run() {
  local exp_dir="$1"
  local suffix="$2"
  ls -1 "logs/rsl_rl/${exp_dir}" | grep "_${suffix}$" | sort | tail -n 1
}

echo "=== [GPU 0 | 阶段 1] 默认平地基准 CPG-Flat (seed 42, 43, 44) ==="
for SEED in 42 43 44; do
  RUN_NAME="cpg_flat_default_seed${SEED}"
  python scripts/rsl_rl/train.py --task CPG-Flat-Unitree-A1-v0 --device cuda:0 --num_envs 4096 --headless --run_name "${RUN_NAME}" --seed "${SEED}"
  LOAD_DIR=$(get_latest_run "cpg_unitree_a1_flat" "${RUN_NAME}")
  python scripts/rsl_rl/eval.py --task CPG-Flat-Unitree-A1-Eval-v0 --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "flat_default" --save_eval_logs --num_envs 1024 --headless
done

echo "=== [GPU 0 | 阶段 2] 耦合强度扫描 K1/K2/K4 多训练种子 (seed 43, 44) 与零样本评估 ==="
for SEED in 43 44; do
  for K in K1 K2 K4; do
    RUN_NAME="cpg_${K}_seed${SEED}"
    python scripts/rsl_rl/train.py --task "CPG-Flat-Unitree-A1-${K}-v0" --device cuda:0 --num_envs 4096 --headless --run_name "${RUN_NAME}" --seed "${SEED}"
    LOAD_DIR=$(get_latest_run "cpg_unitree_a1_flat" "${RUN_NAME}")
    python scripts/rsl_rl/eval.py --task "CPG-Flat-Unitree-A1-${K}-Eval-v0" --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "flat_${K}" --save_eval_logs --num_envs 1024 --headless

    if [ "${K}" = "K1" ]; then
      for ESEED in 100 101 102; do
        for LEVEL in Mild Moderate; do
          python scripts/rsl_rl/eval.py --task "CPG-Rough-Unitree-A1-K1-Eval-${LEVEL}-v0" --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "zeroshot_${LEVEL}_seed${ESEED}" --eval_seed "${ESEED}" --save_eval_logs --num_envs 1024 --headless
        done
        python scripts/rsl_rl/eval.py --task "CPG-Rough-Unitree-A1-K1-Eval-v0" --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "zeroshot_rough_seed${ESEED}" --eval_seed "${ESEED}" --save_eval_logs --num_envs 1024 --headless
      done
    fi
  done
done

echo "=== [GPU 0 | 阶段 3] CPG-Rough 与 CPG-Stairs 训练及抗推/地形基准评估 ==="
RUN_NAME="cpg_rough_seed42"
python scripts/rsl_rl/train.py --task CPG-Rough-Unitree-A1-v0 --device cuda:0 --num_envs 4096 --headless --run_name "${RUN_NAME}" --seed 42
LOAD_DIR=$(get_latest_run "cpg_unitree_a1_rough" "${RUN_NAME}")
python scripts/rsl_rl/eval.py --task CPG-Rough-Unitree-A1-Eval-v0 --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "ideal_flat" --save_eval_logs --num_envs 1024 --headless
python scripts/rsl_rl/eval.py --task CPG-Rough-Unitree-A1-Eval-Discrete-v0 --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "ideal_discrete" --save_eval_logs --num_envs 1024 --headless
python scripts/rsl_rl/eval.py --task CPG-Rough-Unitree-A1-Eval-Push-Flat-v0 --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "push_flat" --save_eval_logs --num_envs 1024 --headless
python scripts/rsl_rl/eval.py --task CPG-Rough-Unitree-A1-Eval-Push-Discrete-v0 --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "push_discrete" --save_eval_logs --num_envs 1024 --headless
python scripts/rsl_rl/eval.py --task CPG-Rough-Unitree-A1-Eval-Gait-v0 --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "gait_eval" --save_eval_logs --num_envs 1024 --headless

RUN_NAME="cpg_stairs_seed42"
python scripts/rsl_rl/train.py --task CPG-Stairs-Unitree-A1-v0 --device cuda:0 --num_envs 4096 --headless --run_name "${RUN_NAME}" --seed 42
LOAD_DIR=$(get_latest_run "cpg_unitree_a1_stairs" "${RUN_NAME}")
python scripts/rsl_rl/eval.py --task CPG-Stairs-Unitree-A1-Eval-v0 --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "stairs_ideal" --save_eval_logs --num_envs 1024 --headless
python scripts/rsl_rl/eval.py --task CPG-Stairs-Unitree-A1-Eval-Push-v0 --device cuda:0 --load_run "${LOAD_DIR}" --eval_name "stairs_push" --save_eval_logs --num_envs 1024 --headless

echo "=== [GPU 0] 全部实验已完成！ ==="
