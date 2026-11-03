# DM2-CPG-RL: Decentralized Modular CPG-Driven Quadrupedal Locomotion

Official implementation of **DM2-CPG-RL**, a decentralized modular Central Pattern Generator (CPG) and Reinforcement Learning framework for quadrupedal locomotion in NVIDIA Isaac Lab.

## Overview

This repository provides the training and evaluation pipelines for comparing **Centralized CPG-RL** and **Decentralized DM2-CPG-RL** on the Unitree A1 quadruped robot across:
- **Flat-Terrain Coupling-Strength Sweep**: Evaluating inter-oscillator coupling strengths ($K \in \{1, 2, 4\}$ and default baseline settings) across multiple training seeds (seed 42, 43, 44).
- **Zero-Shot Rough-Terrain Generalization**: Direct transfer of flat-trained policies ($K=1$) to unseen **Mild**, **Moderate**, and **Rough** random terrains across paired evaluation seeds (seed 100, 101, 102).
- **Gait Kinematics & Contact Analysis**: Automated extraction of stepping frequency, duty factor, foot clearance, and step length.

---

## Installation

1. Install **Isaac Sim 4.2.0** and **Isaac Lab v1.2.0** following the official Isaac Lab documentation.
2. Install this package and the customized rsl_rl library in editable mode:

```bash
conda activate isaaclab
cd dm2-cpg-rl
pip install -e exts/cpg
pip install -e rsl_rl
```

---

## Training

### 1. Decentralized DM2-CPG-RL (Flat & Coupling Sweep)
```bash
# Default configuration
python scripts/rsl_rl/train.py --task DM2-CPG-Flat-Unitree-A1-v0 --num_envs 4096 --headless --seed 42

# Coupling strength sweep (K1, K2, K4)
for K in K1 K2 K4; do
  python scripts/rsl_rl/train.py --task DM2-CPG-Flat-Unitree-A1-${K}-v0 --num_envs 4096 --headless --run_name dm2_${K}_seed42 --seed 42
done
```

### 2. Centralized CPG-RL Baseline
```bash
# Default configuration
python scripts/rsl_rl/train.py --task CPG-Flat-Unitree-A1-v0 --num_envs 4096 --headless --seed 42

# Coupling strength sweep (K1, K2, K4)
for K in K1 K2 K4; do
  python scripts/rsl_rl/train.py --task CPG-Flat-Unitree-A1-${K}-v0 --num_envs 4096 --headless --run_name cpg_${K}_seed42 --seed 42
done
```

---

## Evaluation

### 1. Flat-Terrain Evaluation ($K \in \{1, 2, 4\}$)
```bash
python scripts/rsl_rl/eval.py --task DM2-CPG-Flat-Unitree-A1-K1-Eval-v0 --load_run <run_folder> --eval_name flat_K1 --save_eval_logs --num_envs 1024 --headless
```

### 2. Zero-Shot Rough-Terrain Generalization (Mild, Moderate, Rough)
```bash
for SEED in 100 101 102; do
  for LEVEL in Mild Moderate; do
    python scripts/rsl_rl/eval.py --task DM2-CPG-Rough-Unitree-A1-K1-Eval-${LEVEL}-v0 --load_run <run_folder> --eval_name zeroshot_${LEVEL}_seed${SEED} --eval_seed ${SEED} --save_eval_logs --num_envs 1024 --headless
  done
  python scripts/rsl_rl/eval.py --task DM2-CPG-Rough-Unitree-A1-K1-Eval-v0 --load_run <run_folder> --eval_name zeroshot_rough_seed${SEED} --eval_seed ${SEED} --save_eval_logs --num_envs 1024 --headless
done
```

### 3. Aggregating Multi-Seed Results & Gait Metrics
- Run `python summarize_all.py` to generate the multi-seed aggregated table (`summary_all_results.csv`).
- Run `scripts/eval/gait_contact_pattern.py` and `scripts/eval/gait_cycle_pos.py` to generate `gait_contact_summary.csv` and `gait_cycle_summary.csv`.
