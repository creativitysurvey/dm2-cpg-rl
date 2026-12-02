# DM2-CPG-RL: Decentralized Modular Recurrent CPG-RL for Adaptive and Fault-Tolerant Quadruped Locomotion

Official implementation and reproducibility artifact for **DM2-CPG-RL**, a Centralized Training with Decentralized Execution (CTDE) architecture pairing a parameter-shared single-leg recurrent actor (`DM2ActorCriticRecurrent`) and four isolated LSTM hidden states (`SharedLegMemory`) with an amplitude-weighted Kuramoto CPG network in NVIDIA Isaac Lab.

- **Manuscript PDF**: [`paper/main.pdf`](paper/main.pdf)
- **Precomputed Evaluation Tables (323 runs)**: [`results/tables/`](results/tables/) (verified via [`results/CHECKSUMS.sha256`](results/CHECKSUMS.sha256))

---

## Repository Layout

```text
dm2-cpg-rl/
├── exts/cpg/                  # Isaac Lab task registration, terrains, and PPO configs
├── modules/                   # Core CPG, 31-D local mapper, SharedLegMemory, and CTDE actor-critic
├── scripts/rsl_rl/            # Training (train.py), standard eval (eval.py), fault/coupling eval (eval_extended.py)
├── experiments/
│   ├── reproduce_all.sh       # Unified reviewer entry point (verify | paper | fault | zeroshot)
│   ├── pipelines/             # Parameterized evaluation pipelines
│   └── analysis/              # Aggregation and publication figure scripts
├── results/
│   ├── tables/                # Aggregated CSVs for all 389 evaluation campaigns
│   └── CHECKSUMS.sha256       # SHA-256 artifact integrity manifest
└── paper/                     # Self-contained LaTeX manuscript, BibTeX, figures, and Makefile
```

---

## Paper-to-Artifact Traceability

| Paper Table / Figure | Experiment Scope | Generating Script | Data Artifact |
| :--- | :--- | :--- | :--- |
| **Table I** | Environment, CPG, and PPO hyperparameters | `exts/cpg/cpg/tasks/cpg/cpg_env_cfg.py`, `agents/` | Config source |
| **Table II** | Flat-terrain coupling sweep ($K \in \{0,1,2,4\}$, $N=3$) | `experiments/analysis/summarize_all.py` | `results/tables/summary_all_results.csv` |
| **Table III & Fig. 7** | 216-run zero-shot rough-terrain matrix ($N=9$/cell) | `experiments/analysis/summarize_extended.py` | `results/tables/coupling_zeroshot_matrix.csv` |
| **Table IV & Fig. 8** | 30-run dynamic fault & lateral-push benchmark ($N=3$) | `experiments/analysis/summarize_extended.py` | `results/tables/fault_tolerance_summary.csv` |
| **Table V & Fig. 10** | Gait kinematics across >250,000 step cycles | `scripts/eval/gait_contact_pattern.py`, `gait_cycle_pos.py` | `results/tables/gait_*_summary.csv` |
| **Table VI** | Complex-terrain benchmarks & 2048 vs. 4096 scaling | `experiments/analysis/summarize_all.py` | `results/tables/summary_all_results.csv` |
| **Table IV, V & Fig. 9** | 72-run dynamic fault, cross-coupling, RL lock, torque gradient & bias | `experiments/analysis/summarize_supplement.py` | `results/tables/supplement_fault_summary.csv` |
| **Table VII** | Real-time single-robot edge inference latency (CPU-1T/4T, GPU) | `experiments/analysis/benchmark_inference.py` | `results/tables/inference_latency_benchmark.csv` |
| **Fig. 10** | Four-leg contact gait raster & support load redistribution | `experiments/analysis/generate_paper_figures.py` | `paper/figures/fig_contact_gait_raster.pdf` |
| **Figs. 6--11** | All empirical manuscript plots | `experiments/analysis/generate_paper_figures.py` | `paper/figures/*.pdf` |

---

## Reproducibility Guide (Three Tiers)

### Level 1: Zero-GPU Artifact Verification & Paper Build (< 1 min)
Verify SHA-256 checksums of all 281-run CSV summaries, regenerate summary figures, and compile the manuscript:
```bash
bash experiments/reproduce_all.sh verify
bash experiments/reproduce_all.sh paper
```

### Level 2: Re-Running Dynamic Fault & Zero-Shot Evaluations from Checkpoints
Requires **Isaac Sim 4.2/4.5** and **Isaac Lab v1.2+**:
```bash
conda activate isaaclab
pip install -e exts/cpg

# Run 30-run dynamic fault tolerance & lateral push benchmark
DEVICE=cuda:0 bash experiments/reproduce_all.sh fault

# Run 216-run full coupling zero-shot rough-terrain matrix
DEVICE=cuda:0 bash experiments/reproduce_all.sh zeroshot
```

### Level 3: Training All 24 Flat Coupling Models from Scratch
```bash
for SEED in 42 43 44; do
  python scripts/rsl_rl/train.py --task DM2-CPG-Flat-Unitree-A1-v0 --num_envs 4096 --headless --run_name dm2_flat_default_seed${SEED} --seed ${SEED}
  python scripts/rsl_rl/train.py --task CPG-Flat-Unitree-A1-v0     --num_envs 4096 --headless --run_name cpg_flat_default_seed${SEED} --seed ${SEED}
  for K in K1 K2 K4; do
    python scripts/rsl_rl/train.py --task DM2-CPG-Flat-Unitree-A1-${K}-v0 --num_envs 4096 --headless --run_name dm2_${K}_seed${SEED} --seed ${SEED}
    python scripts/rsl_rl/train.py --task CPG-Flat-Unitree-A1-${K}-v0     --num_envs 4096 --headless --run_name cpg_${K}_seed${SEED} --seed ${SEED}
  done
done
```

## P2 Defense Artifacts (Memory Ablation, Five-Seed Replication & Sim-to-Real Stress)

- `modules/dm2_actor_critic.py`: Adds parameter-matched memoryless `DM2ActorCriticMLP` (411,151 actor params).
- `experiments/pipelines/run_p2a_sim2real_stress.sh` & `run_p2bc_relay.sh`: Reproduces 10 ms physical-sensor delay + IMU drift/noise stress tests, $K=1$ five-seed replication (seeds 42--46), and `DM2-MLP` ablation.
- `experiments/analysis/summarize_p2.py` -> `results/tables/p2_defense_summary.csv` & `paper/figures/fig_p2_ablation_stress.pdf`.
