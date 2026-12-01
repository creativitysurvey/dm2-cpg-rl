from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = REPO_ROOT / 'results' / 'tables'
TABLES_DIR.mkdir(parents=True, exist_ok=True)
import glob, os, re
import numpy as np

# Part 1: Fault Tolerance & Push Head-to-Head Summary
fault_dirs = sorted(glob.glob(str(REPO_ROOT / "logs" / "rsl_rl" / "*/*/eval_logs/fault_*")))
fault_grouped = {}

for pdir in fault_dirs:
    mpath = os.path.join(pdir, "metrics.txt")
    if not os.path.exists(mpath):
        continue
    parts = pdir.split("/")
    run_name = parts[-3].split("_", 2)[-1]
    variant = re.sub(r"_seed\d+$", "", run_name)
    fault_type = parts[-1]
    text = open(mpath).read()

    sr = float(re.search(r"Success Rate:\s*([0-9.]+)", text).group(1)) * 100.0
    cot = float(re.search(r"CoT:\s*([0-9.]+)", text).group(1))
    ja = float(re.search(r"Joint Acc:\s*([0-9.]+)", text).group(1))
    av = float(re.search(r"Angular Vel:\s*([0-9.]+)", text).group(1))
    vm = float(re.search(r"Vel MAE:\s*([0-9.]+)", text).group(1))

    # Post-fault velocity MAE & recovery time from .npy
    post_vm, rec_t_mean, roll_ex = np.nan, np.nan, np.nan
    if os.path.exists(os.path.join(pdir, "death_status.npy")):
        died = np.load(os.path.join(pdir, "death_status.npy"))
        cmd = np.load(os.path.join(pdir, "command.npy"))
        vel = np.load(os.path.join(pdir, "base_tracked_velocity.npy"))
        ang_vel = np.load(os.path.join(pdir, "base_angular_velocity.npy"))
        survived = np.where(~died[:, 0, :].any(axis=1))[0]
        T = died.shape[-1]
        f_idx = min(500, T // 2)
        if len(survived) > 0:
            # Post-fault xy linear velocity MAE
            vel_err_xy = np.abs(vel[survived, 0:2, f_idx:] - cmd[survived, 0:2, f_idx:])
            post_vm = float(np.mean(vel_err_xy))
            # Roll angular velocity excess (transient 1.0s vs baseline 2.0s)
            b_sl = slice(max(0, f_idx - 200), f_idx)
            t_sl = slice(f_idx, min(T, f_idx + 100))
            roll_ex = float(np.mean(np.maximum(0.0, np.mean(np.abs(ang_vel[survived, 0, t_sl]), axis=1) - np.mean(np.abs(ang_vel[survived, 0, b_sl]), axis=1))))
            # Recovery time: xy velocity error norm <= 0.20 m/s for 0.5s (50 steps)
            rec_times = []
            for idx in survived:
                e_norm = np.linalg.norm(vel[idx, 0:2, f_idx:] - cmd[idx, 0:2, f_idx:], axis=0) <= 0.20
                for t in range(max(0, len(e_norm) - 50)):
                    if np.all(e_norm[t:t+50]):
                        rec_times.append(t * 0.01)
                        break
            if rec_times:
                rec_t_mean = float(np.mean(rec_times))

    fault_grouped.setdefault((fault_type, variant), []).append([sr, cot, av, vm, post_vm, rec_t_mean, roll_ex])

print("=" * 128)
print("PART 1: Head-to-Head Dynamic Fault Tolerance & Lateral Push (CPG K1 vs DM2-CPG K1, Across Training Seeds)")
print("=" * 128)
print(f"{'Fault_Mode':<22} | {'Variant':<10} | {'N':<2} | {'Success (%)':<14} | {'CoT':<13} | {'AngVel':<13} | {'VelMAE':<13} | {'PostFault_MAE':<13} | {'RecTime(s)':<11}")
print("-" * 128)
csv_fault = ["Fault_Mode,Variant,N,Success_Mean,Success_Std,CoT_Mean,CoT_Std,AngVel_Mean,AngVel_Std,VelMAE_Mean,VelMAE_Std,PostMAE_Mean,PostMAE_Std,RecTime_Mean,RecTime_Std,RollEx_Mean,RollEx_Std"]
for (ft, var), vals in sorted(fault_grouped.items()):
    arr = np.array(vals, dtype=float)
    m = np.nanmean(arr, axis=0)
    s = np.nanstd(arr, axis=0)
    n = len(vals)
    print(f"{ft:<22} | {var:<10} | {n:<2} | {m[0]:6.2f}+-{s[0]:5.2f} | {m[1]:5.3f}+-{s[1]:5.3f} | {m[2]:5.3f}+-{s[2]:5.3f} | {m[3]:5.3f}+-{s[3]:5.3f} | {m[4]:5.3f}+-{s[4]:5.3f} | {m[5]:5.3f}+-{s[5]:4.2f}")
    csv_fault.append(f"{ft},{var},{n},{m[0]:.4f},{s[0]:.4f},{m[1]:.4f},{s[1]:.4f},{m[2]:.4f},{s[2]:.4f},{m[3]:.4f},{s[3]:.4f},{m[4]:.4f},{s[4]:.4f},{m[5]:.4f},{s[5]:.4f},{m[6]:.4f},{s[6]:.4f}")

with open(TABLES_DIR / "fault_tolerance_summary.csv", "w") as f:
    f.write("\n".join(csv_fault) + "\n")

# Part 2: Full K in {0, 1, 2, 4} Zero-Shot Rough Terrain Matrix
zs_files = sorted(glob.glob(str(REPO_ROOT / "logs" / "rsl_rl" / "*/*/eval_logs/zeroshot_*/metrics.txt")))
zs_grouped = {}
for f in zs_files:
    parts = f.split("/")
    run_name = parts[-4].split("_", 2)[-1]
    variant = re.sub(r"_seed\d+$", "", run_name)
    scen = re.sub(r"_seed\d+$", "", parts[-2])
    text = open(f).read()
    sr = float(re.search(r"Success Rate:\s*([0-9.]+)", text).group(1)) * 100.0
    cot = float(re.search(r"CoT:\s*([0-9.]+)", text).group(1))
    ja = float(re.search(r"Joint Acc:\s*([0-9.]+)", text).group(1))
    av = float(re.search(r"Angular Vel:\s*([0-9.]+)", text).group(1))
    vm = float(re.search(r"Vel MAE:\s*([0-9.]+)", text).group(1))
    ff = float(re.search(r"Horizontal Feet Forces:\s*([0-9.]+)", text).group(1))
    zs_grouped.setdefault((scen, variant), []).append([sr, cot, ja, av, vm, ff])

print("\n" + "=" * 128)
print("PART 2: Full Coupling-Strength Zero-Shot Matrix (K in {0, 1, 2, 4} x {Mild, Moderate, Rough})")
print("=" * 128)
print(f"{'Scenario':<18} | {'Variant':<18} | {'N':<2} | {'Success (%)':<14} | {'CoT':<13} | {'JointAcc':<15} | {'AngVel':<13} | {'VelMAE':<13} | {'FeetForce':<13}")
print("-" * 128)
csv_zs = ["Scenario,Variant,N,Success_Mean,Success_Std,CoT_Mean,CoT_Std,JointAcc_Mean,JointAcc_Std,AngVel_Mean,AngVel_Std,VelMAE_Mean,VelMAE_Std,FeetForce_Mean,FeetForce_Std"]
for (scen, var), vals in sorted(zs_grouped.items()):
    arr = np.array(vals)
    m = np.mean(arr, axis=0)
    s = np.std(arr, axis=0)
    n = len(vals)
    print(f"{scen:<18} | {var:<18} | {n:<2} | {m[0]:6.2f}+-{s[0]:5.2f} | {m[1]:5.3f}+-{s[1]:5.3f} | {m[2]:7.2f}+-{s[2]:5.2f} | {m[3]:5.3f}+-{s[3]:5.3f} | {m[4]:5.3f}+-{s[4]:5.3f} | {m[5]:5.3f}+-{s[5]:5.3f}")
    csv_zs.append(f"{scen},{var},{n},{m[0]:.4f},{s[0]:.4f},{m[1]:.4f},{s[1]:.4f},{m[2]:.4f},{s[2]:.4f},{m[3]:.4f},{s[3]:.4f},{m[4]:.4f},{s[4]:.4f},{m[5]:.4f},{s[5]:.4f}")

with open(TABLES_DIR / "coupling_zeroshot_matrix.csv", "w") as f:
    f.write("\n".join(csv_zs) + "\n")

print("\n[INFO] Saved fault_tolerance_summary.csv and coupling_zeroshot_matrix.csv")
