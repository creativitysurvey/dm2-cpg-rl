from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
import glob, os, re
import numpy as np

files = sorted(glob.glob(f"{REPO_ROOT}/logs/rsl_rl/*/*/eval_logs/*/metrics.txt"))
grouped_by_variant = {}

print(f"{'Model_Run':<28} | {'Eval_Task':<26} | {'Success':<8} | {'CoT':<7} | {'JointAcc':<8} | {'AngVel':<7} | {'VelMAE':<7} | {'FeetForce':<9}")
print("-" * 118)

for f in files:
    parts = f.split("/")
    run_name = parts[-4].split("_", 2)[-1]
    eval_name = parts[-2]
    text = open(f).read()
    sr = float(re.search(r"Success Rate:\s*([0-9.]+)", text).group(1)) * 100.0
    cot = float(re.search(r"CoT:\s*([0-9.]+)", text).group(1))
    ja = float(re.search(r"Joint Acc:\s*([0-9.]+)", text).group(1))
    av = float(re.search(r"Angular Vel:\s*([0-9.]+)", text).group(1))
    vm = float(re.search(r"Vel MAE:\s*([0-9.]+)", text).group(1))
    ff = float(re.search(r"Horizontal Feet Forces:\s*([0-9.]+)", text).group(1))
    print(f"{run_name:<28} | {eval_name:<26} | {sr:6.2f}% | {cot:<7.3f} | {ja:<8.3f} | {av:<7.3f} | {vm:<7.3f} | {ff:<9.3f}")

    variant = re.sub(r"_seed\d+$", "", run_name)
    base_eval = re.sub(r"_seed\d+$", "", eval_name)
    grouped_by_variant.setdefault((variant, base_eval), []).append([sr, cot, ja, av, vm, ff])

print("\n" + "=" * 125)
print("Multi-Seed Aggregated Summary (Across Training & Evaluation Seeds):")
print("=" * 125)
print(f"{'Variant':<22} | {'Scenario':<18} | {'N':<3} | {'Success (%)':<15} | {'CoT':<13} | {'JointAcc':<15} | {'AngVel':<13} | {'VelMAE':<13} | {'FeetForce':<13}")
print("-" * 140)

csv_lines = ["Variant,Scenario,N,Success_Mean,Success_Std,CoT_Mean,CoT_Std,JointAcc_Mean,JointAcc_Std,AngVel_Mean,AngVel_Std,VelMAE_Mean,VelMAE_Std,FeetForce_Mean,FeetForce_Std"]
for (variant, base_eval), vals in sorted(grouped_by_variant.items()):
    arr = np.array(vals)
    m = np.mean(arr, axis=0)
    s = np.std(arr, axis=0)
    n = len(vals)
    print(f"{variant:<22} | {base_eval:<18} | {n:<3} | {m[0]:6.2f} +- {s[0]:4.2f} | {m[1]:5.3f} +- {s[1]:5.3f} | {m[2]:7.3f} +- {s[2]:5.3f} | {m[3]:5.3f} +- {s[3]:5.3f} | {m[4]:5.3f} +- {s[4]:5.3f} | {m[5]:5.3f} +- {s[5]:5.3f}")
    csv_lines.append(f"{variant},{base_eval},{n},{m[0]:.4f},{s[0]:.4f},{m[1]:.4f},{s[1]:.4f},{m[2]:.4f},{s[2]:.4f},{m[3]:.4f},{s[3]:.4f},{m[4]:.4f},{s[4]:.4f},{m[5]:.4f},{s[5]:.4f}")

with open(f"{REPO_ROOT}/summary_all_results.csv", "w") as out_f:
    out_f.write("\n".join(csv_lines) + "\n")
print("\n[INFO] Saved multi-seed aggregated table to {REPO_ROOT}/summary_all_results.csv")
