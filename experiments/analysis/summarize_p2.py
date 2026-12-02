"""Summarize P2-A (Sim2Real stress), P2-B (K=1 N=5 significance), and P2-C (DM2-MLP memory ablation)."""
import csv
import glob
import os
import re
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu, ttest_ind

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = REPO_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def parse_m(path):
    txt = open(path).read()
    grab = lambda p: float(re.search(p, txt).group(1)) if re.search(p, txt) else np.nan
    return (
        grab(r"Success Rate:\s*([0-9.]+)") * 100.0,
        grab(r"CoT:\s*([0-9.]+)"),
        grab(r"Angular Vel:\s*([0-9.]+)"),
        grab(r"Vel MAE:\s*([0-9.]+)"),
    )


def post_mae(edir, fstep=500):
    dp = os.path.join(edir, "death_status.npy")
    if not os.path.exists(dp):
        return np.nan
    died = np.load(dp)[:, 0, :]
    surv = np.where(~died.any(axis=1))[0]
    if len(surv) == 0:
        return np.nan
    cmd = np.load(os.path.join(edir, "command.npy"))
    vel = np.load(os.path.join(edir, "base_tracked_velocity.npy"))
    f = min(fstep, died.shape[-1] // 2)
    return float(np.mean(np.abs(vel[surv, 0:2, f:] - cmd[surv, 0:2, f:])))


def collect(exp_dir, prefix, eval_globs, seeds):
    if isinstance(eval_globs, str):
        eval_globs = [eval_globs]
    rows = []
    for s in seeds:
        rc = sorted(glob.glob(str(REPO_ROOT / "logs" / "rsl_rl" / exp_dir / f"*_{prefix}_seed{s}")))
        if not rc:
            continue
        matched = []
        for eg in eval_globs:
            matched.extend(sorted(glob.glob(os.path.join(rc[-1], "eval_logs", eg))))
        # Deduplicate while keeping order
        seen = set()
        for ed in matched:
            if ed in seen:
                continue
            seen.add(ed)
            mp = os.path.join(ed, "metrics.txt")
            if os.path.exists(mp):
                sr, cot, av, vm = parse_m(mp)
                rows.append([sr, cot, av, vm, post_mae(ed)])
    return np.array(rows, dtype=float) if rows else np.empty((0, 5))


def stats_pair(a, b):
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan, np.nan
    if np.std(a) == 0.0 and np.std(b) == 0.0:
        return np.nan, 1.0, np.nan
    pw = float(ttest_ind(a, b, equal_var=False).pvalue)
    pu = float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    n1, n2 = len(a), len(b)
    df = n1 + n2 - 2
    sp = np.sqrt(((n1 - 1) * np.var(a, ddof=1) + (n2 - 1) * np.var(b, ddof=1)) / df)
    g = ((np.mean(a) - np.mean(b)) / sp) * (1.0 - 3.0 / (4.0 * df - 1.0)) if sp > 0 else np.nan
    return pw, pu, float(g)


def show_block(title, items, csv_rows):
    print("\n" + "=" * 142)
    print(title)
    print("=" * 142)
    print(f"{'Scenario':<28} | {'Method':<9} | {'N':<2} | {'Success (%)':<13} | {'CoT':<13} | {'AngVel':<13} | {'VelMAE':<13} | {'PostMAE':<13} | {'SR / PostMAE Stats vs CPG'}")
    print("-" * 142)
    for scen, methods in items:
        ref = next((arr for mname, arr in methods if mname == "CPG-RL"), None)
        for mname, arr in methods:
            if len(arr) == 0:
                continue
            m = [np.nanmean(arr[:, j]) if np.any(~np.isnan(arr[:, j])) else np.nan for j in range(5)]
            sd = [np.nanstd(arr[:, j]) if np.any(~np.isnan(arr[:, j])) else np.nan for j in range(5)]
            st = ""
            pw = pu = g = pw_m = g_m = np.nan
            if ref is not None and mname != "CPG-RL" and len(ref) >= 2 and len(arr) >= 2:
                pw, pu, g = stats_pair(arr[:, 0], ref[:, 0])
                pw_m, _, g_m = stats_pair(arr[:, 4], ref[:, 4])
                st = f"SR(pW={pw:.4f},pU={pu:.4f},g={g:+.2f}) MAE(pW={pw_m:.4f})"
            print(f"{scen:<28} | {mname:<9} | {len(arr):<2} | {m[0]:6.2f}+-{sd[0]:5.2f} | {m[1]:5.3f}+-{sd[1]:5.3f} | {m[2]:5.3f}+-{sd[2]:5.3f} | {m[3]:5.3f}+-{sd[3]:5.3f} | {m[4]:5.3f}+-{sd[4]:5.3f} | {st}")
            csv_rows.append({
                "Block": title.split(":")[0], "Scenario": scen, "Method": mname, "N": len(arr),
                "Success_mean": m[0], "Success_std": sd[0], "CoT_mean": m[1], "CoT_std": sd[1],
                "AngVel_mean": m[2], "AngVel_std": sd[2], "VelMAE_mean": m[3], "VelMAE_std": sd[3],
                "PostMAE_mean": m[4], "PostMAE_std": sd[4],
                "Welch_p_SR": pw, "MWU_p_SR": pu, "Hedges_g_SR": g, "Welch_p_PostMAE": pw_m, "Hedges_g_PostMAE": g_m,
            })


def main():
    s3, s5 = (42, 43, 44), (42, 43, 44, 45, 46)
    out = []
    p2ab = []
    for label, egs in [
        ("Flat Clean (K=1)", ["flat_K1", "eval_flat"]),
        ("FR Knee Lock (K=1)", ["fault_lock_knee"]),
        ("RL Knee Lock (K=1)", ["fault_lock_knee_RL"]),
        ("Lateral Push 1.0 m/s", ["fault_push_lat"]),
        ("S1: 10ms Delay+IMU+FR Lock", ["stress_delay_imu_lock"]),
        ("S2: Delay+IMU+Lock+Push", ["stress_compound_lock_push"]),
    ]:
        p2ab.append((label, [
            ("CPG-RL", collect("cpg_unitree_a1_flat", "cpg_K1", egs, s5)),
            ("DM2-LSTM", collect("dm2_cpg_unitree_a1_flat", "dm2_K1", egs, s5)),
        ]))
    show_block("P2-AB: Sim-to-Real Stress & K=1 N=5 Significance", p2ab, out)

    p2c = []
    for label, egs in [
        ("Flat Clean", ["flat_K1", "eval_flat"]),
        ("Zero-Shot Moderate (1-6cm)", ["zeroshot_Moderate_seed*", "zeroshot_moderate_seed*"]),
        ("FR Knee Lock (K=1)", ["fault_lock_knee"]),
        ("RL Knee Lock (K=1)", ["fault_lock_knee_RL"]),
        ("FR 75% Torque Loss (0.25)", ["fault_torque_loss_25"]),
        ("S1: 10ms Delay+IMU+FR Lock", ["stress_delay_imu_lock"]),
        ("S2: Delay+IMU+Lock+Push", ["stress_compound_lock_push"]),
    ]:
        p2c.append((label, [
            ("CPG-RL", collect("cpg_unitree_a1_flat", "cpg_K1", egs, s3)),
            ("DM2-MLP", collect("dm2_mlp_cpg_unitree_a1_flat", "dm2_mlp_K1", egs, s3)),
            ("DM2-LSTM", collect("dm2_cpg_unitree_a1_flat", "dm2_K1", egs, s3)),
        ]))
    show_block("P2-C: Modular Memory Ablation (DM2-MLP vs DM2-LSTM vs CPG-RL, K=1, N=3)", p2c, out)

    # Also compute DM2-LSTM vs DM2-MLP direct stats for P2-C key fault modes
    print("\n=== Direct DM2-LSTM vs DM2-MLP Significance (K=1, N=3) ===")
    for label, egs in [
        ("FR Knee Lock", ["fault_lock_knee"]),
        ("RL Knee Lock", ["fault_lock_knee_RL"]),
        ("FR 75% Torque Loss", ["fault_torque_loss_25"]),
        ("S1 Delay+IMU+Lock", ["stress_delay_imu_lock"]),
        ("S2 Delay+IMU+Lock+Push", ["stress_compound_lock_push"]),
    ]:
        a = collect("dm2_cpg_unitree_a1_flat", "dm2_K1", egs, s3)
        b = collect("dm2_mlp_cpg_unitree_a1_flat", "dm2_mlp_K1", egs, s3)
        pw_s, pu_s, g_s = stats_pair(a[:, 0], b[:, 0])
        pw_m, _, g_m = stats_pair(a[:, 4], b[:, 4])
        pw_c, _, _ = stats_pair(a[:, 1], b[:, 1])
        print(f"  {label:<24} | dSR={a[:,0].mean()-b[:,0].mean():+6.2f} pp (pW={pw_s:.4f}, g={g_s:+.2f}) | dPostMAE={a[:,4].mean()-b[:,4].mean():+.3f} (pW={pw_m:.4f}, g={g_m:+.2f}) | CoT pW={pw_c:.4f}")

    # Count exact trained models & evaluation metrics.txt across repo
    n_models = len(glob.glob(str(REPO_ROOT / "logs" / "rsl_rl" / "*" / "*" / "model_999.pt")))
    n_evals = len(glob.glob(str(REPO_ROOT / "logs" / "rsl_rl" / "*" / "*" / "eval_logs" / "*" / "metrics.txt")))
    print(f"\n[COUNTS] Total trained models (model_999.pt): {n_models} | Total eval campaigns (metrics.txt): {n_evals}")

    csv_path = TABLES_DIR / "p2_defense_summary.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"[INFO] Saved {csv_path}")


if __name__ == "__main__":
    main()
