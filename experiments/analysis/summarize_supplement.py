"""Aggregate journal-supplement fault experiments (E1-E4) with exact Table IV metric definitions & Welch p-values."""
import csv
import glob
import os
import re
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = REPO_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def parse_metrics_txt(path):
    text = open(path).read()
    def _grab(pat):
        m = re.search(pat, text)
        return float(m.group(1)) if m else np.nan
    return {
        "sr": _grab(r"Success Rate:\s*([0-9.]+)") * 100.0,
        "cot": _grab(r"CoT:\s*([0-9.]+)"),
        "av": _grab(r"Angular Vel:\s*([0-9.]+)"),
        "vm": _grab(r"Vel MAE:\s*([0-9.]+)"),
    }


def compute_post_fault_metrics(eval_dir, fault_step=500):
    dpath = os.path.join(eval_dir, "death_status.npy")
    if not os.path.exists(dpath):
        return np.nan, np.nan
    died = np.load(dpath)
    cmd = np.load(os.path.join(eval_dir, "command.npy"))
    vel = np.load(os.path.join(eval_dir, "base_tracked_velocity.npy"))
    survived = np.where(~died[:, 0, :].any(axis=1))[0]
    if len(survived) == 0:
        return np.nan, np.nan
    T = died.shape[-1]
    f_idx = min(fault_step, T // 2)
    post_vm = float(np.mean(np.abs(vel[survived, 0:2, f_idx:] - cmd[survived, 0:2, f_idx:])))
    rec_times = []
    for idx in survived:
        ok = (np.linalg.norm(vel[idx, 0:2, f_idx:] - cmd[idx, 0:2, f_idx:], axis=0) <= 0.20).astype(np.int32)
        if len(ok) >= 50:
            hits = np.where(np.convolve(ok, np.ones(50, dtype=np.int32), mode="valid") == 50)[0]
            if len(hits) > 0:
                rec_times.append(hits[0] * 0.01)
    rec_mean = float(np.mean(rec_times)) if rec_times else np.nan
    return post_vm, rec_mean


def welch_p(x, y):
    try:
        from scipy.stats import ttest_ind
        x, y = x[~np.isnan(x)], y[~np.isnan(y)]
        if len(x) < 2 or len(y) < 2:
            return np.nan
        if np.std(x) == 0 and np.std(y) == 0:
            return 1.0 if np.mean(x) == np.mean(y) else 0.0
        return float(ttest_ind(x, y, equal_var=False).pvalue)
    except Exception:
        return np.nan


def collect_group(exp_dir, variant_prefix, eval_name):
    vals = []
    for seed in (42, 43, 44):
        cands = sorted(glob.glob(str(REPO_ROOT / "logs" / "rsl_rl" / exp_dir / f"*_{variant_prefix}_seed{seed}")))
        if not cands:
            continue
        edir = os.path.join(cands[-1], "eval_logs", eval_name)
        mpath = os.path.join(edir, "metrics.txt")
        if not os.path.exists(mpath):
            continue
        m = parse_metrics_txt(mpath)
        pmae, rt = compute_post_fault_metrics(edir)
        vals.append([m["sr"], m["cot"], m["av"], m["vm"], pmae, rt])
    return np.array(vals, dtype=float) if vals else np.empty((0, 6))


def main():
    specs = [
        ("E1_lock_knee_FR_K0", "flat_default", "fault_lock_knee"),
        ("E1_lock_knee_FR_K1", "K1",           "fault_lock_knee"),
        ("E1_lock_knee_FR_K2", "K2",           "fault_lock_knee"),
        ("E1_lock_knee_FR_K4", "K4",           "fault_lock_knee"),
        ("E2_lock_knee_RL_K1", "K1",           "fault_lock_knee_RL"),
        ("E3_sensor_bias3_K1", "K1",           "fault_sensor_bias3"),
        ("E4_torque_scale50",  "K1",           "fault_torque_loss"),
        ("E4_torque_scale25",  "K1",           "fault_torque_loss_25"),
        ("E4_torque_scale00",  "K1",           "fault_torque_loss_00"),
    ]
    print("=" * 136)
    print("JOURNAL SUPPLEMENT SUMMARY (E1-E4): CPG-RL vs DM2-CPG-RL (Mean +- Std, Welch p-value on Survival)")
    print("=" * 136)
    print(f"{'Experiment':<20} | {'Method':<7} | {'N':<2} | {'Success (%)':<14} | {'CoT':<13} | {'AngVel':<13} | {'PostMAE':<13} | {'RecTime(s)':<12} | {'p(SR)':<8}")
    print("-" * 136)
    out_rows = []
    for label, tag, ename in specs:
        cpg_arr = collect_group("cpg_unitree_a1_flat", f"cpg_{tag}", ename)
        dm2_arr = collect_group("dm2_cpg_unitree_a1_flat", f"dm2_{tag}", ename)
        p_sr = welch_p(cpg_arr[:, 0], dm2_arr[:, 0]) if (len(cpg_arr) and len(dm2_arr)) else np.nan
        for mname, arr in [("CPG", cpg_arr), ("DM2", dm2_arr)]:
            if len(arr) == 0:
                continue
            mean = [np.nanmean(arr[:, j]) if np.any(~np.isnan(arr[:, j])) else np.nan for j in range(6)]
            std = [np.nanstd(arr[:, j]) if np.any(~np.isnan(arr[:, j])) else np.nan for j in range(6)]
            p_str = f"{p_sr:.4f}" if (mname == "DM2" and not np.isnan(p_sr)) else ""
            print(
                f"{label:<20} | {mname:<7} | {len(arr):<2} | "
                f"{mean[0]:6.2f}+-{std[0]:5.2f} | {mean[1]:5.3f}+-{std[1]:5.3f} | "
                f"{mean[2]:5.3f}+-{std[2]:5.3f} | {mean[4]:5.3f}+-{std[4]:5.3f} | "
                f"{mean[5]:5.3f}+-{std[5]:4.2f} | {p_str:<8}"
            )
            out_rows.append({
                "Experiment": label, "Method": mname, "N": len(arr),
                "Success_mean": mean[0], "Success_std": std[0],
                "CoT_mean": mean[1], "CoT_std": std[1],
                "AngVel_mean": mean[2], "AngVel_std": std[2],
                "VelMAE_mean": mean[3], "VelMAE_std": std[3],
                "PostMAE_mean": mean[4], "PostMAE_std": std[4],
                "RecTime_mean": mean[5], "RecTime_std": std[5],
                "Welch_p_SR": p_sr if mname == "DM2" else np.nan,
            })
    out_csv = TABLES_DIR / "supplement_fault_summary.csv"
    if out_rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\n[INFO] Saved {out_csv}")


if __name__ == "__main__":
    main()
