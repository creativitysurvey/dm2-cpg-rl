"""Generate all 6 publication-quality vector figures for DM2-CPG-RL (P0 visual polish)."""
import glob
import os
import struct
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.8,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.6,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "lines.linewidth": 1.65,
})

ROOT = str(Path(__file__).resolve().parents[2])
OUT_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)
DM2_LBL = r"$\mathrm{DM}^2$-CPG-RL"


def _read_varint(buf, pos):
    res, shift = 0, 0
    while True:
        b = buf[pos]; pos += 1
        res |= (b & 0x7F) << shift
        if not (b & 0x80):
            return res, pos
        shift += 7


def _parse_proto_fields(buf):
    pos, n, fields = 0, len(buf), []
    while pos < n:
        key, pos = _read_varint(buf, pos)
        fnum, wtype = key >> 3, key & 7
        if wtype == 0:
            val, pos = _read_varint(buf, pos)
        elif wtype == 1:
            val = buf[pos:pos + 8]; pos += 8
        elif wtype == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos:pos + length]; pos += length
        elif wtype == 5:
            val = buf[pos:pos + 4]; pos += 4
        else:
            break
        fields.append((fnum, wtype, val))
    return fields


def parse_tfevents_scalars(filepath):
    scalars = {}
    data = open(filepath, "rb").read()
    pos, n = 0, len(data)
    while pos + 12 <= n:
        length = struct.unpack_from("<Q", data, pos)[0]
        pos += 12
        if pos + length + 4 > n:
            break
        record = data[pos:pos + length]
        pos += length + 4
        step, summary_bytes = 0, None
        for fnum, wtype, val in _parse_proto_fields(record):
            if fnum == 2 and wtype == 0:
                step = val
            elif fnum == 5 and wtype == 2:
                summary_bytes = val
        if summary_bytes is None:
            continue
        for fnum, wtype, val in _parse_proto_fields(summary_bytes):
            if fnum == 1 and wtype == 2:
                tag, simple_val = None, None
                for vfnum, vwtype, vval in _parse_proto_fields(val):
                    if vfnum == 1 and vwtype == 2:
                        tag = vval.decode("utf-8", errors="ignore")
                    elif vfnum == 2 and vwtype == 5:
                        simple_val = struct.unpack("<f", vval)[0]
                if tag is not None and simple_val is not None:
                    scalars.setdefault(tag, []).append((step, simple_val))
    return scalars


def get_latest_run(exp_dir, suffix):
    cands = sorted(glob.glob(os.path.join(ROOT, "logs", "rsl_rl", exp_dir, f"*_{suffix}")))
    return cands[-1] if cands else None


def load_run_scalars(run_dir):
    if not run_dir:
        return {}
    merged = {}
    for ef in sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))):
        for k, v in parse_tfevents_scalars(ef).items():
            merged.setdefault(k, []).extend(v)
    for k in merged:
        merged[k] = sorted(merged[k], key=lambda x: x[0])
    return merged


def smooth_curve(y, w=9):
    if len(y) < w:
        return y
    kernel = np.ones(w) / w
    return np.convolve(np.concatenate([np.full(w // 2, y[0]), y, np.full(w - 1 - w // 2, y[-1])]), kernel, mode="valid")


def plot_training_curves():
    groups = [
        ("cpg_unitree_a1_flat", "cpg_K1", "Centralized CPG-RL ($K=1$)", "#D62728", "-"),
        ("dm2_cpg_unitree_a1_flat", "dm2_K1", f"{DM2_LBL} ($K=1$)", "#1F77B4", "-"),
        ("dm2_cpg_unitree_a1_flat", "dm2_K2", f"{DM2_LBL} ($K=2$)", "#2CA02C", "--"),
        ("dm2_cpg_unitree_a1_flat", "dm2_flat_default", f"{DM2_LBL} ($K=0$)", "#9467BD", ":"),
    ]
    grid_iters = np.linspace(0, 999, 250)
    trans_m = grid_iters * 4096 * 48 / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2), constrained_layout=True)

    for exp_dir, prefix, label, color, ls in groups:
        curves = []
        for seed in (42, 43, 44):
            sc = load_run_scalars(get_latest_run(exp_dir, f"{prefix}_seed{seed}"))
            tag = "Train/mean_reward" if "Train/mean_reward" in sc else next((k for k in sc if "mean_reward" in k.lower()), None)
            if tag and len(sc[tag]) > 5:
                pts = np.array(sc[tag], dtype=float)
                curves.append(smooth_curve(np.interp(grid_iters, pts[:, 0], pts[:, 1]), w=7))
        if curves:
            arr = np.vstack(curves)
            m, s = np.mean(arr, axis=0), np.std(arr, axis=0)
            for ax in axes:
                ax.plot(trans_m, m, color=color, linestyle=ls, label=label)
                ax.fill_between(trans_m, m - s, m + s, color=color, alpha=0.14)

    axes[0].set_xlim(0, trans_m[-1]); axes[0].set_ylim(0, 58.0)
    axes[0].set_xlabel("Environment Transitions (Millions)"); axes[0].set_ylabel("Mean Episode Reward")
    axes[0].set_title("(a) Full PPO Convergence (1000 Iterations)")
    axes[0].legend(loc="lower right", framealpha=0.95)

    axes[1].set_xlim(0, 45.0); axes[1].set_ylim(0, 58.0)
    axes[1].set_xlabel("Environment Transitions (Millions)"); axes[1].set_ylabel("Mean Episode Reward")
    axes[1].set_title("(b) Early-Stage Convergence Zoom (0–45M)")
    axes[1].legend(loc="lower right", framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "fig_training_curves.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")


def plot_coupling_tradeoff():
    x_pos = np.arange(4)
    flat_cpg_av, flat_dm2_av = [0.223, 0.238, 0.214, 0.218], [0.351, 0.278, 0.258, 0.248]
    mild_dm2_av, mod_dm2_av = [0.408, 0.348, 0.341, 0.318], [0.545, 0.506, 0.508, 0.482]
    flat_cpg_cot, flat_dm2_cot = [0.757, 0.841, 0.848, 0.821], [0.963, 0.884, 0.896, 0.960]
    mod_cpg_cot, mod_dm2_cot = [1.008, 1.184, 1.076, 1.082], [1.201, 1.143, 1.135, 1.193]
    flat_cpg_vm, flat_dm2_vm = [0.082, 0.082, 0.087, 0.081], [0.139, 0.105, 0.103, 0.127]
    mod_cpg_vm, mod_dm2_vm = [0.228, 0.277, 0.215, 0.223], [0.311, 0.273, 0.264, 0.268]
    mod_cpg_sr, mod_cpg_s = np.array([99.99, 96.47, 99.98, 99.95]), np.array([0.03, 4.98, 0.04, 0.07])
    mod_dm2_sr, mod_dm2_s = np.array([99.62, 99.25, 99.97, 98.30]), np.array([0.26, 1.02, 0.05, 2.33])

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), constrained_layout=True)

    ax = axes[0, 0]
    ax.plot(x_pos, flat_dm2_av, "-o", color="#1F77B4", label=f"{DM2_LBL} (Flat)")
    ax.plot(x_pos, flat_cpg_av, "--s", color="#D62728", label="CPG-RL (Flat)")
    ax.plot(x_pos, mild_dm2_av, "-^", color="#2CA02C", label=f"{DM2_LBL} (Mild)")
    ax.plot(x_pos, mod_dm2_av, "-D", color="#9467BD", label=f"{DM2_LBL} (Moderate)")
    ax.set_xticks(x_pos); ax.set_xticklabels(["$K=0$", "$K=1$", "$K=2$", "$K=4$"])
    ax.set_ylim(0.18, 0.65)
    ax.set_ylabel("Base Angular Velocity (rad/s)"); ax.set_title("(a) Body Angular Velocity Jitter vs. Coupling")
    ax.legend(ncol=2, loc="upper right", framealpha=0.95)

    ax = axes[0, 1]
    ax.axvspan(0.7, 2.3, color="#2CA02C", alpha=0.08, label="Optimal Regime")
    ax.plot(x_pos, flat_dm2_cot, "-o", color="#1F77B4", label=f"{DM2_LBL} (Flat)")
    ax.plot(x_pos, flat_cpg_cot, "--s", color="#D62728", label="CPG-RL (Flat)")
    ax.plot(x_pos, mod_dm2_cot, "-D", color="#17BECF", label=f"{DM2_LBL} (Moderate)")
    ax.plot(x_pos, mod_cpg_cot, "--v", color="#FF7F0E", label="CPG-RL (Moderate)")
    ax.set_xticks(x_pos); ax.set_xticklabels(["$K=0$", "$K=1$", "$K=2$", "$K=4$"])
    ax.set_ylim(0.72, 1.38)
    ax.set_ylabel("Cost of Transport (CoT)"); ax.set_title("(b) Energetic Efficiency (Non-Monotonic Optimum)")
    ax.legend(ncol=2, loc="upper right", framealpha=0.95)

    ax = axes[1, 0]
    ax.axvspan(0.7, 2.3, color="#2CA02C", alpha=0.08)
    ax.plot(x_pos, flat_dm2_vm, "-o", color="#1F77B4", label=f"{DM2_LBL} (Flat)")
    ax.plot(x_pos, flat_cpg_vm, "--s", color="#D62728", label="CPG-RL (Flat)")
    ax.plot(x_pos, mod_dm2_vm, "-D", color="#17BECF", label=f"{DM2_LBL} (Moderate)")
    ax.plot(x_pos, mod_cpg_vm, "--v", color="#FF7F0E", label="CPG-RL (Moderate)")
    ax.set_xticks(x_pos); ax.set_xticklabels(["$K=0$", "$K=1$", "$K=2$", "$K=4$"])
    ax.set_ylim(0.06, 0.39)
    ax.set_ylabel("Velocity Tracking MAE (m/s)"); ax.set_title("(c) Velocity Tracking Error Across Coupling")
    ax.legend(ncol=2, loc="upper right", framealpha=0.95)

    ax = axes[1, 1]
    cpg_hi = np.minimum(mod_cpg_s, 100.0 - mod_cpg_sr)
    dm2_hi = np.minimum(mod_dm2_s, 100.0 - mod_dm2_sr)
    ax.axvspan(0.7, 2.3, color="#2CA02C", alpha=0.08, label="Intermediate Coupling")
    ax.errorbar(x_pos - 0.06, mod_cpg_sr, yerr=[mod_cpg_s, cpg_hi], fmt="--s", color="#D62728", capsize=4, label="CPG-RL (Moderate, $N=9$)")
    ax.errorbar(x_pos + 0.06, mod_dm2_sr, yerr=[mod_dm2_s, dm2_hi], fmt="-o", color="#1F77B4", capsize=4, label=f"{DM2_LBL} (Moderate, $N=9$)")
    ax.set_xticks(x_pos); ax.set_xticklabels(["$K=0$", "$K=1$", "$K=2$", "$K=4$"])
    ax.set_ylim(90.5, 101.2)
    ax.set_ylabel("Episode Survival Rate (%)"); ax.set_title("(d) Zero-Shot Moderate-Terrain Survival (1–6 cm)")
    ax.legend(loc="lower right", framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "fig_coupling_tradeoff.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")


def plot_coupling_fault_matrix():
    x_k = np.arange(4)
    cpg_sr, cpg_sd = np.array([44.73, 25.36, 36.69, 61.95]), np.array([35.89, 33.19, 36.38, 40.20])
    dm2_sr, dm2_sd = np.array([31.71, 98.05, 96.78, 92.64]), np.array([39.92,  2.76,  2.40, 10.34])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.6), constrained_layout=True)

    ax = axes[0]
    ax.axvspan(0.7, 2.3, color="#2CA02C", alpha=0.10, label="Optimal ($K \\in \\{1,2\\}$)")
    cpg_lo, cpg_hi = np.minimum(cpg_sd, cpg_sr), np.minimum(cpg_sd, 100.0 - cpg_sr)
    dm2_lo, dm2_hi = np.minimum(dm2_sd, dm2_sr), np.minimum(dm2_sd, 100.0 - dm2_sr)
    ax.errorbar(x_k - 0.06, cpg_sr, yerr=[cpg_lo, cpg_hi], fmt="--s", color="#D62728", capsize=4, label="Centralized CPG-RL")
    ax.errorbar(x_k + 0.06, dm2_sr, yerr=[dm2_lo, dm2_hi], fmt="-o", color="#1F77B4", capsize=4, label=DM2_LBL)
    ax.annotate("Coupled FR $K\\in\\{1,2\\}$\n$+66.4$ pp ($p=0.0083$)", xy=(1.5, 97.4), xytext=(1.3, 66),
                ha="center", fontsize=7.8, arrowprops=dict(arrowstyle="->", color="#1F77B4", lw=1.0),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1F77B4", alpha=0.95))
    ax.set_xticks(x_k); ax.set_xticklabels(["$K=0$\n(Uncoupled)", "$K=1$", "$K=2$", "$K=4$\n(Stiff)"])
    ax.set_ylim(0, 110); ax.set_ylabel("Survival Rate Under FR Knee Lock (%)")
    ax.set_title("(a) Memory Isolation + Kuramoto Coupling Synergy")
    ax.legend(loc="lower right", framealpha=0.95)

    ax = axes[1]
    cats = ["FR Lock\n($K=1$)", "RL Lock\n($K=1$)", "Pooled Coupled\n($N=12$)", "Bias $+3.0$ rad\n($K=1$)"]
    x_c = np.arange(len(cats)); w = 0.34
    c_vals, d_vals = [25.36, 9.28, 33.32, 0.00], [98.05, 96.81, 96.07, 11.56]
    b1 = ax.bar(x_c - w/2, c_vals, width=w, color="#D62728", alpha=0.80, label="Centralized CPG-RL")
    b2 = ax.bar(x_c + w/2, d_vals, width=w, color="#1F77B4", alpha=0.88, label=DM2_LBL)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4)
    ax.text(1.0 + w/2, 108.0, "$p=0.0002$", ha="center", fontsize=7.6, fontweight="bold", color="#1F77B4")
    ax.text(2.0 + w/2, 108.0, "$p=0.00015$", ha="center", fontsize=7.6, fontweight="bold", color="#1F77B4")
    ax.set_xticks(x_c); ax.set_xticklabels(cats)
    ax.set_ylim(0, 132)
    ax.set_ylabel("Episode Survival Rate (%)")
    ax.set_title("(b) Cross-Limb Generalization & Extreme Bias")
    ax.legend(loc="upper center", ncol=2, framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "fig_coupling_fault_matrix.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")


def load_fault_timeseries(exp_dir, prefix, eval_name, t_start=300, t_end=1500):
    surv_c, vel_c, ang_c = [], [], []
    for seed in (42, 43, 44):
        rdir = get_latest_run(exp_dir, f"{prefix}_seed{seed}")
        edir = os.path.join(rdir, "eval_logs", eval_name) if rdir else ""
        if not os.path.exists(os.path.join(edir, "death_status.npy")):
            continue
        died = np.load(os.path.join(edir, "death_status.npy"))[:, 0, :]
        cmd = np.load(os.path.join(edir, "command.npy"))
        vel = np.load(os.path.join(edir, "base_tracked_velocity.npy"))
        ang = np.load(os.path.join(edir, "base_angular_velocity.npy"))
        T = min(died.shape[-1], t_end)
        alive = ~np.maximum.accumulate(died[:, :T].astype(bool), axis=1)
        surv_c.append(100.0 * np.mean(alive[:, t_start:T], axis=0))
        v_err = np.linalg.norm(vel[:, 0:2, t_start:T] - cmd[:, 0:2, t_start:T], axis=1)
        a_nrm = np.linalg.norm(ang[:, 0:3, t_start:T], axis=1)
        asl = alive[:, t_start:T]
        vel_c.append(smooth_curve(np.array([np.mean(v_err[asl[:, k], k]) if np.any(asl[:, k]) else np.nan for k in range(asl.shape[1])]), w=11))
        ang_c.append(smooth_curve(np.array([np.mean(a_nrm[asl[:, k], k]) if np.any(asl[:, k]) else np.nan for k in range(asl.shape[1])]), w=11))
    t_sec = np.arange(t_start, t_start + len(surv_c[0])) * 0.01
    return t_sec, np.vstack(surv_c), np.vstack(vel_c), np.vstack(ang_c)


def plot_fault_timeseries():
    t_lk, cpg_s, cpg_v, cpg_a = load_fault_timeseries("cpg_unitree_a1_flat", "cpg_K1", "fault_lock_knee", 300, 1500)
    _,    dm2_s, dm2_v, dm2_a = load_fault_timeseries("dm2_cpg_unitree_a1_flat", "dm2_K1", "fault_lock_knee", 300, 1500)
    t_pl, _, cpg_pv, _ = load_fault_timeseries("cpg_unitree_a1_flat", "cpg_K1", "fault_push_lat", 350, 900)
    _,    _, dm2_pv, _ = load_fault_timeseries("dm2_cpg_unitree_a1_flat", "dm2_K1", "fault_push_lat", 350, 900)

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.2), constrained_layout=True)

    def _band(ax, t, arr, color, label, ls="-", clip=None, seeds=False):
        m, s = np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)
        lo, hi = m - s, m + s
        if clip is not None:
            lo, hi = np.clip(lo, clip[0], clip[1]), np.clip(hi, clip[0], clip[1])
        if seeds:
            for row in arr:
                ax.plot(t, row, color=color, linestyle=ls, linewidth=0.75, alpha=0.35)
        ax.plot(t, m, color=color, linestyle=ls, label=label)
        ax.fill_between(t, lo, hi, color=color, alpha=0.14)

    ax = axes[0, 0]
    _band(ax, t_lk, cpg_s, "#D62728", "Centralized CPG-RL ($K=1$)", "--", clip=(0, 100), seeds=True)
    _band(ax, t_lk, dm2_s, "#1F77B4", f"{DM2_LBL} ($K=1$)", "-", clip=(0, 100), seeds=True)
    ax.axvline(5.0, color="black", linestyle=":", lw=1.3, label="Fault Onset ($t=5.0$ s)")
    ax.set_ylim(0, 106); ax.set_xlabel("Time (s)"); ax.set_ylabel("Active Survival Fraction (%)")
    ax.set_title("(a) FR Knee Lock: Survival Trajectory (3 Seeds + Mean)")
    ax.legend(loc="lower left", framealpha=0.95)

    ax = axes[0, 1]
    _band(ax, t_lk, cpg_v, "#D62728", "Centralized CPG-RL ($K=1$)", "--", clip=(0, None))
    _band(ax, t_lk, dm2_v, "#1F77B4", f"{DM2_LBL} ($K=1$)", "-", clip=(0, None))
    ax.axvline(5.0, color="black", linestyle=":", lw=1.3, label="Fault Onset ($t=5.0$ s)")
    ax.axhline(0.20, color="#2CA02C", linestyle="-.", lw=1.1, label="Recovery Band (0.20 m/s)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Planar Velocity Error Norm (m/s)")
    ax.set_title("(b) FR Knee Lock: Velocity Error (Surviving Robots)")
    ax.legend(loc="upper right", framealpha=0.95)

    ax = axes[1, 0]
    _band(ax, t_lk, cpg_a, "#D62728", "Centralized CPG-RL ($K=1$)", "--", clip=(0, None))
    _band(ax, t_lk, dm2_a, "#1F77B4", f"{DM2_LBL} ($K=1$)", "-", clip=(0, None))
    ax.axvline(5.0, color="black", linestyle=":", lw=1.3, label="Fault Onset ($t=5.0$ s)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Base Angular Velocity Norm (rad/s)")
    ax.set_title("(c) FR Knee Lock: Trunk Angular Disturbance Rejection")
    ax.legend(loc="upper right", framealpha=0.95)

    ax = axes[1, 1]
    _band(ax, t_pl, cpg_pv, "#D62728", "Centralized CPG-RL (RecTime 0.622 s)", "--", clip=(0, None))
    _band(ax, t_pl, dm2_pv, "#1F77B4", f"{DM2_LBL} (RecTime 0.476 s)", "-", clip=(0, None))
    ax.axvline(5.0, color="black", linestyle=":", lw=1.3, label="1.0 m/s Lateral Impulse")
    ax.axhline(0.20, color="#2CA02C", linestyle="-.", lw=1.1, label="Recovery Band (0.20 m/s)")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Planar Velocity Error Norm (m/s)")
    ax.set_title("(d) Lateral Push (1.0 m/s): Transient Velocity Recovery")
    ax.legend(loc="upper right", framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "fig_fault_recovery_timeseries.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")


def plot_contact_gait_raster():
    dm2_dir = os.path.join(get_latest_run("dm2_cpg_unitree_a1_flat", "dm2_K1_seed42"), "eval_logs", "fault_lock_knee")
    cpg_dir = os.path.join(get_latest_run("cpg_unitree_a1_flat", "cpg_K1_seed42"), "eval_logs", "fault_lock_knee")

    dm2_ct = (np.load(os.path.join(dm2_dir, "feet_contacts.npy")) > 0.5)
    dm2_died = np.load(os.path.join(dm2_dir, "death_status.npy"))[:, 0, :]
    cpg_ct = (np.load(os.path.join(cpg_dir, "feet_contacts.npy")) > 0.5)
    cpg_died = np.load(os.path.join(cpg_dir, "death_status.npy"))[:, 0, :]

    dm2_id = int(np.where(~dm2_died.any(axis=1))[0][0])
    cpg_first_dead = np.where(cpg_died.any(axis=1), np.argmax(cpg_died, axis=1), 3000)
    cpg_cands = np.where((cpg_first_dead >= 600) & (cpg_first_dead <= 780))[0]
    cpg_id = int(cpg_cands[0]) if len(cpg_cands) > 0 else int(np.argmin(cpg_first_dead))
    cpg_fall_t = cpg_first_dead[cpg_id] * 0.01

    # Pool all 3 training seeds for panel (c) population-mean stance duty factor
    pre_all, post_all = [], []
    for seed in (42, 43, 44):
        sdir = os.path.join(get_latest_run("dm2_cpg_unitree_a1_flat", f"dm2_K1_seed{seed}"), "eval_logs", "fault_lock_knee")
        ct_s = (np.load(os.path.join(sdir, "feet_contacts.npy")) > 0.5)
        d_s = np.load(os.path.join(sdir, "death_status.npy"))[:, 0, :]
        alive_s = np.where(~d_s.any(axis=1))[0]
        pre_all.append(np.mean(ct_s[alive_s, :, 300:500], axis=2))
        post_all.append(np.mean(ct_s[alive_s, :, 600:1200], axis=2))
    pre_mat, post_mat = np.vstack(pre_all), np.vstack(post_all)
    n_surv_total = len(pre_mat)
    pre_df, post_df = np.mean(pre_mat, axis=0), np.mean(post_mat, axis=0)

    t0, t1 = 350, 900
    t_sec = np.arange(t0, t1) * 0.01
    legs = ["FL", "FR (Locked)", "RL", "RR"]
    colors = ["#1F77B4", "#D62728", "#2CA02C", "#FF7F0E"]

    fig = plt.figure(figsize=(10.4, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.52, 1.0])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[1, 0], sharex=ax1)
    ax3 = fig.add_subplot(gs[:, 1])

    def _draw_raster(ax, ct_mat, title, fall_t=None):
        for i in range(4):
            y_base = 3 - i
            c = ct_mat[i, t0:t1].astype(float)
            if fall_t is not None:
                c[t_sec >= fall_t] = 0.0
            ax.fill_between(t_sec, y_base - 0.32, y_base + 0.32, where=(c > 0.5), step="mid", color=colors[i], alpha=0.82)
        ax.axvline(5.0, color="black", linestyle=":", lw=1.4)
        if fall_t is not None and fall_t < t_sec[-1]:
            ax.axvline(fall_t, color="#D62728", linestyle="--", lw=1.3)
            ax.axvspan(fall_t, t_sec[-1], color="#D62728", alpha=0.10)
            ax.text(fall_t + 0.08, 1.5, f"Collapse\n($t={fall_t:.2f}$ s)", color="#A00000", fontsize=7.8, fontweight="bold")
        ax.set_yticks([3, 2, 1, 0]); ax.set_yticklabels(legs)
        ax.set_ylim(-0.6, 3.6); ax.set_xlim(t_sec[0], t_sec[-1])
        ax.set_title(title)

    _draw_raster(ax1, cpg_ct[cpg_id], "(a) Centralized CPG-RL ($K=1$): Contact Collapse After FR Lock", fall_t=cpg_fall_t)
    _draw_raster(ax2, dm2_ct[dm2_id], f"(b) {DM2_LBL} ($K=1$): Spontaneous Rhythmic Rebalancing After FR Lock")
    ax2.set_xlabel("Time (s)  [FR Knee Lock Injected at $t=5.0$ s]")

    x_l = np.arange(4); w = 0.36
    b1 = ax3.bar(x_l - w/2, pre_df, width=w, color="#7F7F7F", alpha=0.80, label="Pre-Fault (3–5 s)")
    b2 = ax3.bar(x_l + w/2, post_df, width=w, color="#1F77B4", alpha=0.88, label="Post-Fault (6–12 s)")
    for i in range(4):
        ax3.text(x_l[i] - w/2, pre_df[i] + 0.012, f"{pre_df[i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#444444")
        ax3.text(x_l[i] + w/2, post_df[i] + 0.012, f"{post_df[i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#0B4F8A", fontweight="bold")
    ax3.set_xticks(x_l); ax3.set_xticklabels(["FL", "FR\n(Locked)", "RL", "RR"])
    ax3.set_ylim(0, 0.78)
    ax3.set_ylabel("Population Mean Stance Duty Factor")
    ax3.set_title(f"(c) {DM2_LBL} Support Load Shift\n(3 Seeds, $N={n_surv_total}$ Survivors)", pad=8)
    ax3.legend(loc="upper right", framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "fig_contact_gait_raster.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path} (N_surv={n_surv_total}, pre_df={np.round(pre_df,3)}, post_df={np.round(post_df,3)})")


def plot_gait_kinematics():
    terrains = ["Flat", "Mild", "Moderate", "Rough"]
    x = np.arange(len(terrains))
    cpg_cl, dm2_cl = [11.99, 14.02, 15.61, 18.84], [11.15, 13.21, 14.85, 18.17]
    cpg_fr, dm2_fr = [2.71, 2.75, 3.00, 4.19], [2.98, 3.02, 3.31, 4.03]
    cpg_df, dm2_df = [0.487, 0.489, 0.484, 0.378], [0.491, 0.488, 0.477, 0.369]

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3), constrained_layout=True)
    w = 0.34
    axes[0].bar(x - w/2, cpg_cl, width=w, color="#D62728", alpha=0.82, label="CPG-RL ($K=1$)")
    axes[0].bar(x + w/2, dm2_cl, width=w, color="#1F77B4", alpha=0.86, label=f"{DM2_LBL} ($K=1$)")
    axes[0].axhline(6.51, color="#555555", linestyle="--", lw=1.3, label="Direct-RL Flat (6.51 cm)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(terrains); axes[0].set_ylim(0, 23.8)
    axes[0].set_ylabel("Swing Foot Clearance (cm)"); axes[0].set_title("(a) Foot Clearance Adaptation")
    axes[0].legend(loc="upper left", fontsize=7.4, framealpha=0.95)

    axes[1].plot(x, cpg_fr, "--s", color="#D62728", label="CPG-RL ($K=1$)")
    axes[1].plot(x, dm2_fr, "-o", color="#1F77B4", label=f"{DM2_LBL} ($K=1$)")
    axes[1].axhline(2.05, color="#555555", linestyle="--", lw=1.3, label="Direct-RL Flat (2.05 Hz)")
    axes[1].set_xticks(x); axes[1].set_xticklabels(terrains); axes[1].set_ylim(1.9, 4.6)
    axes[1].set_ylabel("Stepping Frequency (Hz)"); axes[1].set_title("(b) Emergent Cadence Scaling")
    axes[1].legend(loc="upper left", fontsize=7.4, framealpha=0.95)

    axes[2].plot(x, cpg_df, "--s", color="#D62728", label="CPG-RL ($K=1$)")
    axes[2].plot(x, dm2_df, "-o", color="#1F77B4", label=f"{DM2_LBL} ($K=1$)")
    axes[2].axhline(0.600, color="#555555", linestyle="--", lw=1.3, label="Direct-RL Flat (0.600)")
    axes[2].set_xticks(x); axes[2].set_xticklabels(terrains); axes[2].set_ylim(0.32, 0.65)
    axes[2].set_ylabel("Stance Duty Factor"); axes[2].set_title("(c) Trot Duty Factor Preservation")
    axes[2].legend(loc="lower left", fontsize=7.4, framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "fig_gait_kinematics.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")



def plot_p2_ablation_stress():
    """Generate Fig. 11: P2-C modular memory ablation (N=3) and P2-A/B N=5 Sim2Real stress."""
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7), constrained_layout=True)

    # Panel (a): 3-way Modular Memory Ablation at K=1, N=3
    ax = axes[0]
    cats = ["FR Lock", "RL Lock", "75% Torque\nLoss", "S1: Delay+\nIMU+Lock", "S2: +0.8 m/s\nPush"]
    x = np.arange(len(cats))
    w = 0.26
    cpg_m = np.array([25.36, 9.28, 100.00, 85.61, 80.40])
    cpg_s = np.array([33.19, 6.35,   0.00, 10.58, 14.77])
    mlp_m = np.array([88.41, 74.22, 57.23, 71.06, 71.22])
    mlp_s = np.array([ 9.61, 25.35, 40.28, 18.81, 18.83])
    dm2_m = np.array([98.05, 96.81, 99.93, 85.38, 83.50])
    dm2_s = np.array([ 2.76,  4.51,  0.09, 11.51, 13.99])

    cap = lambda m, s: [np.minimum(s, m), np.minimum(s, 100.0 - m)]
    ax.bar(x - w, cpg_m, width=w, yerr=cap(cpg_m, cpg_s), capsize=2.5, color="#D62728", alpha=0.80, label="Centralized CPG-RL")
    ax.bar(x,     mlp_m, width=w, yerr=cap(mlp_m, mlp_s), capsize=2.5, color="#FF7F0E", alpha=0.85, label="DM$^2$-MLP (411k, No Memory)")
    ax.bar(x + w, dm2_m, width=w, yerr=cap(dm2_m, dm2_s), capsize=2.5, color="#1F77B4", alpha=0.88, label=f"{DM2_LBL} (395k)")
    ax.text(2.0, 6.0, "57.2%", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#9C3F00",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#FF7F0E", alpha=0.96))
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0, 128); ax.set_ylabel("Episode Survival Rate (%)")
    ax.set_title("(a) Parameter-Matched Modular Memory Ablation ($K=1$, $N=3$)")
    ax.legend(loc="upper center", ncol=3, fontsize=6.5, framealpha=0.95, columnspacing=0.6, handlelength=1.3)

    # Panel (b): N=5 Replication & Sim-to-Real Post-Fault Tracking Error (K=1)
    ax = axes[1]
    cats_b = ["FR Lock\n($N=5$)", "S1: 10 ms Delay\n+IMU+Lock ($N=5$)", "S2: +0.8 m/s\nPush ($N=5$)"]
    xb = np.arange(len(cats_b)); wb = 0.32
    cpg_mae = np.array([0.245, 0.221, 0.218]); cpg_ms = np.array([0.041, 0.084, 0.080])
    dm2_mae = np.array([0.112, 0.113, 0.116]); dm2_ms = np.array([0.060, 0.042, 0.041])
    ax.bar(xb - wb/2, cpg_mae, width=wb, yerr=cpg_ms, capsize=3, color="#D62728", alpha=0.80, label="Centralized CPG-RL")
    ax.bar(xb + wb/2, dm2_mae, width=wb, yerr=dm2_ms, capsize=3, color="#1F77B4", alpha=0.88, label=DM2_LBL)
    drops = ["-54.3%\n($p=0.008$)", "-48.9%", "-46.8%"]
    srs   = ["SR: 80.3% vs 16.1%\n($p=0.025$, $g=+1.59$)", "SR: 77.6% vs 67.7%\nCoT: -18.7%", "SR: 76.5% vs 62.6%\nCoT: -16.6%"]
    for i in range(len(xb)):
        ax.text(xb[i] + wb/2, dm2_mae[i] + dm2_ms[i] + 0.008, drops[i], ha="center", va="bottom",
                fontsize=7.2, fontweight="bold", color="#0B4F8A")
        ax.text(xb[i], 0.335, srs[i], ha="center", va="bottom", fontsize=6.9,
                bbox=dict(boxstyle="round,pad=0.2", fc="#F4F8FC", ec="#B8CDE0", alpha=0.94))
    ax.set_xticks(xb); ax.set_xticklabels(cats_b, fontsize=7.8)
    ax.set_ylim(0, 0.48); ax.set_ylabel("Post-Fault Velocity MAE (m/s) $\\downarrow$")
    ax.set_title("(b) Five-Seed Replication & Sim-to-Real Stress ($K=1$)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, framealpha=0.95)

    out_path = os.path.join(OUT_DIR, "fig_p2_ablation_stress.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out_path}")


if __name__ == "__main__":
    if os.path.isdir(os.path.join(ROOT, "logs", "rsl_rl")):
        plot_training_curves()
        plot_fault_timeseries()
        plot_contact_gait_raster()
    plot_coupling_tradeoff()
    plot_coupling_fault_matrix()
    plot_gait_kinematics()
    plot_p2_ablation_stress()
    print(f"[DONE] All 7 polished figures saved under {OUT_DIR}")
