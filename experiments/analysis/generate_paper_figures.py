import glob
import os
import struct
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "lines.linewidth": 1.8,
})

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(ROOT, "paper", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def _read_varint(buf, pos):
    res, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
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
            val = buf[pos:pos + 8]
            pos += 8
        elif wtype == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos:pos + length]
            pos += length
        elif wtype == 5:
            val = buf[pos:pos + 4]
            pos += 4
        else:
            break
        fields.append((fnum, wtype, val))
    return fields


def parse_tfevents_scalars(filepath):
    scalars = {}
    with open(filepath, "rb") as f:
        data = f.read()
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
    ev_files = sorted(glob.glob(os.path.join(run_dir, "events.out.tfevents.*")))
    merged = {}
    for ef in ev_files:
        sc = parse_tfevents_scalars(ef)
        for k, v in sc.items():
            merged.setdefault(k, []).extend(v)
    for k in merged:
        merged[k] = sorted(merged[k], key=lambda x: x[0])
    return merged


def smooth_curve(y, w=9):
    if len(y) < w:
        return y
    kernel = np.ones(w) / w
    pad_l = np.full(w // 2, y[0])
    pad_r = np.full(w - 1 - w // 2, y[-1])
    return np.convolve(np.concatenate([pad_l, y, pad_r]), kernel, mode="valid")


# ==================== FIGURE 1: Real Training Curves ====================
def plot_training_curves():
    groups = [
        ("cpg_unitree_a1_flat", "cpg_K1", "Centralized CPG-RL (K=1)", "#D62728", "-"),
        ("dm2_cpg_unitree_a1_flat", "dm2_K1", "$\mathrm{DM}^2$-CPG-RL (K=1)", "#1F77B4", "-"),
        ("dm2_cpg_unitree_a1_flat", "dm2_K2", "$\mathrm{DM}^2$-CPG-RL (K=2)", "#2CA02C", "--"),
        ("dm2_cpg_unitree_a1_flat", "dm2_flat_default", "$\mathrm{DM}^2$-CPG-RL (K=0)", "#9467BD", ":"),
    ]
    grid_iters = np.linspace(0, 999, 250)
    transitions_m = grid_iters * 4096 * 48 / 1e6  # Millions of transitions

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    metric_specs = [
        ("reward", ["Train/mean_reward", "mean_reward"], "Mean Episode Reward"),
        ("length", ["Train/mean_episode_length", "mean_episode_length"], "Mean Episode Length (steps)"),
    ]

    any_plotted = False
    for ax, (_, tag_cands, ylabel) in zip(axes, metric_specs):
        for exp_dir, prefix, label, color, ls in groups:
            seed_curves = []
            for seed in (42, 43, 44):
                rdir = get_latest_run(exp_dir, f"{prefix}_seed{seed}")
                sc = load_run_scalars(rdir)
                chosen_tag = None
                for tc in tag_cands:
                    if tc in sc:
                        chosen_tag = tc
                        break
                if chosen_tag is None:
                    for k in sc:
                        if tag_cands[1] in k.lower():
                            chosen_tag = k
                            break
                if chosen_tag and len(sc[chosen_tag]) > 5:
                    pts = np.array(sc[chosen_tag], dtype=float)
                    steps, vals = pts[:, 0], pts[:, 1]
                    interp_v = np.interp(grid_iters, steps, vals)
                    seed_curves.append(smooth_curve(interp_v, w=7))
            if seed_curves:
                any_plotted = True
                arr = np.vstack(seed_curves)
                mean_v = np.mean(arr, axis=0)
                std_v = np.std(arr, axis=0)
                ax.plot(transitions_m, mean_v, color=color, linestyle=ls, label=label)
                ax.fill_between(transitions_m, mean_v - std_v, mean_v + std_v, color=color, alpha=0.14)
        ax.set_xlabel("Environment Transitions (Millions)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, transitions_m[-1])
        ax.legend(loc="lower right", frameon=True, framealpha=0.9)

    axes[0].set_title("(a) Mean Episode Reward Across 1000 PPO Iterations")
    axes[1].set_title("(b) Mean Episode Survival Length Across Training")
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig_training_curves.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated {out_path} (found tfevents={any_plotted})")


# ==================== FIGURE 2: Coupling Trade-Off Across K in {0, 1, 2, 4} ====================
def plot_coupling_tradeoff():
    ks = np.array([0, 1, 2, 4])
    x_pos = np.arange(len(ks))

    # Verified 4096-env results (Flat N=3; Mild/Moderate N=9)
    flat_cpg_av, flat_dm2_av = [0.223, 0.238, 0.214, 0.218], [0.351, 0.278, 0.258, 0.248]
    mild_cpg_av, mild_dm2_av = [0.286, 0.323, 0.283, 0.285], [0.408, 0.348, 0.341, 0.318]
    mod_cpg_av, mod_dm2_av   = [0.430, 0.492, 0.426, 0.431], [0.545, 0.506, 0.508, 0.482]

    flat_cpg_cot, flat_dm2_cot = [0.757, 0.841, 0.848, 0.821], [0.963, 0.884, 0.896, 0.960]
    mod_cpg_cot, mod_dm2_cot   = [1.008, 1.184, 1.076, 1.082], [1.201, 1.143, 1.135, 1.193]

    flat_cpg_vm, flat_dm2_vm = [0.082, 0.082, 0.087, 0.081], [0.139, 0.105, 0.103, 0.127]
    mod_cpg_vm, mod_dm2_vm   = [0.228, 0.277, 0.215, 0.223], [0.311, 0.273, 0.264, 0.268]

    mod_cpg_sr, mod_cpg_sr_s = [99.99, 96.47, 99.98, 99.95], [0.03, 4.98, 0.04, 0.07]
    mod_dm2_sr, mod_dm2_sr_s = [99.62, 99.25, 99.97, 98.30], [0.26, 1.02, 0.05, 2.33]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))

    # (a) Body Angular Velocity Jitter
    ax = axes[0, 0]
    ax.plot(x_pos, flat_dm2_av, "-o", color="#1F77B4", label="$\mathrm{DM}^2$-CPG-RL (Flat)")
    ax.plot(x_pos, flat_cpg_av, "--s", color="#D62728", label="CPG-RL (Flat)")
    ax.plot(x_pos, mild_dm2_av, "-^", color="#2CA02C", label="$\mathrm{DM}^2$-CPG-RL (Mild)")
    ax.plot(x_pos, mod_dm2_av, "-D", color="#9467BD", label="$\mathrm{DM}^2$-CPG-RL (Moderate)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["K=0", "K=1", "K=2", "K=4"])
    ax.set_ylabel("Base Angular Velocity (rad/s)")
    ax.set_title("(a) Body Angular Velocity Jitter vs. Coupling")
    ax.legend(ncol=2, loc="best")

    # (b) Cost of Transport
    ax = axes[0, 1]
    ax.plot(x_pos, flat_dm2_cot, "-o", color="#1F77B4", label="$\mathrm{DM}^2$-CPG-RL (Flat)")
    ax.plot(x_pos, flat_cpg_cot, "--s", color="#D62728", label="CPG-RL (Flat)")
    ax.plot(x_pos, mod_dm2_cot, "-D", color="#17BECF", label="$\mathrm{DM}^2$-CPG-RL (Moderate)")
    ax.plot(x_pos, mod_cpg_cot, "--v", color="#FF7F0E", label="CPG-RL (Moderate)")
    ax.axvspan(0.7, 2.3, color="#2CA02C", alpha=0.08, label="Optimal DM2 Regime")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["K=0", "K=1", "K=2", "K=4"])
    ax.set_ylabel("Cost of Transport (CoT)")
    ax.set_title("(b) Energetic Efficiency (Non-Monotonic Optimum)")
    ax.legend(ncol=2, loc="best")

    # (c) Velocity Tracking Error
    ax = axes[1, 0]
    ax.plot(x_pos, flat_dm2_vm, "-o", color="#1F77B4", label="$\mathrm{DM}^2$-CPG-RL (Flat)")
    ax.plot(x_pos, flat_cpg_vm, "--s", color="#D62728", label="CPG-RL (Flat)")
    ax.plot(x_pos, mod_dm2_vm, "-D", color="#17BECF", label="$\mathrm{DM}^2$-CPG-RL (Moderate)")
    ax.plot(x_pos, mod_cpg_vm, "--v", color="#FF7F0E", label="CPG-RL (Moderate)")
    ax.axvspan(0.7, 2.3, color="#2CA02C", alpha=0.08)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["K=0", "K=1", "K=2", "K=4"])
    ax.set_ylabel("Velocity Tracking MAE (m/s)")
    ax.set_title("(c) Velocity Tracking Error Across Coupling Strengths")
    ax.legend(ncol=2, loc="best")

    # (d) Moderate-Terrain Survival Rate
    ax = axes[1, 1]
    cpg_hi = np.minimum(mod_cpg_sr_s, 100.0 - np.array(mod_cpg_sr))
    dm2_hi = np.minimum(mod_dm2_sr_s, 100.0 - np.array(mod_dm2_sr))
    ax.errorbar(x_pos - 0.06, mod_cpg_sr, yerr=[mod_cpg_sr_s, cpg_hi], fmt="--s", color="#D62728", capsize=4, label="CPG-RL (Moderate, N=9)")
    ax.errorbar(x_pos + 0.06, mod_dm2_sr, yerr=[mod_dm2_sr_s, dm2_hi], fmt="-o", color="#1F77B4", capsize=4, label="$\mathrm{DM}^2$-CPG-RL (Moderate, N=9)")
    ax.axvspan(0.7, 2.3, color="#2CA02C", alpha=0.08, label="Intermediate Coupling")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["K=0", "K=1", "K=2", "K=4"])
    ax.set_ylim(90.5, 101.0)
    ax.set_ylabel("Episode Survival Rate (%)")
    ax.set_title("(d) Zero-Shot Moderate-Terrain Survival (1-6 cm)")
    ax.legend(loc="lower right", framealpha=0.92)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig_coupling_tradeoff.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated {out_path}")


# ==================== FIGURE 3: Real Fault & Push Time-Series (.npy) ====================
def load_fault_timeseries(exp_dir, prefix, eval_name, t_start=300, t_end=1500):
    surv_curves, vel_err_curves, ang_vel_curves = [], [], []
    for seed in (42, 43, 44):
        rdir = get_latest_run(exp_dir, f"{prefix}_seed{seed}")
        if not rdir:
            continue
        edir = os.path.join(rdir, "eval_logs", eval_name)
        if not os.path.exists(os.path.join(edir, "death_status.npy")):
            continue
        died = np.load(os.path.join(edir, "death_status.npy"))[:, 0, :]  # [E, T]
        cmd = np.load(os.path.join(edir, "command.npy"))                 # [E, 3, T]
        vel = np.load(os.path.join(edir, "base_tracked_velocity.npy"))   # [E, 3, T]
        ang = np.load(os.path.join(edir, "base_angular_velocity.npy"))   # [E, 3, T]

        T = min(died.shape[-1], t_end)
        cum_dead = np.maximum.accumulate(died[:, :T].astype(bool), axis=1)
        alive_mask = ~cum_dead  # [E, T]

        surv_pct = 100.0 * np.mean(alive_mask[:, t_start:T], axis=0)
        surv_curves.append(surv_pct)

        # Compute velocity tracking error and angular velocity norm over currently alive robots
        v_err = np.linalg.norm(vel[:, 0:2, t_start:T] - cmd[:, 0:2, t_start:T], axis=1)
        a_norm = np.linalg.norm(ang[:, 0:3, t_start:T], axis=1)

        alive_sl = alive_mask[:, t_start:T]
        v_mean = np.array([
            np.mean(v_err[alive_sl[:, k], k]) if np.any(alive_sl[:, k]) else np.nan
            for k in range(alive_sl.shape[1])
        ])
        a_mean = np.array([
            np.mean(a_norm[alive_sl[:, k], k]) if np.any(alive_sl[:, k]) else np.nan
            for k in range(alive_sl.shape[1])
        ])
        vel_err_curves.append(smooth_curve(v_mean, w=11))
        ang_vel_curves.append(smooth_curve(a_mean, w=11))

    t_sec = np.arange(t_start, t_start + len(surv_curves[0])) * 0.01
    return t_sec, np.vstack(surv_curves), np.vstack(vel_err_curves), np.vstack(ang_vel_curves)


def plot_fault_timeseries():
    t_lk, cpg_s, cpg_v, cpg_a = load_fault_timeseries("cpg_unitree_a1_flat", "cpg_K1", "fault_lock_knee", 300, 1500)
    _,    dm2_s, dm2_v, dm2_a = load_fault_timeseries("dm2_cpg_unitree_a1_flat", "dm2_K1", "fault_lock_knee", 300, 1500)

    t_pl, cpg_ps, cpg_pv, _   = load_fault_timeseries("cpg_unitree_a1_flat", "cpg_K1", "fault_push_lat", 350, 900)
    _,    dm2_ps, dm2_pv, _   = load_fault_timeseries("dm2_cpg_unitree_a1_flat", "dm2_K1", "fault_push_lat", 350, 900)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8))

    def _plot_band(ax, t, arr, color, label, ls="-", clip_range=None, show_seeds=False):
        m = np.nanmean(arr, axis=0)
        s = np.nanstd(arr, axis=0)
        lo, hi = m - s, m + s
        if clip_range is not None:
            lo = np.clip(lo, clip_range[0], clip_range[1])
            hi = np.clip(hi, clip_range[0], clip_range[1])
        if show_seeds:
            for row in arr:
                ax.plot(t, row, color=color, linestyle=ls, linewidth=0.8, alpha=0.35)
        ax.plot(t, m, color=color, linestyle=ls, label=label)
        ax.fill_between(t, lo, hi, color=color, alpha=0.15)

    # (a) Survival over time under FR Knee Lock
    ax = axes[0, 0]
    _plot_band(ax, t_lk, cpg_s, "#D62728", "Centralized CPG-RL (K=1)", "--", clip_range=(0.0, 100.0), show_seeds=True)
    _plot_band(ax, t_lk, dm2_s, "#1F77B4", "$\mathrm{DM}^2$-CPG-RL (K=1)", "-", clip_range=(0.0, 100.0), show_seeds=True)
    ax.axvline(5.0, color="black", linestyle=":", linewidth=1.4, label="Fault Onset (t = 5.0 s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Active Survival Fraction (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(a) FR Knee Lock: Survival Trajectory (N=3 Seeds x 1024 Envs)")
    ax.legend(loc="lower right", framealpha=0.92)

    # (b) Velocity tracking error under FR Knee Lock
    ax = axes[0, 1]
    _plot_band(ax, t_lk, cpg_v, "#D62728", "Centralized CPG-RL (K=1)", "--")
    _plot_band(ax, t_lk, dm2_v, "#1F77B4", "$\mathrm{DM}^2$-CPG-RL (K=1)", "-")
    ax.axvline(5.0, color="black", linestyle=":", linewidth=1.4, label="Fault Onset (t = 5.0 s)")
    ax.axhline(0.20, color="#2CA02C", linestyle="-.", linewidth=1.1, label="Recovery Band (0.20 m/s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Planar Velocity Error Norm (m/s)")
    ax.set_title("(b) FR Knee Lock: Velocity Tracking Error (Surviving Robots)")
    ax.legend(loc="upper right")

    # (c) Angular velocity magnitude under FR Knee Lock
    ax = axes[1, 0]
    _plot_band(ax, t_lk, cpg_a, "#D62728", "Centralized CPG-RL (K=1)", "--")
    _plot_band(ax, t_lk, dm2_a, "#1F77B4", "$\mathrm{DM}^2$-CPG-RL (K=1)", "-")
    ax.axvline(5.0, color="black", linestyle=":", linewidth=1.4, label="Fault Onset (t = 5.0 s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Base Angular Velocity Norm (rad/s)")
    ax.set_title("(c) FR Knee Lock: Trunk Angular Disturbance Rejection")
    ax.legend(loc="upper right")

    # (d) Lateral Push (1.0 m/s) recovery
    ax = axes[1, 1]
    _plot_band(ax, t_pl, cpg_pv, "#D62728", "Centralized CPG-RL (RecTime 0.622 s)", "--")
    _plot_band(ax, t_pl, dm2_pv, "#1F77B4", "$\mathrm{DM}^2$-CPG-RL (RecTime 0.476 s)", "-")
    ax.axvline(5.0, color="black", linestyle=":", linewidth=1.4, label="1.0 m/s Lateral Impulse")
    ax.axhline(0.20, color="#2CA02C", linestyle="-.", linewidth=1.1, label="Recovery Band (0.20 m/s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Planar Velocity Error Norm (m/s)")
    ax.set_title("(d) Lateral Push (1.0 m/s): Transient Velocity Recovery")
    ax.legend(loc="upper right")

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig_fault_recovery_timeseries.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated {out_path}")


# ==================== FIGURE 4: Gait Kinematics Across Terrains & Baselines ====================
def plot_gait_kinematics():
    terrains = ["Flat", "Mild", "Moderate", "Rough"]
    x = np.arange(len(terrains))

    cpg_cl  = [11.99, 14.02, 15.61, 18.84]
    dm2_cl  = [11.15, 13.21, 14.85, 18.17]
    cpg_fr  = [2.71, 2.75, 3.00, 4.19]
    dm2_fr  = [2.98, 3.02, 3.31, 4.03]
    cpg_df  = [0.487, 0.489, 0.484, 0.378]
    dm2_df  = [0.491, 0.488, 0.477, 0.369]

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6))

    # (a) Foot clearance
    ax = axes[0]
    w = 0.34
    ax.bar(x - w/2, cpg_cl, width=w, color="#D62728", alpha=0.82, label="CPG-RL (K=1)")
    ax.bar(x + w/2, dm2_cl, width=w, color="#1F77B4", alpha=0.85, label="$\mathrm{DM}^2$-CPG-RL (K=1)")
    ax.axhline(6.51, color="#555555", linestyle="--", linewidth=1.4, label="Direct-RL Flat (6.51 cm)")
    ax.set_xticks(x)
    ax.set_xticklabels(terrains)
    ax.set_ylabel("Swing Foot Clearance (cm)")
    ax.set_title("(a) Foot Clearance Adaptation")
    ax.legend(loc="upper left", fontsize=8)

    # (b) Stepping frequency
    ax = axes[1]
    ax.plot(x, cpg_fr, "--s", color="#D62728", label="CPG-RL (K=1)")
    ax.plot(x, dm2_fr, "-o", color="#1F77B4", label="$\mathrm{DM}^2$-CPG-RL (K=1)")
    ax.axhline(2.05, color="#555555", linestyle="--", linewidth=1.4, label="Direct-RL Flat (2.05 Hz)")
    ax.set_xticks(x)
    ax.set_xticklabels(terrains)
    ax.set_ylabel("Stepping Frequency (Hz)")
    ax.set_title("(b) Emergent Cadence Scaling")
    ax.legend(loc="upper left", fontsize=8)

    # (c) Duty factor
    ax = axes[2]
    ax.plot(x, cpg_df, "--s", color="#D62728", label="CPG-RL (K=1)")
    ax.plot(x, dm2_df, "-o", color="#1F77B4", label="$\mathrm{DM}^2$-CPG-RL (K=1)")
    ax.axhline(0.600, color="#555555", linestyle="--", linewidth=1.4, label="Direct-RL Flat (0.600)")
    ax.set_xticks(x)
    ax.set_xticklabels(terrains)
    ax.set_ylim(0.32, 0.65)
    ax.set_ylabel("Stance Duty Factor")
    ax.set_title("(c) Trot Duty Factor Preservation")
    ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, "fig_gait_kinematics.pdf")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Generated {out_path}")


if __name__ == "__main__":
    has_logs = os.path.isdir(os.path.join(ROOT, "logs", "rsl_rl"))
    if has_logs:
        plot_training_curves()
        plot_fault_timeseries()
    else:
        print("[INFO] logs/rsl_rl not found; skipping raw-log Figs. 6 & 8 (regenerating summary Figs. 7 & 10).")
    plot_coupling_tradeoff()
    plot_gait_kinematics()
    print(f"[DONE] All 4 publication figures saved under {OUT_DIR}")
