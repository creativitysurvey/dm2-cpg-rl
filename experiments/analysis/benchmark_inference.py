"""Benchmark real-time single-robot inference latency for CPG-RL vs DM2-CPG-RL actors."""
import csv
import glob
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
TABLES_DIR = REPO_ROOT / "results" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

def build_cpg_actor(device):
    from rsl_rl.modules import ActorCriticRecurrent
    ac = ActorCriticRecurrent(
        num_actor_obs=80, num_critic_obs=80, num_actions=12,
        actor_hidden_dims=[256, 128], critic_hidden_dims=[256, 128],
        activation="elu", rnn_type="lstm", rnn_hidden_size=256, rnn_num_layers=1,
    ).to(device)
    ac.eval()
    return ac

def build_dm2_actor(device):
    from modules.dm2_actor_critic import DM2ActorCriticRecurrent
    ac = DM2ActorCriticRecurrent(
        num_actor_obs=124, num_critic_obs=80, num_actions=12,
        actor_hidden_dims=[256, 128], critic_hidden_dims=[256, 128],
        activation="elu", rnn_type="lstm", rnn_hidden_size=256, rnn_num_layers=1,
    ).to(device)
    ac.eval()
    return ac

def count_deploy_actor_params(ac):
    return sum(p.numel() for n, p in ac.named_parameters() if n.startswith("actor") or n.startswith("memory_a"))

def try_load_weights(ac, exp_dir, suffix):
    cands = sorted(glob.glob(str(REPO_ROOT / "logs" / "rsl_rl" / exp_dir / f"*_{suffix}" / "model_999.pt")))
    if not cands:
        return None
    ckpt = torch.load(cands[-1], map_location="cpu", weights_only=False)
    ac.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    return cands[-1]

def measure_latency(fn, n_warmup=500, n_steps=5000, is_cuda=False):
    with torch.inference_mode():
        for _ in range(n_warmup):
            fn()
        if is_cuda:
            torch.cuda.synchronize()
        times_ms = np.empty(n_steps, dtype=np.float64)
        for i in range(n_steps):
            t0 = time.perf_counter()
            fn()
            if is_cuda:
                torch.cuda.synchronize()
            times_ms[i] = (time.perf_counter() - t0) * 1000.0
    return {
        "mean_ms": float(np.mean(times_ms)), "std_ms": float(np.std(times_ms)),
        "p50_ms": float(np.percentile(times_ms, 50)), "p95_ms": float(np.percentile(times_ms, 95)),
        "p99_ms": float(np.percentile(times_ms, 99)), "max_hz": float(1000.0 / np.mean(times_ms)),
    }

def main():
    rows = []
    configs = [("cpu", 1, "CPU-1T (batch=1)"), ("cpu", 4, "CPU-4T (batch=1)")]
    if torch.cuda.is_available():
        configs.append(("cuda:0", 1, "GPU-A800 (batch=1)"))

    print("=" * 108)
    print("REAL-TIME SINGLE-ROBOT ACTOR INFERENCE BENCHMARK (5000 steps, 100 Hz budget = 10.00 ms)")
    print("=" * 108)
    print(f"{'Device':<18} | {'Method':<25} | {'Params':>8} | {'Mean(ms)':>8} | {'P50(ms)':>8} | {'P95(ms)':>8} | {'P99(ms)':>8} | {'MaxHz':>8}")
    print("-" * 108)

    for dev_str, n_threads, label in configs:
        is_cuda = dev_str.startswith("cuda")
        if not is_cuda:
            torch.set_num_threads(n_threads)
        device = torch.device(dev_str)

        cpg_ac = build_cpg_actor(device)
        try_load_weights(cpg_ac, "cpg_unitree_a1_flat", "cpg_K1_seed42")
        dm2_ac = build_dm2_actor(device)
        try_load_weights(dm2_ac, "dm2_cpg_unitree_a1_flat", "dm2_K1_seed42")

        obs_cpg = torch.randn(1, 80, device=device)
        obs_dm2 = torch.randn(1, 124, device=device)
        obs_leg = torch.randn(1, 31, device=device)

        cpg_ac.reset(torch.tensor([True], device=device))
        st_cpg = measure_latency(lambda: cpg_ac.act_inference(obs_cpg), is_cuda=is_cuda)
        p_cpg = count_deploy_actor_params(cpg_ac)
        rows.append({"Device": label, "Method": "Centralized CPG-RL", "Params": p_cpg, **st_cpg})

        dm2_ac.reset(torch.tensor([True], device=device))
        st_dm2 = measure_latency(lambda: dm2_ac.act_inference(obs_dm2), is_cuda=is_cuda)
        p_dm2 = count_deploy_actor_params(dm2_ac)
        rows.append({"Device": label, "Method": "DM2-CPG-RL (4-leg batch)", "Params": p_dm2, **st_dm2})

        rnn_mod = next(m for m in dm2_ac.memory_a.modules() if isinstance(m, (nn.LSTM, nn.GRU)))
        mlp_mod = dm2_ac.actor
        state = [torch.zeros(1, 1, 256, device=device), torch.zeros(1, 1, 256, device=device)]
        def _single_leg_step():
            out, (hn, cn) = rnn_mod(obs_leg.unsqueeze(0), (state[0], state[1]))
            state[0], state[1] = hn, cn
            return mlp_mod(out.squeeze(0))
        st_leg = measure_latency(_single_leg_step, is_cuda=is_cuda)
        rows.append({"Device": label, "Method": "DM2-CPG-RL (per-leg edge)", "Params": p_dm2, **st_leg})

        for r in rows[-3:]:
            print(
                f"{r['Device']:<18} | {r['Method']:<25} | {r['Params']:>8d} | "
                f"{r['mean_ms']:>8.3f} | {r['p50_ms']:>8.3f} | {r['p95_ms']:>8.3f} | "
                f"{r['p99_ms']:>8.3f} | {r['max_hz']:>8.1f}"
            )

    out_csv = TABLES_DIR / "inference_latency_benchmark.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, lineterminator="\n", fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[INFO] Saved {out_csv}")

if __name__ == "__main__":
    main()
