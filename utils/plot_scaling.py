"""Strong and weak scaling plots for the hybrid runs (simple light style).

Usage: python utils/plot_scaling.py [strong_csv] [weak_csv] [--strong-n 300]
Defaults: results/strong_scaling_hybrid_decomb.csv, results/weak_scaling_hybrid_decomb.csv, N=300
Writes:   results/plots/strong_scaling_hybrid.png and results/plots/weak_scaling_hybrid.png

One curve per threads-per-rank setting (newest job wins if there are several). cores = ranks x threads,
time = slowest rank's jacobi_time + comm_time.
"""
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps


def load(path, strong_n=None):
    """-> {threads_per_rank: (cores[], time[], Ns[])}, newest run_id per threads setting."""
    if not os.path.exists(path):
        return {}
    runs = defaultdict(lambda: defaultdict(float))
    with open(path) as f:
        for r in csv.DictReader(f):
            if strong_n is not None and int(r["N"]) != strong_n:
                continue
            if "ysplit" in r["type"]:
                continue  # original kernel only
            key = (int(r["n_ranks"]), int(r["n_threads"]), int(r["N"]))
            runs[r["run_id"]][key] = max(runs[r["run_id"]][key], float(r["jacobi_time"]) + float(r["comm_time"]))
    by_threads = {}
    for run_id in sorted(runs):                       # job ids grow over time -> newest wins
        cfg = runs[run_id]
        if all(ranks == 1 for ranks, _, _ in cfg):    # still running (no multi-rank point yet)
            continue
        threads = max(thr for ranks, thr, _ in cfg if ranks > 1)
        items = sorted(cfg.items(), key=lambda kv: kv[0][0] * kv[0][1])
        by_threads[threads] = (np.array([a * b for (a, b, _), _ in items]),
                               np.array([t for _, t in items]),
                               np.array([n for (_, _, n), _ in items]))
    return dict(sorted(by_threads.items()))


def core_ticks(ax, cores):
    ax.set_xscale("log", base=2)
    ticks = sorted(set(int(c) for c in cores))
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(ticks[0] / 1.15, ticks[-1] * 1.15)


def curve(ax, x, y, i, label):
    ax.plot(x, y, color=ps.SERIES[i], marker=ps.MARKERS[i], label=label, zorder=3)


def strong(data, n, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.FIG_W2, 4.6), sharex=True)
    all_cores = np.concatenate([c for c, _, _ in data.values()])
    for i, (thr, (cores, time, _)) in enumerate(data.items()):
        speedup = time[cores == 1][0] / time
        curve(ax1, cores, speedup, i, f"{thr} threads per rank")
        curve(ax2, cores, speedup / cores, i, f"{thr} threads per rank")
    c = np.array(sorted(set(all_cores)))
    ax1.plot(c, c, "--", color=ps.IDEAL, lw=1.2, label="Ideal speedup", zorder=2)
    ax2.axhline(1, ls="--", color=ps.IDEAL, lw=1.2)
    ax1.set_yscale("log", base=2)
    yt = [2 ** k for k in range(0, 7)]
    ax1.set_yticks(yt, [str(v) for v in yt])
    ax1.set_ylim(0.9, 80)
    ax2.set_ylim(0, 1.1)
    ax1.set(title="Speedup", ylabel="Speedup")
    ax2.set(title="Parallel efficiency", ylabel="Efficiency (speedup / cores)")
    for ax in (ax1, ax2):
        core_ticks(ax, all_cores)
        ax.set_xlabel("Number of cores (ranks × threads)")
        ps.node_regions(ax)
    fig.suptitle(f"Strong scaling, hybrid MPI + Numba (N = {n})")
    ps.bottom_legend(fig, ax1, ncol=len(data) + 1)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out)


def weak(data, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.FIG_W2, 4.6), sharex=True)
    all_cores = np.concatenate([c for c, _, _ in data.values()])
    for i, (thr, (cores, time, _)) in enumerate(data.items()):
        curve(ax1, cores, time, i, f"{thr} threads per rank")
        curve(ax2, cores, time[cores == 1][0] / time, i, f"{thr} threads per rank")
    ax2.axhline(1, ls="--", color=ps.IDEAL, lw=1.2, label="Ideal")
    ax1.set_ylim(0, max(t.max() for _, t, _ in data.values()) * 1.18)   # headroom for node labels
    ax2.set_ylim(0, 1.1)
    ax1.set(title="Time (ideal: flat)", ylabel="Time [s]")
    ax2.set(title="Weak-scaling efficiency", ylabel="Efficiency  T(1 core) / T(p cores)")
    for ax in (ax1, ax2):
        core_ticks(ax, all_cores)
        ax.set_xlabel("Number of cores (ranks × threads)")
        ps.node_regions(ax)
    fig.suptitle("Weak scaling, hybrid MPI + Numba (N = 300·p^(1/3))")
    ps.bottom_legend(fig, ax2, ncol=len(data) + 1)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out)


def main():
    args = sys.argv[1:]
    strong_n = 300
    if "--strong-n" in args:
        k = args.index("--strong-n")
        strong_n = int(args[k + 1])
        del args[k:k + 2]
    strong_csv = args[0] if len(args) > 0 else "results/strong_scaling_hybrid_decomb.csv"
    weak_csv = args[1] if len(args) > 1 else "results/weak_scaling_hybrid_decomb.csv"
    ps.apply()
    os.makedirs("results/plots", exist_ok=True)
    s = load(strong_csv, strong_n)
    w = load(weak_csv)
    for name, d in (("strong", s), ("weak", w)):
        for thr, (cores, _, _) in d.items():
            print(f"  {name}: {thr:2d} threads per rank, cores={[int(c) for c in cores]}")
    if s:
        strong(s, strong_n, "results/plots/strong_scaling_hybrid.png")
    if w:
        weak(w, "results/plots/weak_scaling_hybrid.png")


if __name__ == "__main__":
    main()
