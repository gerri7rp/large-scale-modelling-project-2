"""Compare profiling runs (e.g. MPI-only decomb vs hybrid) made with profile.sh / profile_hybrid.sh.

Usage: python utils/plot_profile_compare.py <run_dir_A> <run_dir_B> [more run dirs ...] [-o out.png]

One stacked bar per run: mean compute time + mean communication time per rank,
read from results_mpip.csv in each run folder (the mpiP run: lowest profiling overhead).
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps


def load_run(run_dir):
    with open(os.path.join(run_dir, "results_mpip.csv")) as f:
        rows = list(csv.DictReader(f))
    r0 = rows[0]
    n_ranks = int(r0["n_ranks"])
    n_threads = int(r0["n_threads"]) if r0.get("n_threads") else 1
    if "ysplit" in r0["type"]:
        kind = "Hybrid (y-band)"
    elif "hybrid" in r0["type"]:
        kind = "Hybrid"
    elif r0["type"].startswith("sendrecv_implementation"):
        kind = "Initial"
    else:
        kind = "Optimized"
    return dict(label=f"{kind}\n{n_ranks} × {n_threads}",
                compute=np.mean([float(r["jacobi_time"]) for r in rows]),
                comm=np.mean([float(r["comm_time"]) for r in rows]),
                N=r0["N"], iters=r0["n_iterations"])


def main():
    args = sys.argv[1:]
    out = None
    if "-o" in args:
        k = args.index("-o")
        out = args[k + 1]
        del args[k:k + 2]
    runs = [load_run(d) for d in args]
    out = out or os.path.join("results", "plots", f"profile_compare_N{runs[0]['N']}_iter{runs[0]['iters']}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    ps.apply()
    fig, ax = plt.subplots(figsize=(max(ps.FIG_W, 1.9 * len(runs)), 4.8))
    x = np.arange(len(runs))
    compute = np.array([r["compute"] for r in runs])
    comm = np.array([r["comm"] for r in runs])
    ax.bar(x, compute, width=0.55, color=ps.SERIES[0], edgecolor=ps.BG, linewidth=2, label="Compute", zorder=3)
    ax.bar(x, comm, bottom=compute, width=0.55, color=ps.SERIES[1], edgecolor=ps.BG, linewidth=2,
           label="Communication", zorder=3)
    for xi, c, m in zip(x, compute, comm):
        ax.text(xi, c + m, f"{c + m:.1f} s", ha="center", va="bottom", fontsize=ps.FS_ANNOT, color=ps.TEXT)
    ax.set_xticks(x, [r["label"] for r in runs])
    ax.set_xlim(-0.6, len(runs) - 0.4)
    ax.set_ylim(0, (compute + comm).max() * 1.12)
    ax.set_ylabel("Mean time per rank [s]")
    ax.set_xlabel("ranks × threads per rank")
    ax.grid(axis="x", visible=False)
    fig.suptitle(f"Compute vs communication (N = {runs[0]['N']}, {runs[0]['iters']} iterations, 24 cores)")
    ps.bottom_legend(fig, ax, ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
