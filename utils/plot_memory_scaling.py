"""Memory sweep: FLOP rate vs memory, 1 hybrid rank with T threads + Send/Recv decomposition with P ranks.

Usage: python utils/plot_memory_scaling.py
Reads:   results/raw/hybrid_decomb/*/        single-rank, tolerance-0 runs (one curve per thread count)
         results/raw/decomb_implementation_sendrecv/memory_np*/   P ranks x 1 thread (one curve per P)
Writes:  results/plots/memory_scaling_hybrid.png

Memory = u and u_new with ghost layers + source, summed over all ranks: 8 B * (2*(n+2)^3 + n^3) for
one rank; with P ranks (decomposition over axes 1,2 as in memory_sweep.sh, e.g. 1 x 4 x 3 for 12 ranks)
each rank holds (sx+2)(sy+2)(sz+2) for u and u_new + sx*sy*sz for the source.
FLOP rate = 7 * lattice updates/s, summed over ranks (lups column, so every implementation counts the same way).
Cache sizes (XeonE5-2650 v4): L1d 32 KiB and L2 256 KiB per core, L3 30 MiB shared per chip.
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps

L1_KiB, L2_KiB, L3_KiB = 32, 256, 30 * 1024
FLOP_PER_POINT = 7


def rank_grid(n_ranks):
    """MPI.Compute_dims(n_ranks, [1, 0, 0]): the two free axes as balanced as possible, larger first."""
    a = max(d for d in range(1, int(n_ranks ** 0.5) + 1) if n_ranks % d == 0)
    return (1, n_ranks // a, a)


def memory_KiB(n, n_ranks=1):
    """Total memory of all ranks: u and u_new with ghost layers + source, per block of the rank grid."""
    n = np.asarray(n)
    if n_ranks == 1:
        return 8 * (2 * (n + 2) ** 3 + n ** 3) / 1024
    out = []
    for N in n:
        sizes = [np.full(d, N // d) + (np.arange(d) < N % d) for d in rank_grid(n_ranks)]
        out.append(sum(8 * (2 * (sx + 2) * (sy + 2) * (sz + 2) + sx * sy * sz)
                       for sx in sizes[0] for sy in sizes[1] for sz in sizes[2]) / 1024)
    return np.array(out)


def gflops(rows):
    """Aggregate rate of one run: the last n_ranks rows of the csv (newest run if appended)."""
    k = int(rows[-1]["n_ranks"])
    return FLOP_PER_POINT * sum(float(r["lups"]) for r in rows[-k:]) / 1e9


def find_runs():
    """{label: (n_ranks, [(N, GFLOP/s), ...])}"""
    data = defaultdict(dict)
    for f in glob.glob("results/raw/hybrid_decomb/*/np*_N*_iter*_tol0*.csv"):
        rows = list(csv.DictReader(open(f)))
        if not rows or int(rows[-1]["n_ranks"]) != 1:
            continue
        t = int(rows[-1].get("n_threads") or 1)
        data[(0, t, f"Hybrid, 1 rank × {t} thread{'s' if t > 1 else ''}", 1)][int(rows[-1]["N"])] = gflops(rows)
    for f in glob.glob("results/raw/decomb_implementation_sendrecv/memory_np*/np*_N*_iter*_tol0*.csv"):
        rows = list(csv.DictReader(open(f)))
        if not rows:
            continue
        p = int(rows[-1]["n_ranks"])
        data[(1, p, f"Optimized, {p} ranks × 1 thread", p)][int(rows[-1]["N"])] = gflops(rows)
    return {key[2]: (key[3], sorted(v.items())) for key, v in sorted(data.items())}


def main():
    data = find_runs()
    if not data:
        sys.exit("no tolerance-0 memory runs found")
    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.FIG_W, 5.0))
    ax.set_xscale("log")

    for i, (label, (n_ranks, pts)) in enumerate(data.items()):
        n = np.array([p[0] for p in pts])
        ax.plot(memory_KiB(n, n_ranks), [p[1] for p in pts], color=ps.SERIES[i], marker=ps.MARKERS[i],
                label=label, zorder=3)
        print(f"  {label}: {len(pts)} sizes, N={n[0]}..{n[-1]}")

    # cache sizes of one core (L1, L2) and of the chip (L3)
    for kib, name in ((L1_KiB, "L1 32 KiB"), (L2_KiB, "L2 256 KiB"), (L3_KiB, "L3 30 MiB")):
        ax.axvline(kib, color=ps.TEXT_MUTED, ls=":", lw=1, zorder=1)
        ax.text(kib / 1.06, 0.45, name, transform=ax.get_xaxis_transform(), va="center", ha="right",
                rotation=90, fontsize=ps.FS_ANNOT, color=ps.TEXT_MUTED)

    # second x-axis on top: N, placed with the 1-rank (hybrid) memory formula, which is monotonic.
    # Send/Recv points at the same N sit a little to the right (each block carries its own ghost layers).
    n_grid = np.logspace(0, 4, 2000)
    to_n = lambda m: np.interp(np.log(m), np.log(memory_KiB(n_grid)), n_grid)
    top = ax.secondary_xaxis("top", functions=(to_n, memory_KiB))
    top.set_xscale("log")
    top.set_xticks([8, 16, 32, 64, 128, 256, 512, 1000], ["8", "16", "32", "64", "128", "256", "512", "1000"])
    top.minorticks_off()
    top.set_xlabel("N (grid points per side, 1 rank)")

    ax.set_ylim(bottom=0)
    ax.set(title="", xlabel="Memory, all ranks [KiB]", ylabel="GFLOP/s")
    fig.suptitle("FLOP rate vs memory")
    ps.bottom_legend(fig, ax, ncol=2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out = "results/plots/memory_scaling_hybrid.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
