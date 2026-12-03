"""Profile figures for profile.sh runs (e.g. Initial vs Optimized Send/Recv), one figure per view.

Usage: python utils/plot_profile_breakdown.py <run_dir> [<run_dir> ...] [-o out_dir]

Per run:   profile_functions_<name>_N<N>_iter<it>.png  where the solver-loop time goes (mean over ranks)
           profile_ranks_<name>_N<N>_iter<it>.png      compute + communication of every rank (load balance)
All runs:  profile_functions_combined_N<N>_iter<it>.png  the breakdowns side by side, in % of the loop time

Everything comes from the cProfile run of each folder (results_cprofile.csv + rank_*.prof), so all figures
describe the same execution. Loop time = jacobi_time + comm_time from the csv.
  Halo exchange + barrier  comm_time: the timer around the halo exchange and the barrier
  Copy into u_curr         copy_time: the timer around u_curr[1:-1, 1:-1, 1:-1] = u_new (Initial only)
  Jacobi stencil           cProfile cumtime of jacobi_step_slice; for a Numba kernel (invisible to cProfile)
                           all remaining compute time
  Convergence check        cProfile cumtime of norm (incl. np.max)
  Other                    the rest: mainly the convergence allreduce (outside the comm timer) + loop overhead
"""
import csv
import glob
import os
import pstats
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import plot_style as ps

# (key, label, colour) in loop order; communication keeps the orange it has in the other profile plots
CATS = [("comm", "Halo exchange + barrier", ps.SERIES[1]),
        ("stencil", "Jacobi stencil", ps.SERIES[0]),
        ("norm", "Convergence check (norm)", ps.SERIES[2]),
        ("copy", "Copy into u_curr", ps.SERIES[3]),
        ("other", "Other", ps.SPINE)]


def name_of(run_type):
    if run_type.startswith("sendrecv_implementation"):
        return "Initial"
    if "hybrid" in run_type:
        return "Hybrid"
    return "Optimized"


def cumtime(prof, func):
    """Cumulative time of every function called <func> in one rank's profile."""
    return sum(ct for (_, _, name), (_, _, _, ct, _) in pstats.Stats(prof).stats.items() if name == func)


def load_run(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "results_cprofile.csv"))))
    k = int(rows[-1]["n_ranks"])
    rows = sorted(rows[-k:], key=lambda r: int(r["rank"]))     # newest run if the csv was appended
    col = lambda c: np.array([float(r[c]) if r.get(c) else 0.0 for r in rows])
    jac, comm, copy = col("jacobi_time"), col("comm_time"), col("copy_time")
    loop = jac + comm
    profs = {int(os.path.basename(p)[5:-5]): p for p in glob.glob(os.path.join(run_dir, "rank_*.prof"))}
    stencil = np.array([cumtime(profs[i], "jacobi_step_slice") for i in range(k)])
    norm = np.array([cumtime(profs[i], "norm") for i in range(k)])
    if not stencil.any():          # Numba kernel: invisible to cProfile, so the remaining compute is the kernel
        stencil = jac - norm - copy
    other = np.clip(loop - comm - stencil - norm - copy, 0, None)
    r0 = rows[0]
    return dict(name=name_of(r0["type"]), n_ranks=k, n_threads=int(r0.get("n_threads") or 1),
                N=r0["N"], iters=r0["n_iterations"], loop=loop, jac=jac, comm=comm,
                parts=dict(comm=comm, stencil=stencil, norm=norm, copy=copy, other=other))


def subtitle(r):
    return f"N = {r['N']}, {r['iters']} iterations, {r['n_ranks']} ranks × {r['n_threads']} thread"


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(path)


def plot_functions(r, path):
    """Same layout as the combined figure, with a single row for this run."""
    plot_combined([r], path, title=f"{r['name']}: solver-loop time per part ({subtitle(r)})", seconds=False)


def plot_ranks(r, path):
    fig, ax = plt.subplots(figsize=(ps.FIG_W, 4.2))
    ranks = np.arange(len(r["loop"]))
    ax.bar(ranks, r["jac"], width=0.75, color=ps.SPINE, label="Compute", zorder=3)
    ax.bar(ranks, r["comm"], bottom=r["jac"], width=0.75, color=ps.SERIES[1], label="Communication", zorder=3)
    ax.set_xticks(ranks[::2] if len(ranks) > 12 else ranks)
    ax.set_xlim(-0.7, len(ranks) - 0.3)
    ax.set(xlabel="MPI rank", ylabel="Time [s]")
    ax.grid(axis="x", visible=False)
    ax.set_title(f"{r['name']}: time per rank ({subtitle(r)})", fontsize=plt.rcParams["axes.labelsize"])
    ps.bottom_legend(fig, ax, ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, path)


def plot_combined(runs, path, title=None, seconds=True):
    """Share of the loop time per part, one 100 % bar per run; mean loop time in the row label.
    Parts that no run has (e.g. the copy for Optimized alone) are left out of the legend."""
    height = 1.2 * len(runs) + 2.2
    fig, ax = plt.subplots(figsize=(ps.FIG_W2, height))
    y = np.arange(len(runs))[::-1]
    left = np.zeros(len(runs))
    for key, label, color in CATS:
        w = np.array([100 * r["parts"][key].mean() / r["loop"].mean() for r in runs])
        if w.max() < 0.05:
            continue
        ax.barh(y, w, left=left, height=0.6, color=color, edgecolor=ps.BG, linewidth=1.5, label=label, zorder=3)
        if seconds:  # mean seconds per rank written in the block, if the block is wide enough for it
            dark_text = color in (ps.SERIES[3], ps.SPINE)        # yellow / grey: white text would not read
            for yi, wi, li, r in zip(y, w, left, runs):
                if wi >= 3:
                    ax.text(li + wi / 2, yi, f"{r['parts'][key].mean():.0f} s", ha="center", va="center",
                            fontsize=ps.FS_ANNOT, color=ps.TEXT if dark_text else "white", zorder=4)
        left += w
    ax.set_yticks(y, [f"{r['name']}\n{r['loop'].mean():.0f} s" for r in runs])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(runs) - 0.4)   # same space per row, so a bar is equally thick in every figure
    ax.set_xlabel("Share of solver-loop time, mean over ranks [%]")
    ax.grid(axis="y", visible=False)
    r0 = runs[0]
    title = title or f"Solver-loop time per part (N = {r0['N']}, {r0['iters']} iterations, {r0['n_ranks']} ranks)"
    ax.set_title(title, fontsize=plt.rcParams["axes.labelsize"])
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    legend_rows = -(-len(labels) // 3)
    fig.tight_layout(rect=(0, (0.15 + 0.32 * legend_rows) / height, 1, 1))  # keep the legend clear of the axis
    save(fig, path)


def main():
    args = sys.argv[1:]
    out_dir = os.path.join("results", "plots")
    if "-o" in args:
        k = args.index("-o")
        out_dir = args[k + 1]
        del args[k:k + 2]
    runs = [load_run(d) for d in args]
    ps.apply()
    tag = f"N{runs[0]['N']}_iter{runs[0]['iters']}"
    for r in runs:
        name = r["name"].lower()
        plot_functions(r, os.path.join(out_dir, f"profile_functions_{name}_{tag}.png"))
        plot_ranks(r, os.path.join(out_dir, f"profile_ranks_{name}_{tag}.png"))
    if len(runs) > 1:
        plot_combined(runs, os.path.join(out_dir, f"profile_functions_combined_{tag}.png"))


if __name__ == "__main__":
    main()
