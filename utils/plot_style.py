"""Shared simple light style for the scaling / memory / profile plots."""
import matplotlib.pyplot as plt

BG = "#ffffff"          # figure + axes background
PANEL_ALT = "#f3f3f1"   # shading for the 2nd/3rd node region
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e3"
SPINE = "#9c9c98"
IDEAL = "#191919"
# light-mode steps of the dataviz reference palette, fixed order: a series keeps its colour
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARKERS = ["o", "s", "^", "D"]

# Sizes are chosen for figures placed at full text width on an A4 page (\includegraphics[width=\textwidth]):
# a FIG_W-wide figure shrinks to ~0.7-0.8x, so 11 pt ticks print at ~8-9 pt, close to a caption.
FIG_W = 7.5          # single-panel figure width [in]
FIG_W2 = 9.5         # two-panel figure width [in]
FS_ANNOT = 10.5      # in-plot text (bar values, cache/node labels)


def apply():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": SPINE, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
        "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "figure.titlesize": 14, "axes.titlesize": 13, "axes.labelsize": 12.5,
        "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
        "legend.frameon": False, "legend.fontsize": 11.5,
        "lines.linewidth": 1.8, "lines.markersize": 6.5,
    })


def node_regions(ax, ymax_frac=0.97, cores_per_node=24, max_cores=72):
    """Shade 2nd/3rd node regions and label '1 node', '2 nodes', ... like the reference plot."""
    bounds = list(range(cores_per_node, max_cores + 1, cores_per_node))  # 24, 48, 72
    left = ax.get_xlim()[0]
    edges = [left] + bounds[:-1] + [ax.get_xlim()[1]]
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        if k > 0:
            ax.axvspan(lo, hi, color=PANEL_ALT, zorder=0, lw=0)
            ax.axvline(lo, color=TEXT_MUTED, lw=0.8, ls=":", zorder=1)
        if k == 0:
            mid = (lo * hi) ** 0.5 if ax.get_xscale() == "log" else (lo + hi) / 2
            ax.text(mid, ymax_frac, "1 node", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=FS_ANNOT, color=TEXT_MUTED)
        else:  # the 2nd/3rd node regions are narrow on a log axis: write the label up the boundary line
            ax.text(lo * 1.04 if ax.get_xscale() == "log" else lo, 0.03, f"{k + 1} nodes",
                    transform=ax.get_xaxis_transform(), rotation=90, ha="left", va="bottom",
                    fontsize=FS_ANNOT, color=TEXT_MUTED)


def bottom_legend(fig, ax, ncol):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, -0.02))
