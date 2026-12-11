"""Turn the result CSVs into figures (figures/*.png) and results/summary_table.csv.

Usage (from the project folder):
    python scripts/make_plots.py
    python scripts/make_plots.py --results DIR --figures DIR    use other folders (trial runs)

Figures 3 and 4 need ncu_summary.csv. If it is missing they are skipped, not faked.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw straight to files, no window
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# One color per mode, the same in every figure.
COLOR = {"sorted": "#257de0", "unsorted": "#f47230", "unsorted_random_threads": "#00b894"}
LABEL = {"sorted": "Sorted", "unsorted": "Unsorted",
         "unsorted_random_threads": "Unsorted + random thread order"}
MARKER = {"sorted": "o", "unsorted": "s", "unsorted_random_threads": "^"}
# Phase colors are different from the mode colors, so the two are never confused.
PHASES = [("grid_build_ms", "Grid build", "#f2a600"), ("reorder_ms", "Reorder", "#ee7fac"),
          ("density_ms", "Density", "#008a17"), ("force_ms", "Force", "#6a4ce2"),
          ("integrate_ms", "Integrate", "#ec4647")]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.size": 12, "text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 200,
})


def size_label(n):
    return f"{n / 2**20:g}M" if n >= 2**20 else f"{n / 2**10:g}K"


def finish(fig, figures, name, caption):
    """Add the caption line (GPU name etc.) and save."""
    fig.text(0.01, 0.005, caption, fontsize=10, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(figures / name)
    plt.close(fig)
    print("wrote", name)


def n_axis(ax, sizes):
    """Log x axis with one tick per measured N."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: size_label(v)))
    ax.set_xlabel("Number of particles N (K = 1,024, M = 1,048,576)")


def l2_marker(ax, n_at_l2, label_side="left"):
    """Dashed line where the particle data read by the force kernel equals the L2 size."""
    ax.axvline(n_at_l2, color=MUTED, linestyle="--", linewidth=1.2)
    ax.annotate("data = L2 size", (n_at_l2, 1), xycoords=("data", "axes fraction"), xytext=(-4 if label_side == "left" else 4, -12),
                textcoords="offset points", ha="right" if label_side == "left" else "left", fontsize=10, color=MUTED)


def load_timings(results):
    df = pd.read_csv(results / "timings.csv")
    df["mode_name"] = df["mode"].where(df.thread_order == "cell", "unsorted_random_threads")
    df["neighbor_ms"] = df.density_ms + df.force_ms           # the two kernels being studied
    df["neighbor_ns_per_particle"] = df.neighbor_ms * 1e6 / df.n
    return df


def plot_time_lines(ax, df, modes):
    """Median line with an interquartile-range band, one per mode."""
    for mode in modes:
        g = df[df.mode_name == mode].groupby("n").neighbor_ns_per_particle
        q = g.quantile([0.25, 0.5, 0.75]).unstack()
        ax.plot(q.index, q[0.5], color=COLOR[mode], marker=MARKER[mode], label=LABEL[mode])
        ax.fill_between(q.index, q[0.25], q[0.75], color=COLOR[mode], alpha=0.2, linewidth=0)
    n_axis(ax, sorted(df.n.unique()))
    ax.set_ylabel("Density + force time (ns per particle)")


def fig1(df, figures, n_at_l2, gpu):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    plot_time_lines(ax, df[df.experiment == "A"], ["unsorted", "sorted"])
    ax.set_ylim(bottom=0)
    l2_marker(ax, n_at_l2)
    ax.legend(loc="upper left", bbox_to_anchor=(0.12, 1))
    ax.set_title("Neighbor kernel time per particle", loc="left")
    finish(fig, figures, "fig1_time_per_particle.png", f"{gpu}. Median; band = interquartile range of all timed steps.")


def neighbor_speedups(df):
    """Speedup per run (median unsorted / median sorted), then median, min and max over runs."""
    per_run = df[df.experiment == "A"].groupby(["n", "run_id", "mode_name"]).neighbor_ms.median().unstack()
    return (per_run.unsorted / per_run.sorted).groupby("n").agg(["median", "min", "max"])


def fig2(df, figures, n_at_l2, gpu):
    s = neighbor_speedups(df)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.fill_between(s.index, s["min"], s["max"], color=COLOR["sorted"], alpha=0.2, linewidth=0)
    ax.plot(s.index, s["median"], color=COLOR["sorted"], marker="o")
    ax.axhline(1, color=MUTED, linewidth=1)
    ax.annotate("no benefit", (1, 1), xycoords=("axes fraction", "data"), xytext=(0, 4),
                textcoords="offset points", ha="right", fontsize=10, color=MUTED)
    last = s.index[-1]
    ax.annotate(f"{s['median'][last]:.2f}x", (last, s["median"][last]), xytext=(0, 8),
                textcoords="offset points", ha="center")
    n_axis(ax, list(s.index))
    ax.set_ylim(0, s["max"].max() * 1.2)
    ax.set_ylabel("Speedup (unsorted time / sorted time)")
    l2_marker(ax, n_at_l2)
    ax.set_title("Speedup of density + force from sorting", loc="left")
    finish(fig, figures, "fig2_speedup.png", f"{gpu}. Line = median of 3 runs; band = lowest to highest run.")


def grouped_bars(ncu, column, ylabel, title, figures, name, gpu, fmt, scale_by_n=False, ymax=None):
    """One panel per kernel; bars grouped by N, one bar per mode."""
    sizes, modes = sorted(ncu.n.unique()), ["unsorted", "sorted"]
    panels = [("density", "Density kernel"), ("forces", "Force kernel")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for ax, (kernel, kernel_title) in zip(axes, panels):
        for k, mode in enumerate(modes):
            d = ncu[(ncu.kernel == kernel) & (ncu["mode"] == mode)].set_index("n")[column].reindex(sizes)
            values = d / np.array(sizes) if scale_by_n else d
            bars = ax.bar(np.arange(len(sizes)) + (k - 0.5) * 0.38, values, 0.35, color=COLOR[mode], label=LABEL[mode])
            ax.bar_label(bars, fmt=fmt, fontsize=10, padding=2, color=INK)
        ax.set_xticks(range(len(sizes)), [size_label(n) for n in sizes])
        ax.set_xlabel("Number of particles N")
        ax.set_title(kernel_title, fontsize=12, fontweight="normal")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel(ylabel)
    if ymax:
        axes[0].set_ylim(0, ymax)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    finish(fig, figures, name, f"{gpu}. One profiled launch of each kernel (Nsight Compute).")


def fig5(df, figures, gpu):
    n = df[df.experiment == "A"].n.max()
    d = df[(df.experiment == "A") & (df.n == n)].groupby("mode_name")[[p[0] for p in PHASES]].median()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for x, mode in enumerate(["unsorted", "sorted"]):
        bottom = 0
        for column, label, color in PHASES:
            # Empty phases (no reorder in unsorted mode) round to nothing and are invisible.
            ax.bar(x, d.loc[mode, column], 0.55, bottom=bottom, color=color, edgecolor="white", linewidth=1,
                   label=label if x == 0 else None)
            bottom += d.loc[mode, column]
        ax.annotate(f"{bottom:.1f} ms", (x, bottom), xytext=(0, 4), textcoords="offset points", ha="center")
    ax.set_xticks([0, 1], ["Unsorted", "Sorted"])
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Time per step (ms)")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title(f"Where one time step goes, N = {size_label(n)}", loc="left")
    finish(fig, figures, "fig5_step_breakdown.png", f"{gpu}. Median time of each phase.")


def sort_every_totals(df):
    """Seconds for the whole timed run, for each (N, mode, K, run)."""
    b = df[df.experiment == "B"]
    return b.groupby(["n", "mode", "sort_every", "run_id"]).total_ms.sum().div(1000)


def fig6(df, figures, gpu):
    totals = sort_every_totals(df).groupby(["n", "mode", "sort_every"]).agg(["median", "min", "max"])
    sizes = totals.index.get_level_values("n").unique()
    fig, axes = plt.subplots(1, len(sizes), figsize=(9, 4))
    for ax, n in zip(axes, sizes):
        s, u = totals.loc[(n, "sorted")], totals.loc[(n, "unsorted", 1)]
        x = np.arange(len(s))
        error = [s["median"] - s["min"], s["max"] - s["median"]]
        ax.errorbar(x, s["median"], yerr=error, color=COLOR["sorted"], marker="o", capsize=3, label="Sorted")
        ax.axhline(u["median"], color=COLOR["unsorted"], linestyle="--", label="Unsorted (never reordered)")
        ax.set_xticks(x, s.index)
        ax.set_ylim(bottom=0)
        ax.set_title(f"N = {size_label(n)}", fontsize=12, fontweight="normal")
        ax.set_xlabel("Reorder data every K steps")
    axes[0].set_ylabel("Total time for 100 steps (s)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Cost of reordering less often", x=0.01, ha="left", fontweight="bold")
    finish(fig, figures, "fig6_sort_every.png", f"{gpu}. Median of 3 runs; error bars = lowest to highest run.")


def fig7(df, figures, n_at_l2, gpu):
    """Extra: random thread order as well as random memory order."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    plot_time_lines(ax, df[df.experiment.isin(["A", "D"])], ["unsorted_random_threads", "unsorted", "sorted"])
    ax.set_yscale("log")
    ax.set_ylabel("Density + force time (ns per particle, log scale)", fontsize=10)
    ax.set_ylim(top=600)  # room for the legend
    l2_marker(ax, n_at_l2, label_side="right")
    ax.legend(loc="upper left")
    ax.set_title("Extra: also giving threads particles in random order", loc="left")
    finish(fig, figures, "fig7_thread_order.png", f"{gpu}. Median; band = interquartile range of all timed steps.")


def write_summary(df, ncu, results):
    """One row per (N, mode): every number the report quotes."""
    a = df[df.experiment.isin(["A", "D"])]
    columns = ["density_ms", "force_ms", "neighbor_ms", "neighbor_ns_per_particle",
               "grid_build_ms", "reorder_ms", "integrate_ms", "total_ms"]
    table = a.groupby(["n", "mode_name"])[columns].median()
    table["avg_neighbors"] = a.groupby(["n", "mode_name"]).avg_neighbors.median()
    base = table.xs("sorted", level="mode_name")
    table["neighbor_time_vs_sorted"] = table.neighbor_ms / base.neighbor_ms.reindex(table.index, level="n")
    table["total_time_vs_sorted"] = table.total_ms / base.total_ms.reindex(table.index, level="n")
    if ncu is not None:
        for kernel in ["density", "forces"]:
            k = ncu[ncu.kernel == kernel].set_index(["n", "mode"])
            for column in ["l1_hit_pct", "l2_hit_pct", "mem_throughput_pct"]:
                table[f"{kernel}_{column}"] = k[column].reindex(table.index)
            table[f"{kernel}_dram_read_bytes_per_particle"] = (
                (k.dram_read_bytes / k.index.get_level_values("n")).reindex(table.index))
    table.round(4).to_csv(results / "summary_table.csv")
    sort_every_totals(df).groupby(["n", "mode", "sort_every"]).agg(["median", "min", "max"]).round(4).to_csv(
        results / "summary_sort_every.csv")
    neighbor_speedups(df).round(4).to_csv(results / "summary_speedup.csv")
    print("wrote summary tables")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--figures", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)

    df = load_timings(args.results)
    gpu = df.gpu_name.iloc[0].replace("NVIDIA GeForce ", "")
    n_at_l2 = df.l2_bytes.iloc[0] / df.bytes_per_particle.iloc[0]
    ncu_path = args.results / "ncu_summary.csv"
    ncu = pd.read_csv(ncu_path) if ncu_path.exists() else None

    fig1(df, args.figures, n_at_l2, gpu)
    fig2(df, args.figures, n_at_l2, gpu)
    if ncu is not None:
        grouped_bars(ncu, "l2_hit_pct", "L2 hit rate (%)", "L2 cache hit rate", args.figures,
                     "fig3_l2_hit_rate.png", gpu, "%.0f", ymax=110)
        grouped_bars(ncu, "l1_hit_pct", "L1 hit rate (%)", "L1 cache hit rate", args.figures,
                     "fig3b_l1_hit_rate.png", gpu, "%.0f", ymax=110)
        grouped_bars(ncu, "dram_read_bytes", "DRAM bytes read per particle", "DRAM traffic", args.figures,
                     "fig4_dram_per_particle.png", gpu, "%.0f", scale_by_n=True)
    else:
        print("SKIPPED figures 3 and 4: no ncu_summary.csv yet (run scripts/run_ncu.py)")
    fig5(df, args.figures, gpu)
    fig6(df, args.figures, gpu)
    fig7(df, args.figures, n_at_l2, gpu)
    write_summary(df, ncu, args.results)


if __name__ == "__main__":
    main()
