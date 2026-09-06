"""
claude 

Success rate vs batch size for the pusht planners.

One line per planner over batch_size in (1, 8, 16, 32), with Wilson 95% CIs as error
bars. Each point is additionally sized AND shaded by that cell's coverage, so the
"more draws helps" claim can be read next to "the block actually ended up on the goal".

! colour is spent on COVERAGE here, so planner identity is carried by marker shape +
line style + the legend + the end-of-line label, never by hue alone.

Reads the same per-episode JSONLs as post_process.py and reuses its aggregation, so the
numbers on the figure and in the table cannot drift apart.

Usage:
    # one root holding every planner's runs (recursively globbed)
    python -m pusht.eval.graph $SCRATCH/eval/pusht --out pusht/eval/success_vs_batch.png

    # or point at each planner's own root
    python -m pusht.eval.graph $SCRATCH/eval/pusht/joint $SCRATCH/eval/pusht/interleave \
        $SCRATCH/eval/pusht/adaptive --out success_vs_batch.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # cluster / headless
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pusht.eval.post_process import load_episodes, summarize_group


BATCH_SIZES = (1, 8, 16, 32)

# (planner key in the jsonl, label on the figure, marker, linestyle)
# ! order is fixed -> a planner keeps its marker whether or not the others have data
# OLD: ("dp", "DP", "^", ":") -> no diffusion policy baseline on pusht
SERIES = (
    ("joint", "joint", "o", "-"),
    ("interleave", "interleave", "s", "--"),
    ("adaptive", "adaptive_DF", "D", "-."),
)

# whatever a run happened to call itself -> the key above
ALIASES = {
    "adaptive_df": "adaptive",
    "df": "adaptive",
}

# single hue, light -> dark. A rainbow map would read as 4 more categories
CMAP = plt.get_cmap("Blues")
CMAP_LO, CMAP_HI = 0.45, 1.0  # skip the near-white end, it vanishes on the surface

# ! keep the max small enough that a marker never covers its own error bar
MARKER_AREA = (55.0, 210.0)  # pt^2, min -> max coverage

INK = "#1a1a1a"
MUTED = "#6b7280"
GRID = "#e5e7eb"


def collect(roots, coverage_key):
    """
    args:
        - roots: dirs to search recursively for *.jsonl
        - coverage_key: 'max_coverage' or 'final_coverage'

    returns: DataFrame with one row per (planner, batch_size) -> success rate, its Wilson
             CI, the coverage median/mean, and the episode count behind the point
    """
    df = pd.concat([load_episodes(Path(r)) for r in roots], ignore_index=True)
    df["planner"] = df["planner"].map(
        lambda p: ALIASES.get(str(p).strip().lower(), str(p).strip().lower())
    )

    rows = []
    for (planner, b), grp in df.groupby(["planner", "batch_size"], sort=True):
        s = summarize_group(grp)
        rows.append({
            "planner": planner,
            "batch_size": int(b),
            "n_episodes": s["n_episodes"],
            "n_seeds": s["n_seeds"],
            "success_rate": s["success_rate"],
            "ci_lo": s["wilson_ci_lo"],
            "ci_hi": s["wilson_ci_hi"],
            "cov_median": s[coverage_key]["median"],
            "cov_mean": s[coverage_key]["mean"],
        })
    return pd.DataFrame(rows)


def _sizes(cov, lo, hi):
    """Coverage -> marker area. Flat when every cell has the same coverage."""
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-9:
        return np.full_like(np.asarray(cov, dtype=float), np.mean(MARKER_AREA))
    frac = (np.asarray(cov, dtype=float) - lo) / (hi - lo)
    return MARKER_AREA[0] + np.clip(frac, 0.0, 1.0) * (MARKER_AREA[1] - MARKER_AREA[0])


def plot(tbl, out_path, coverage_key, coverage_stat, title=None, dpi=200):
    """
    args:
        - tbl: the DataFrame from collect()
        - coverage_key / coverage_stat: which coverage number the size + shade encode
        - out_path: png (or pdf) to write
    """
    cov_col = f"cov_{coverage_stat}"

    # ! batch sizes are plotted at EVEN spacing, not on a numeric axis -> 1, 8, 16, 32 on a
    # linear axis buries the first three points against the left edge
    x_of = {b: i for i, b in enumerate(BATCH_SIZES)}

    cov_all = tbl[cov_col].to_numpy(dtype=float)
    cov_all = cov_all[np.isfinite(cov_all)]
    cov_lo = float(cov_all.min()) if len(cov_all) else 0.0
    cov_hi = float(cov_all.max()) if len(cov_all) else 1.0
    norm = plt.Normalize(vmin=cov_lo, vmax=cov_hi)
    shade = lambda c: CMAP(CMAP_LO + (CMAP_HI - CMAP_LO) * norm(c))

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    present = [s for s in SERIES if s[0] in set(tbl["planner"])]
    missing = [s[1] for s in SERIES if s[0] not in set(tbl["planner"])]

    # dodge the series so overlapping markers / error bars stay readable
    offsets = np.linspace(-0.12, 0.12, len(present)) if len(present) > 1 else [0.0]

    for (key, label, marker, ls), dx in zip(present, offsets):
        d = tbl[tbl["planner"] == key].sort_values("batch_size")
        d = d[d["batch_size"].isin(BATCH_SIZES)]
        if d.empty:
            continue

        x = np.array([x_of[b] for b in d["batch_size"]], dtype=float) + dx
        y = d["success_rate"].to_numpy(dtype=float)
        yerr = np.vstack([y - d["ci_lo"].to_numpy(dtype=float),
                          d["ci_hi"].to_numpy(dtype=float) - y])

        # the line is identity only -> keep it thin and grey so the markers carry coverage
        ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=MUTED, elinewidth=1.2,
                    capsize=3, capthick=1.2, zorder=2, alpha=0.9)
        ax.plot(x, y, ls=ls, lw=1.6, color=MUTED, alpha=0.55, zorder=1)
        ax.scatter(x, y, s=_sizes(d[cov_col], cov_lo, cov_hi), marker=marker,
                   c=[shade(c) for c in d[cov_col]],
                   edgecolors="white", linewidths=1.5, zorder=3)

        # direct label at the end of the line -> identity without hunting the legend
        ax.annotate(label, (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)

    ax.set_xticks(range(len(BATCH_SIZES)))
    ax.set_xticklabels([str(b) for b in BATCH_SIZES])
    # right headroom -> the end-of-line labels sit inside the figure
    ax.set_xlim(-0.35, len(BATCH_SIZES) - 0.10)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("batch size (best-of-N draws per replan)", fontsize=10, color=INK)
    ax.set_ylabel("success rate  (coverage $\\geq$ 0.95)", fontsize=10, color=INK)

    n_eps = sorted(set(int(n) for n in tbl["n_episodes"]))
    n_str = str(n_eps[0]) if len(n_eps) == 1 else f"{min(n_eps)}-{max(n_eps)}"
    ax.set_title(title or "PushT: success rate vs batch size", fontsize=12,
                 color=INK, loc="left", pad=14)
    ax.text(0.0, 1.015, f"{n_str} episodes per point, pooled over seeds. "
                        f"Bars are Wilson 95% CIs.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")

    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)

    # legend carries shape + linestyle, NOT colour -> colour is the coverage ramp
    handles = [plt.Line2D([], [], color=MUTED, ls=ls, lw=1.6, marker=mk,
                          markerfacecolor=CMAP(0.75), markeredgecolor="white",
                          markersize=8, label=label)
               for key, label, mk, ls in present]
    ax.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK,
              loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=len(handles),
              handlelength=2.8, columnspacing=1.6)

    sm = plt.cm.ScalarMappable(
        cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "cov", CMAP(np.linspace(CMAP_LO, CMAP_HI, 256))),
        norm=norm)
    cbar = fig.colorbar(sm, ax=ax, pad=0.06)
    cbar.set_label(f"{coverage_stat} {coverage_key.replace('_', ' ')}  "
                   f"(also marker size)", fontsize=9, color=INK)
    cbar.ax.tick_params(colors=MUTED, labelsize=8)
    cbar.outline.set_visible(False)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    print(f"[graph] saved {out_path}")

    if missing:
        print(f"[graph] no runs found for: {', '.join(missing)} -> series omitted")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+", help="dirs holding the rollout *.jsonl files")
    p.add_argument("--out", default="pusht/eval/success_vs_batch.png")
    p.add_argument("--coverage", choices=("max", "final"), default="max",
                   help="which coverage the marker size + shade encode")
    p.add_argument("--coverage_stat", choices=("median", "mean"), default="median")
    p.add_argument("--csv", default=None, help="also dump the plotted table here")
    p.add_argument("--title", default=None)
    p.add_argument("--dpi", type=int, default=200)
    args = p.parse_args()

    coverage_key = f"{args.coverage}_coverage"
    tbl = collect(args.roots, coverage_key)
    if tbl.empty:
        raise SystemExit("No (planner, batch_size) cells found")

    print(tbl.to_string(index=False))
    if args.csv:
        tbl.to_csv(args.csv, index=False)
        print(f"[graph] saved {args.csv}")

    plot(tbl, args.out, coverage_key, args.coverage_stat,
         title=args.title, dpi=args.dpi)


if __name__ == "__main__":
    main()
