"""
Usage:
    python -m pusht.eval.post_process <results_root>
    python -m pusht.eval.post_process <results_root> --csv summary.csv --out summary.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint


# the sweep this table is built for. Rows outside it still print, they just aren't checked
BATCH_SIZES = (1, 8, 16, 32)
PLANNERS = ("joint", "interleave", "adaptive")

# per-episode columns pulled straight through, plus the per-replan lists that get pooled
POOLED_LIST_COLS = ("latency_ms",)
SEED=42
rng = np.random.default_rng(SEED)


def _iqr(a):
    """Q3 - Q1, nan on empty."""
    if len(a) == 0:
        return float("nan")
    q1, q3 = np.percentile(a, [25, 75])
    return float(q3 - q1)


def _stats(arr, want=("median", "mean", "iqr", "ci95", "n")):
    """
    args:
        - arr: 1D array-like, nans dropped
        - want: which stats to compute

    returns: dict {stat: value}. ci95 is a bootstrap CI on the MEDIAN
    """
    a = np.asarray(arr, dtype=np.float64)
    a = a[~np.isnan(a)]
    out = {}
    if len(a) == 0:
        for s in want:
            out[s] = 0 if s == "n" else float("nan")
        if "ci95" in want:
            out["ci95_lo"] = out["ci95_hi"] = float("nan")
        return out

    if "median" in want:
        out["median"] = float(np.median(a))
    if "mean" in want:
        out["mean"] = float(a.mean())
    if "iqr" in want:
        out["iqr"] = _iqr(a)
    if "std" in want:
        out["std"] = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
    if "n" in want:
        out["n"] = int(len(a))
    if "ci95" in want:
        # ! this is the confidence interval of a median (est by bootstrapping)
        if len(a) > 1:
            out["ci95_lo"], out["ci95_hi"] = _boot_ci(a)
        else:
            out["ci95_lo"] = out["ci95_hi"] = float("nan")
    if "min" in want:
        out["min"] = float(a.min())
    if "max" in want:
        out["max"] = float(a.max())
    return out


def _boot_ci(a, stat=np.median, n_boot=10000):
    """
    Percentile bootstrap CI for median stats
    """
    a = np.asarray(a, dtype=np.float64)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    low, hi = np.percentile(stat(a[idx], axis=1), [2.5, 97.5])
    return float(low), float(hi)


# claude
def _pool_lists(series):
    """Concat a Series of list entries -> one flat float64 array."""
    chunks = [np.asarray(x, dtype=np.float64) for x in series if len(x) > 0]
    return np.concatenate(chunks) if chunks else np.array([], dtype=np.float64)


def load_episodes(root: Path) -> pd.DataFrame:
    """
    Every *.jsonl under root -> one DataFrame, one row per episode.

    planner / batch_size / seed live in the rows themselves, so a run can be moved or
    renamed without breaking the grouping. Falls back to the filename only if a row
    predates those fields.
    """
    rows = []
    for jp in sorted(root.rglob("*.jsonl")):
        df = pd.read_json(jp, lines=True)
        if len(df) == 0:
            print(f"[skip] empty {jp}")
            continue
        if "planner" not in df:
            # <planner>_b<B>_seed<S>.jsonl
            planner, b, seed = jp.stem.split("_")
            df["planner"] = planner
            df["batch_size"] = int(b.lstrip("b"))
            df["seed"] = int(seed.replace("seed", ""))
        df["src"] = str(jp)
        rows.append(df)

    if not rows:
        raise SystemExit(f"No *.jsonl found under {root}")
    return pd.concat(rows, ignore_index=True)


def summarize_group(df: pd.DataFrame) -> dict:
    """
    One (planner, batch_size) group, seeds already pooled -> metric dict.

    args:
        - df: per-episode rows for this group

    returns: dict of scalars + nested stat blocks, ready for print_summary / CSV
    """
    n_ep = len(df)
    n_succ = int(df["success"].sum())
    lo, hi = proportion_confint(n_succ, n_ep, alpha=0.05, method="wilson")

    succ = df[df["success"] == True]  # noqa: E712 -> pandas mask, not a bool test

    # contact consistency: pooled raw step counts, NOT a mean of per-episode ratios
    free = float(df["cc_free_steps"].sum())
    viol = float(df["cc_violations"].sum())
    total = float(df["cc_horizon_steps"].sum())

    return {
        "planner": df["planner"].iloc[0],
        "batch_size": int(df["batch_size"].iloc[0]),
        "n_episodes": n_ep,
        "n_seeds": int(df["seed"].nunique()),
        "seeds": sorted(int(s) for s in df["seed"].unique()),

        "success_rate": n_succ / n_ep,
        "wilson_ci_lo": float(lo),
        "wilson_ci_hi": float(hi),
        "n_success": n_succ,

        "max_coverage": _stats(df["max_coverage"]),
        "final_coverage": _stats(df["final_coverage"]),
        # ! success eps only -> failures always burn max_steps and would pin this to the cap
        "steps_to_success": _stats(succ["steps"]),
        # ! no ci95 -> not reported, and bootstrapping thousands of pooled replans would
        # allocate a 10k x n_replans index array for a number nothing reads
        "latency_ms": _stats(_pool_lists(df["latency_ms"]),
                             want=("median", "mean", "iqr", "n")),

        "cc_free_step_frac": free / max(1.0, total),
        "cc_violation_frac": viol / max(1.0, total),
        "cc_violation_frac_given_free": viol / max(1.0, free),
        "cc_free_steps": int(free),
        "cc_violations": int(viol),
        "cc_horizon_steps": int(total),

        # predicted vs real object motion over the executed steps
        "obj_disp_pred_px": _stats(df["disp_pred_px"]),
        "obj_disp_real_px": _stats(df["disp_real_px"]),
        "obj_disp_err_px": _stats(df["disp_err_px"]),
        "obj_disp_bias_px": _stats(df["disp_bias_px"]),
        "obj_disp_cos": _stats(df["disp_cos"]),
        "pred_kp_err_px": _stats(df["pred_kp_err_px"]),

        # nan at batch_size 1 by construction -> a single draw has no spread
        "plan_spread_px": _stats(df["plan_spread_px"]),
        "obj_spread_px": _stats(df["obj_spread_px"]),

        "rigid_dev_px": _stats(df["rigid_dev_px"]),
        "abstain_rate": _stats(df["abstain_rate"]),
    }


# pretty print
def _fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        return "nan" if np.isnan(v) else f"{v:.{nd}f}"
    return str(v)


def _row(name, blk, keys=("median", "mean", "iqr", "ci95_lo", "ci95_hi", "n")):
    parts = [f"{k}={_fmt(blk.get(k, float('nan')))}" for k in keys]
    print(f"  {name:<34} " + "  ".join(parts))


def print_summary(s):
    print(f"\n{'=' * 78}")
    print(f"  {s['planner']}   |   batch_size = {s['batch_size']}   |   "
          f"N = {s['n_episodes']} eps over {s['n_seeds']} seeds {s['seeds']}")
    print(f"{'=' * 78}")
    print(f"  Success rate: {_fmt(s['success_rate'])}  ({s['n_success']}/{s['n_episodes']}, "
          f"Wilson 95% CI [{_fmt(s['wilson_ci_lo'])}, {_fmt(s['wilson_ci_hi'])}])")

    _row("Max coverage", s["max_coverage"])
    _row("Final coverage", s["final_coverage"])
    _row("Steps to completion (success)", s["steps_to_success"])
    _row("Plan latency (ms, pooled replans)", s["latency_ms"],
         keys=("median", "mean", "iqr", "n"))

    print(f"  Contact consistency: violations/free-step = "
          f"{_fmt(s['cc_violation_frac_given_free'])}  "
          f"({s['cc_violations']}/{s['cc_free_steps']} steps)   "
          f"free-step frac = {_fmt(s['cc_free_step_frac'])} "
          f"of {s['cc_horizon_steps']} horizon steps")

    _row("Obj disp predicted (px)", s["obj_disp_pred_px"])
    _row("Obj disp realized (px)", s["obj_disp_real_px"])
    _row("Obj disp error (px)", s["obj_disp_err_px"])
    _row("Obj disp bias, pred-real (px)", s["obj_disp_bias_px"])
    _row("Obj disp direction cos", s["obj_disp_cos"])
    _row("Pred vs realized kp err (px)", s["pred_kp_err_px"])
    _row("Plan spread (px)", s["plan_spread_px"])
    _row("Object traj spread (px)", s["obj_spread_px"])
    _row("Rigidity dev (px)", s["rigid_dev_px"])

    ab = s["abstain_rate"].get("mean", float("nan"))
    if not np.isnan(ab) and ab > 0:
        print(f"  ! abstain rate {_fmt(ab)} -> every pred_* / obj_disp_* number above is "
              f"conditioned on the replans that returned an object traj")


def _flatten(s):
    """Nested summary -> one flat CSV row."""
    row = {k: s[k] for k in (
        "planner", "batch_size", "n_episodes", "n_seeds",
        "success_rate", "wilson_ci_lo", "wilson_ci_hi", "n_success",
        "cc_free_step_frac", "cc_violation_frac", "cc_violation_frac_given_free",
        "cc_free_steps", "cc_violations", "cc_horizon_steps",
    )}
    row["seeds"] = "|".join(str(x) for x in s["seeds"])
    for name in ("max_coverage", "final_coverage", "steps_to_success", "latency_ms",
                 "obj_disp_pred_px", "obj_disp_real_px", "obj_disp_err_px",
                 "obj_disp_bias_px", "obj_disp_cos", "pred_kp_err_px",
                 "plan_spread_px", "obj_spread_px", "rigid_dev_px", "abstain_rate"):
        for stat, val in s[name].items():
            row[f"{name}_{stat}"] = val
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_root", type=str,
                   help="dir holding the *.jsonl rollout files (searched recursively)")
    p.add_argument("--csv", type=str, default=None,
                   help="write the flat (planner, batch_size) table here")
    p.add_argument("--episodes_csv", type=str, default=None,
                   help="write the pooled per-episode rows here -> what graph.py reads")
    p.add_argument("--out", type=str, default=None,
                   help="write the full nested summary as JSON here")
    args = p.parse_args()

    root = Path(args.results_root)
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")

    df = load_episodes(root)
    print(f"[post] {len(df)} episodes from {df['src'].nunique()} run files under {root}")

    summaries = []
    for (planner, b), grp in df.groupby(["planner", "batch_size"], sort=True):
        s = summarize_group(grp)
        summaries.append(s)
        print_summary(s)

    summaries.sort(key=lambda s: (s["planner"], s["batch_size"]))

    # flag holes in the sweep -> a missing seed is easy to miss in a wall of numbers
    seen = {(s["planner"], s["batch_size"]) for s in summaries}
    planners_present = {s["planner"] for s in summaries}
    missing = [(pl, b) for pl in sorted(planners_present)
               for b in BATCH_SIZES if (pl, b) not in seen]
    if missing:
        print("\nMissing (planner, batch_size) runs:")
        for pl, b in missing:
            print(f"  - {pl} / B={b}")
    for s in summaries:
        if s["n_seeds"] < 3:
            print(f"[warn] {s['planner']} B={s['batch_size']} has only "
                  f"{s['n_seeds']} seed(s)")

    if args.csv:
        pd.DataFrame([_flatten(s) for s in summaries]).to_csv(args.csv, index=False)
        print(f"\nSaved summary CSV -> {args.csv}")
    if args.episodes_csv:
        df.drop(columns=list(POOLED_LIST_COLS)).to_csv(args.episodes_csv, index=False)
        print(f"Saved per-episode CSV -> {args.episodes_csv}")
    if args.out:
        Path(args.out).write_text(json.dumps(summaries, indent=2, default=float))
        print(f"Saved nested summary -> {args.out}")


if __name__ == "__main__":
    main()
