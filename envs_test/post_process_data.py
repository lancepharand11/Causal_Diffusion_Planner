"""
Post-process EvalRecorder JSONL files into the eval-table metric block.

Two modes:
    - per-run: <eval_out_dir> has per-env subfolders (cluster_delivery_env/,
      pallet_staging_env/, U_shape_env/), each holding <run_tag>.jsonl + .meta.json.
      One summary + CSV per env, env name appended to --out / --csv paths.
    - tree walk (--all): treat <eval_out_dir> as the eval_results root and walk
      <model_variant>/<run_id>/<env_name>/*.jsonl. Writes one CSV per
      (model_variant, env) under each model dir + a master CSV.

Skips during walk:
    - top-level dirs in SKIP_TOPLEVEL (e.g. Extra/)
    - anything matching _is_backup_name (*backup*/back_*)
    - hidden/underscore dirs like _offline_recompute_fallback

! stats are computed post-hoc here, never inside the eval loop.

Per-run, groups by (model_name, tolerance) and reports:
    - Success %                + Wilson CI
    - SPL per placed box       (mean, IQR, max)         pooled
    - Inference latency (ms)   (mean, IQR, min, max)    pooled
    - Steps to completion      (mean, IQR, min, max)    success eps only
    - Wall-time s to complete  (mean, IQR, min, max)    success eps only
    - Boxes-placed fraction    (mean, IQR, std, n, min, max) + 95% CI over episodes
    - Robot-wall coll / ep     (mean, IQR, min, max)
    - Object-wall coll / ep    (mean, IQR, min, max)
    - Failure-mode counts      (timeout, placed_box_knocked, success)
    - Termination counts       (the refinement of the 3 bins above)

Usage:
    python post_process_data.py <eval_out_dir>
    python post_process_data.py <eval_out_dir> --out summary.json --csv table.csv
    python post_process_data.py eval_results --all
    python post_process_data.py eval_results --all --master eval_results/all_results.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint


# helpers
def _iqr(arr):
    """Q3 - Q1, nan on empty."""
    if len(arr) == 0:
        return float("nan")
    q1, q3 = np.percentile(arr, [25, 75])
    return float(q3 - q1)


def _stats(arr, want=("mean", "iqr", "min", "max")):
    """
    args:
        - arr: 1D array-like, nans dropped
        - want: tuple of stat names to compute

    returns: dict {stat: value}, nan on every key if empty ("n" -> 0).
    """
    a = np.asarray(arr, dtype=np.float64)
    a = a[~np.isnan(a)]
    out = {}
    if len(a) == 0:
        for s in want:
            out[s] = 0 if s == "n" else float("nan")
        return out
    if "mean" in want:
        out["mean"] = float(a.mean())
    if "median" in want:
        out["median"] = float(np.median(a))
    if "iqr" in want:
        out["iqr"] = _iqr(a)
        
    # data for CI calc
    if "std" in want:
        out["std"] = float(a.std(ddof=1)) if len(a) > 1 else float("nan")
    if "n" in want:
        out["n"] = int(len(a))
    # 95% CI on the mean. episodes are the independent unit so n = #episodes
    if "ci95" in want:
        if len(a) > 1:
            sem = a.std(ddof=1) / np.sqrt(len(a))
            out["ci95_lo"] = float(a.mean() - 1.96 * sem)
            out["ci95_hi"] = float(a.mean() + 1.96 * sem)
        else:
            out["ci95_lo"] = out["ci95_hi"] = float("nan")
    if "min" in want:
        out["min"] = float(a.min())
    if "max" in want:
        out["max"] = float(a.max())
    return out


def _pool_lists(series):
    """Concat a Series of list/array entries -> one flat float64 array."""
    chunks = [np.asarray(x, dtype=np.float64) for x in series if len(x) > 0]
    if not chunks:
        return np.array([], dtype=np.float64)
    return np.concatenate(chunks)


# termination labels
TERMINATION_VALUES = (
    "SUCCESS",
    "DISTURB_BY_BOX",
    "DISTURB_BY_ROBOT",
    "TIMEOUT_WEDGED",
    "TIMEOUT_SLOW",
)

# JSONLs written before the 5-way split have no `termination` field. we do NOT
# guess a label from the 3 coarse bins -> those episodes are marked here instead
LEGACY_TERMINATION = "UNSPECIFIED"

# appended to every aggregate CSV name to get its per-episode counterpart
EPISODE_CSV_SUFFIX = "_episodes"


def _warn_legacy_terminations(ep_rows):
    """Flag episodes from pre-5-way-split JSONLs so they aren't silently pooled."""
    n = sum(1 for r in ep_rows if r["termination"] == LEGACY_TERMINATION)
    if n:
        print(f"[warn] {n}/{len(ep_rows)} episodes have no `termination` field "
              f"(JSONL predates the 5-way split) -> marked {LEGACY_TERMINATION}")


def _termination_series(df):
    """
    `termination` column as strings, LEGACY_TERMINATION where absent/blank.

    args:
        - df: episode DataFrame from one run's JSONL
    returns: pd.Series of str, same index as df
    """
    if len(df) == 0:
        return pd.Series(dtype=object)
    if "termination" not in df:
        return pd.Series([LEGACY_TERMINATION] * len(df), index=df.index)
    s = df["termination"].fillna("").astype(str)
    return s.where(s.isin(TERMINATION_VALUES), LEGACY_TERMINATION)


def episode_rows(jsonl_path, model_variant=None, env_name="", run_id=""):
    """
    One row per evaluation episode -> the raw inputs behind every aggregate.

    Keeps the numerator (n_placed) and denominator (M) separate so BPF and any
    CI on it can be recomputed downstream

    args:
        - jsonl_path: path to <run_tag>.jsonl written by EvalRecorder
        - model_variant: dir-level variant name; falls back to meta model_name
        - env_name, run_id: tree-walk context, blank in per-run mode
    returns: list of dicts, one per episode
    """
    jsonl_path = Path(jsonl_path)
    meta_path = jsonl_path.parent / (jsonl_path.stem + ".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    df = pd.read_json(jsonl_path, lines=True)
    if len(df) == 0:
        return []

    meta_model_name = meta.get("model_name", jsonl_path.stem)
    tolerance = float(meta.get("tolerance", float("nan")))
    term = _termination_series(df)

    rows = []
    for i, rec in df.iterrows():
        rows.append({
            "model_variant": model_variant or meta_model_name,
            "meta_model_name": meta_model_name,
            "env": env_name,
            "run_id": run_id,
            "tolerance": tolerance,
            "episode_idx": int(rec.get("episode", i)),
            "seed": int(rec.get("seed", -1)),
            "n_placed": int(rec.get("boxes_placed", 0)),
            "M": int(rec.get("n_boxes_total", meta.get("n_goals", 0))),
            "termination": term.loc[i],
            "success": bool(rec.get("success", False)),
            "failure_mode": rec.get("failure_mode") or "",
            "steps": int(rec.get("steps", 0)),
            "wall_time_s": float(rec.get("wall_time_s", float("nan"))),
        })
    return rows


# per-run summary
def summarize_run(jsonl_path):
    """
    Load one (model, tolerance) JSONL + matching .meta.json -> metric dict.

    args:
        - jsonl_path: path to <run_tag>.jsonl written by EvalRecorder

    returns: dict w/ success rate + Wilson CI, pooled SPL / latency stats,
             success-only step + wall-time stats, boxes-placed frac, wall
             collision stats (robot + object channels), failure-mode counts.
    """
    jsonl_path = Path(jsonl_path)
    meta_path = jsonl_path.parent / (jsonl_path.stem + ".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    df = pd.read_json(jsonl_path, lines=True)

    return summarize_frame(
        df,
        model_name=meta.get("model_name", jsonl_path.stem),
        tolerance=float(meta.get("tolerance", float("nan"))),
    )


def summarize_frame(df, model_name, tolerance):
    """
    Same metric block as summarize_run, but on an already-loaded frame -> lets
    callers pool seeds before any stat is computed.

    args:
        - df: episode DataFrame (one or more JSONLs concatenated)
        - model_name, tolerance: labels for the returned block
    """
    n_episodes = len(df)

    # success % + Wilson 95% CI
    n_success = int(df["success"].sum()) if n_episodes else 0
    success_rate = (n_success / n_episodes) if n_episodes else float("nan")
    if n_episodes:
        wilson_lo, wilson_hi = proportion_confint(
            n_success, n_episodes, alpha=0.05, method="wilson"
        )
    else:
        wilson_lo, wilson_hi = float("nan"), float("nan")

    # SPL per placed box -> pooled across all eps (more samples = tighter)
    spl_pool = _pool_lists(df["spl_per_box"]) if "spl_per_box" in df else np.array([])
    spl_stats = _stats(spl_pool, want=("mean", "iqr", "max"))

    # inference latency -> pooled across every inference call in every ep
    lat_pool = _pool_lists(df["inference_latency_ms"]) if "inference_latency_ms" in df else np.array([])
    lat_stats = _stats(lat_pool, want=("mean", "iqr", "min", "max"))

    # time to completion -> success eps only
    df_succ = df[df["success"] == True]
    steps_stats = _stats(df_succ["steps"].to_numpy(dtype=np.float64),
                         want=("mean", "iqr", "min", "max"))
    wall_stats = _stats(df_succ["wall_time_s"].to_numpy(dtype=np.float64),
                        want=("mean", "iqr", "min", "max"))

    # boxes-placed fraction -> across ALL eps
    if "boxes_placed" in df and "n_boxes_total" in df:
        bp_frac = (df["boxes_placed"].to_numpy(dtype=np.float64)
                   / df["n_boxes_total"].to_numpy(dtype=np.float64))
    else:
        bp_frac = df["boxes_placed_frac"].to_numpy(dtype=np.float64)
    bp_stats = _stats(bp_frac, want=("mean", "iqr", "std", "n", "ci95", "min", "max"))

    # wall collisions -> robot + object channels kept separate
    rw = df["wall_collisions_robot"].to_numpy(dtype=np.float64)
    bw = df["wall_collisions_object"].to_numpy(dtype=np.float64)
    rw_stats = _stats(rw, want=("mean", "iqr", "min", "max"))
    bw_stats = _stats(bw, want=("mean", "iqr", "min", "max"))

    # failure-mode counts -> {success, timeout, placed_box_knocked}
    fm = df["failure_mode"] if n_episodes else pd.Series(dtype=object)
    counts = {
        "success": int((df["success"] == True).sum()) if n_episodes else 0,
        "timeout": int((fm == "timeout").sum()),
        "placed_box_knocked": int((fm == "placed_box_knocked").sum()),
    }

    # termination counts -> the 5-way refinement of the 3 failure-mode bins
    term = _termination_series(df)
    term_counts = {t: int((term == t).sum()) for t in TERMINATION_VALUES}
    term_counts[LEGACY_TERMINATION] = int((term == LEGACY_TERMINATION).sum())

    return {
        "model": model_name,
        "tolerance": tolerance,
        "n_episodes": int(n_episodes),
        "terminations": term_counts,
        "success_rate": success_rate,
        "wilson_ci_lo": float(wilson_lo),
        "wilson_ci_hi": float(wilson_hi),
        "spl_per_box": spl_stats,
        "latency_ms": lat_stats,
        "steps_to_complete": steps_stats,  # success only
        "wall_time_to_complete_s": wall_stats,  # success only
        "boxes_placed_frac": bp_stats,
        "wall_coll_robot": rw_stats,
        "wall_coll_object": bw_stats,
        "failure_modes": counts,
    }


# pretty print
def _fmt(v, ndigits=3):
    if isinstance(v, float):
        if np.isnan(v):
            return "nan"
        return f"{v:.{ndigits}f}"
    return str(v)


def print_summary(s):
    """Dump one run's metric block to stdout."""
    print(f"\n{'='*70}")
    print(f"  Model: {s['model']}   |   Tolerance: {_fmt(s['tolerance'], 4)} m   "
          f"|   N = {s['n_episodes']}")
    print(f"{'='*70}")
    print(f"  Success rate: {_fmt(s['success_rate'])} "
          f"(Wilson 95% CI: [{_fmt(s['wilson_ci_lo'])}, {_fmt(s['wilson_ci_hi'])}])")
    print(f"  Failure modes: success={s['failure_modes']['success']}  "
          f"timeout={s['failure_modes']['timeout']}  "
          f"placed_box_knocked={s['failure_modes']['placed_box_knocked']}")
    term = s.get("terminations", {})
    if term:
        print("  Terminations: " + "  ".join(
            f"{k}={v}" for k, v in term.items() if v
        ))

    def _row(name, d, keys):
        parts = []
        for k in keys:
            v = d.get(k, float("nan"))
            parts.append(f"{k}={_fmt(v)}")
        print(f"  {name} " + "  ".join(parts))

    _row("SPL (per placed box, pooled)",
         s["spl_per_box"], ["mean", "iqr", "max"])
    _row("Inference latency (ms, pooled)",
         s["latency_ms"], ["mean", "iqr", "min", "max"])
    _row("Steps to complete (success eps)",
         s["steps_to_complete"], ["mean", "iqr", "min", "max"])
    _row("Wall time s (success eps)",
         s["wall_time_to_complete_s"], ["mean", "iqr", "min", "max"])
    bp = s["boxes_placed_frac"]
    print(f"  Boxes placed fraction: {_fmt(bp.get('mean'))} "
          f"(95% CI: [{_fmt(bp.get('ci95_lo'))}, {_fmt(bp.get('ci95_hi'))}], "
          f"n={bp.get('n', 0)} episodes)")
    _row("Boxes placed fraction",
         bp, ["mean", "iqr", "min", "max"])
    _row("Wall collisions: robot/ep",
         s["wall_coll_robot"], ["mean", "iqr", "min", "max"])
    _row("Wall collisions: object/ep",
         s["wall_coll_object"], ["mean", "iqr", "min", "max"])


def _flatten_for_csv(s):
    """Nested summary dict -> single-row dict for CSV export."""
    row = {
        "model": s["model"],
        "tolerance": s["tolerance"],
        "n_episodes": s["n_episodes"],
        "success_rate": s["success_rate"],
        "wilson_ci_lo": s["wilson_ci_lo"],
        "wilson_ci_hi": s["wilson_ci_hi"],
        "fm_success": s["failure_modes"]["success"],
        "fm_timeout": s["failure_modes"]["timeout"],
        "fm_placed_box_knocked": s["failure_modes"]["placed_box_knocked"],
    }
    # 5-way termination counts alongside (not replacing) the fm_* bins
    for t, c in s.get("terminations", {}).items():
        row[f"term_{t.lower()}"] = c
    for block_name, block in [
        ("spl", s["spl_per_box"]),
        ("lat_ms", s["latency_ms"]),
        ("steps", s["steps_to_complete"]),
        ("wall_s", s["wall_time_to_complete_s"]),
        ("bp_frac", s["boxes_placed_frac"]),
        ("wc_robot", s["wall_coll_robot"]),
        ("wc_object", s["wall_coll_object"]),
    ]:
        for stat, val in block.items():
            row[f"{block_name}_{stat}"] = val
    return row


# tree-walk config
ENV_SUBDIRS = ("cluster_delivery_env", "pallet_staging_env", "U_shape_env")

# expected coverage per env category
ORIGINAL_ENVS = ("cluster_delivery_env", "pallet_staging_env", "U_shape_env")
TRAINING_DIST_ENVS = tuple(f"training_dist_{i}_env" for i in range(1, 8))
# OLD: 1 cm tolerance dropped from the eval protocol
# ORIGINAL_TOLS = (0.01, 0.02, 0.04)
ORIGINAL_TOLS = (0.02, 0.04)
TRAINING_DIST_TOLS = (0.02, 0.04)

# top-level dirs to skip entirely when walking the eval_results root
# OLD: OLD/ holds superseded runs -> was being walked as a model_variant
# SKIP_TOPLEVEL = {"Extra"}
SKIP_TOPLEVEL = {"Extra", "OLD"}


def _is_backup_name(name: str) -> bool:
    """
    True if a directory name marks a superseded/backup run.
    Matches `backup` anywhere (case insensitive) and the `back_<id>` prefix
    used in joint_no_guidance/back_3673781.
    """
    low = name.lower()
    return ("backup" in low) or low.startswith("back_")


def _suffix_path(p: Path, suffix: str) -> Path:
    """Insert `_<suffix>` before ext -> summary.json -> summary_<env>.json."""
    return p.with_name(f"{p.stem}_{suffix}{p.suffix}")


def discover_runs(root_dir: Path):
    """
    Walk eval_results root and yield (model_variant, run_id, env_name, env_dir).

    Layout: <root>/<model_variant>/<run_id>/<env_name>/*.jsonl
    Skips:
        - top-level dirs in SKIP_TOPLEVEL (e.g. Extra)
        - any run_dir or env_dir whose name matches _is_backup_name
        - hidden / underscore dirs like _offline_recompute_fallback
    """
    for model_dir in sorted(root_dir.iterdir()):
        if not model_dir.is_dir() or model_dir.name in SKIP_TOPLEVEL:
            continue
        if _is_backup_name(model_dir.name):
            continue
        model_variant = model_dir.name
        for run_dir in sorted(model_dir.iterdir()):
            if not run_dir.is_dir() or _is_backup_name(run_dir.name):
                continue
            if run_dir.name.startswith("_") or run_dir.name.startswith("."):
                continue
            for env_dir in sorted(run_dir.iterdir()):
                if not env_dir.is_dir() or _is_backup_name(env_dir.name):
                    continue
                if env_dir.name.startswith("_") or env_dir.name.startswith("."):
                    continue
                yield model_variant, run_dir.name, env_dir.name, env_dir


def _expected_tols_for_env(env_name: str):
    if env_name in ORIGINAL_ENVS:
        return ORIGINAL_TOLS
    if env_name in TRAINING_DIST_ENVS:
        return TRAINING_DIST_TOLS
    return ()


def process_root_tree(root_dir: Path, master_csv: Path | None,
                      per_csv_subdir: str | None = None):
    """
    Walk root_dir, summarize every run, write per-(model_variant, env) CSVs
    plus a master CSV

    args:
        - root_dir: eval_results root
        - master_csv: path for the combined CSV (default <root>/all_results.csv)
        - per_csv_subdir: optional subdir of <root> to dump every per-(model, env)
                          CSV into instead of placing under each model dir

    returns: (per_model_env, all_rows, missing)
    """
    per_model_env: dict[tuple[str, str], list[dict]] = {}
    # raw per-episode rows, keyed the same way as the aggregates
    per_model_env_eps: dict[tuple[str, str], list[dict]] = {}

    for model_variant, run_id, env_name, env_dir in discover_runs(root_dir):
        jsonl_files = sorted(env_dir.glob("*.jsonl"))
        if not jsonl_files:
            print(f"[skip] no *.jsonl in {env_dir}")
            continue

        print(f"\n--- {model_variant} | {run_id} | {env_name} ---")
        for jp in jsonl_files:
            s = summarize_run(jp)
            # override meta model_name w/ the dir name so variants like
            # interleave_dps and interleave_mpgd stay distinguished
            s["meta_model_name"] = s["model"]
            s["model"] = model_variant
            s["env"] = env_name
            s["run_id"] = run_id
            per_model_env.setdefault((model_variant, env_name), []).append(s)
            per_model_env_eps.setdefault((model_variant, env_name), []).extend(
                episode_rows(jp, model_variant=model_variant,
                             env_name=env_name, run_id=run_id)
            )
            print_summary(s)

    # write per-(model_variant, env) CSVs
    all_rows: list[dict] = []
    all_ep_rows: list[dict] = []
    for (model_variant, env_name), summaries in sorted(per_model_env.items()):
        summaries.sort(key=lambda s: s["tolerance"])
        rows = []
        for s in summaries:
            row = {
                "model_variant": model_variant,
                "env": env_name,
                "run_id": s.get("run_id", ""),
            }
            flat = _flatten_for_csv(s)
            flat["meta_model_name"] = s.get("meta_model_name", "")
            row.update(flat)
            rows.append(row)

        if per_csv_subdir is not None:
            out_dir = root_dir / per_csv_subdir
        else:
            out_dir = root_dir / model_variant
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{model_variant}_{env_name}.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"Saved per-(model,env) CSV -> {out_path}")
        all_rows.extend(rows)

        # per-episode CSV alongside the aggregate one
        ep_rows = per_model_env_eps.get((model_variant, env_name), [])
        if ep_rows:
            ep_path = out_dir / f"{model_variant}_{env_name}{EPISODE_CSV_SUFFIX}.csv"
            pd.DataFrame(ep_rows).to_csv(ep_path, index=False)
            print(f"Saved per-episode CSV -> {ep_path}")
            all_ep_rows.extend(ep_rows)

    # master CSV -> concat every row produced above
    if master_csv is None:
        master_csv = root_dir / "all_results.csv"
    master_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(master_csv, index=False)
    print(f"\nSaved master CSV -> {master_csv}")

    # master per-episode CSV -> one row per episode across every run
    master_ep_csv = _suffix_path(master_csv, EPISODE_CSV_SUFFIX.lstrip("_"))
    pd.DataFrame(all_ep_rows).to_csv(master_ep_csv, index=False)
    print(f"Saved master per-episode CSV -> {master_ep_csv}")
    _warn_legacy_terminations(all_ep_rows)

    # figure out missing (model_variant, env, tol) combos
    observed: dict[tuple[str, str], set[float]] = {}
    for (mv, env), summaries in per_model_env.items():
        observed[(mv, env)] = {round(float(s["tolerance"]), 4) for s in summaries}

    model_variants = sorted({mv for (mv, _) in per_model_env.keys()})
    missing: list[tuple[str, str, float]] = []
    for mv in model_variants:
        envs_for_mv = {env for (m, env) in per_model_env.keys() if m == mv}
        has_original = any(e in ORIGINAL_ENVS for e in envs_for_mv)
        has_training = any(e in TRAINING_DIST_ENVS for e in envs_for_mv)
        expected_envs: list[str] = []
        if has_original:
            expected_envs.extend(ORIGINAL_ENVS)
        if has_training:
            expected_envs.extend(TRAINING_DIST_ENVS)
        for env in expected_envs:
            expected_tols = _expected_tols_for_env(env)
            got = observed.get((mv, env), set())
            for tol in expected_tols:
                if round(tol, 4) not in got:
                    missing.append((mv, env, tol))

    return per_model_env, all_rows, missing


def main():
    parser = argparse.ArgumentParser(
        description="Post-process eval JSONL files into a summary table."
    )
    parser.add_argument("eval_out_dir", type=str,
                        help=("Directory containing per-env subfolders "
                              f"({', '.join(ENV_SUBDIRS)}); each subfolder holds "
                              "<run_tag>.jsonl files written by EvalRecorder."))
    parser.add_argument("--out", type=str, default=None,
                        help=("Optional base path to save the full nested summary as JSON. "
                              "Env name is appended per file (e.g. summary_cluster_delivery_env.json)."))
    parser.add_argument("--csv", type=str, default=None,
                        help=("Optional base path to save a flat (one row per run) CSV. "
                              "Env name is appended per file."))
    parser.add_argument("--all", action="store_true",
                        help=("Treat <eval_out_dir> as the eval_results root and walk every "
                              "model_variant/run_id/env subtree (skipping Extra/ and any "
                              "*backup* / back_* dirs). Writes one CSV per (model_variant, env) "
                              "under each model dir and one master CSV at --master."))
    parser.add_argument("--master", type=str, default=None,
                        help=("In --all mode, path for the master CSV combining every run "
                              "(defaults to <eval_out_dir>/all_results.csv)."))
    parser.add_argument("--per-csv-subdir", type=str, default=None,
                        help=("In --all mode, optional subdir of <eval_out_dir> to collect "
                              "every per-(model,env) CSV instead of placing each under its "
                              "own model dir."))
    args = parser.parse_args()

    eval_dir = Path(args.eval_out_dir)
    if not eval_dir.is_dir():
        raise SystemExit(f"Not a directory: {eval_dir}")

    if args.all:
        master_csv = Path(args.master) if args.master else None
        per_model_env, all_rows, missing = process_root_tree(
            eval_dir,
            master_csv=master_csv,
            per_csv_subdir=args.per_csv_subdir,
        )
        print(f"\n{'='*70}")
        print(f"  Processed {len(per_model_env)} (model_variant, env) groups, "
              f"{len(all_rows)} (model_variant, env, tol) rows total.")
        print(f"{'='*70}")
        if missing:
            print(f"\nMissing results ({len(missing)}):")
            for mv, env, tol in missing:
                print(f"  - {mv} / {env} / tol={tol}")
        else:
            print("\nNo missing (model_variant, env, tol) combinations detected.")
        return

    # OLD
    # jsonl_files = sorted(eval_dir.glob("*.jsonl"))
    # if not jsonl_files:
    #     raise SystemExit(f"No *.jsonl found in {eval_dir}")
    #
    # summaries = []
    # for jp in jsonl_files:
    #     s = summarize_run(jp)
    #     summaries.append(s)
    #     print_summary(s)
    #
    # summaries.sort(key=lambda s: (s["model"], s["tolerance"]))
    #
    # if args.out:
    #     Path(args.out).write_text(json.dumps(summaries, indent=2, default=float))
    #     print(f"\nSaved full summary -> {args.out}")
    #
    # if args.csv:
    #     df_flat = pd.DataFrame([_flatten_for_csv(s) for s in summaries])
    #     df_flat.to_csv(args.csv, index=False)
    #     print(f"Saved flat CSV  -> {args.csv}")

    out_base = Path(args.out) if args.out else None
    csv_base = Path(args.csv) if args.csv else None

    processed_any = False
    for env_name in ENV_SUBDIRS:
        env_dir = eval_dir / env_name
        if not env_dir.is_dir():
            print(f"\n[skip] {env_name}: no such subdirectory under {eval_dir}")
            continue

        jsonl_files = sorted(env_dir.glob("*.jsonl"))
        if not jsonl_files:
            print(f"\n[skip] {env_name}: no *.jsonl found in {env_dir}")
            continue

        print(f"\n{'#'*70}\n# ENV: {env_name}\n{'#'*70}")

        summaries = []
        ep_rows = []
        for jp in jsonl_files:
            s = summarize_run(jp)
            s["env"] = env_name
            summaries.append(s)
            ep_rows.extend(episode_rows(jp, env_name=env_name))
            print_summary(s)

        # stable sort within env -> (model, tolerance)
        summaries.sort(key=lambda s: (s["model"], s["tolerance"]))

        if out_base is not None:
            out_path = _suffix_path(out_base, env_name)
            out_path.write_text(json.dumps(summaries, indent=2, default=float))
            print(f"\nSaved full summary -> {out_path}")

        if csv_base is not None:
            csv_path = _suffix_path(csv_base, env_name)
            df_flat = pd.DataFrame([_flatten_for_csv(s) for s in summaries])
            df_flat.to_csv(csv_path, index=False)
            print(f"Saved flat CSV -> {csv_path}")

            # per-episode CSV alongside the aggregate one
            ep_path = _suffix_path(csv_path, EPISODE_CSV_SUFFIX.lstrip("_"))
            pd.DataFrame(ep_rows).to_csv(ep_path, index=False)
            print(f"Saved per-episode CSV -> {ep_path}")
            _warn_legacy_terminations(ep_rows)

        processed_any = True

    if not processed_any:
        raise SystemExit(
            f"No env subfolders with *.jsonl found under {eval_dir}. "
            f"Expected one or more of: {', '.join(ENV_SUBDIRS)}"
        )


if __name__ == "__main__":
    main()
