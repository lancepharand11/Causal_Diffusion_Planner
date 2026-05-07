"""
Precompute the `next_push_goal` field in a collector zarr.

For each timestep, stores the goal slot of the *upcoming* PushBoxToGoal in the same
episode. NavigateTo steps inherit the next push's goal so the model has an approach-
side signal during the approach phase. PushBoxToGoal steps store their own goal.
Steps with no upcoming push (post-final-push buffer frames, invalid skills) are NaN.

Run once per zarr before training:
    python -m trajectory_planner.preprocess_next_push_goal --zarr <path>

Errors out if `next_push_goal` already exists. Pass --force to overwrite.
"""
import argparse
import sys
import numpy as np
import zarr


NAVIGATE_TO = "NavigateTo"
PUSH_BOX_TO_GOAL = "PushBoxToGoal"


def compute_next_push_goal(skill_label, goal_box_position, episode_ends):
    """
    Returns (T, 2) float32. NaN for steps with no upcoming push.

    Reverse-walks each episode so each NavigateTo inherits the goal of the
    PushBoxToGoal it leads into. Multi-box episodes work naturally — NavTo_k
    inherits Push_k's goal.
    """
    T = int(len(skill_label))
    out = np.full((T, 2), np.nan, dtype=np.float32)

    ep_start = 0
    for ep_end in episode_ends:
        ep_end = int(ep_end)
        upcoming = np.array([np.nan, np.nan], dtype=np.float32)
        for t in range(ep_end - 1, ep_start - 1, -1):
            label = str(skill_label[t])
            if label == PUSH_BOX_TO_GOAL:
                cand = np.asarray(goal_box_position[t], dtype=np.float32)
                if not np.any(np.isnan(cand)):
                    upcoming = cand
                out[t] = upcoming
            elif label == NAVIGATE_TO:
                out[t] = upcoming
            # else: leave as nan (INVALID skill, etc.)
        ep_start = ep_end
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Precompute next_push_goal field in a collector zarr."
    )
    parser.add_argument(
        "--zarr", required=True,
        help="Path to the zarr root (same as TrainConfig.zarr_path).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Overwrite an existing next_push_goal field.",
    )
    args = parser.parse_args()

    root = zarr.open(args.zarr, mode="a")
    data = root["data"]
    meta = root["meta"]

    if "next_push_goal" in data:
        if not args.force:
            print(
                f"[error] 'next_push_goal' already exists in {args.zarr}/data. "
                "Re-run with --force to overwrite.",
                file=sys.stderr,
            )
            sys.exit(1)
        del data["next_push_goal"]

    skill_label = data["skill_label"][:]
    goal_box_position = data["goal_box_position"][:]
    episode_ends = meta["episode_ends"][:]

    print(f"[info] timesteps={len(skill_label)} episodes={len(episode_ends)}")

    out = compute_next_push_goal(skill_label, goal_box_position, episode_ends)

    n_nan = int(np.isnan(out[:, 0]).sum())
    n_total = out.shape[0]
    print(
        f"[info] next_push_goal: {n_total - n_nan}/{n_total} steps have an upcoming push, "
        f"{n_nan} are NaN (post-final-push frames or invalid skills)"
    )

    # match chunking of goal_box_position so I/O patterns stay consistent
    chunks = data["goal_box_position"].chunks
    data.create_dataset("next_push_goal", data=out, chunks=chunks, overwrite=False)
    print(f"[info] wrote next_push_goal to {args.zarr}/data")


if __name__ == "__main__":
    main()