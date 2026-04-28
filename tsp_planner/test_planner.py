"""
Spin up a BoxPushTrainingEnv, snapshot it, run the TSP planner, and plot
the resulting tour over the box/goal layout for a visual sanity check.

Run:
    python -m tsp_planner.test_planner
"""

import argparse

import matplotlib.pyplot as plt

from envs_training.training_offline_methods.env import BoxPushTrainingEnv
from tsp_planner.planner import GTSPPlanner


def plot_tour(env, state, tour: list[str], save_path: str | None = None) -> None:
    """Render the env and overlay the tour as arrows."""
    pos = {"start": state.robot_position}
    for b in state.boxes:
        pos[b.name] = b.position
    for g in state.goals:
        pos[g.name] = g.position
    pos["end"] = state.robot_position  # draw end at the same spot as start

    # render env to RGB; world is centered at (0,0) per renderer config
    env.render(highlight_goal=False, show_goal_labels=False, show_hud=False,
               update_display=False)
    rgb = env.get_rgb_array()
    total_w = env.env_width + 2 * env.wall_thickness + 0.5
    total_h = env.env_height + 2 * env.wall_thickness + 0.5
    extent = (-total_w / 2, total_w / 2, -total_h / 2, total_h / 2)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(rgb, extent=extent, origin="upper", interpolation="nearest")

    ax.scatter(*state.robot_position, c="tab:blue", s=260, marker="*",
               label="robot (start)", edgecolors="black", zorder=4)

    # tour edges -- color by segment kind so alternation is obvious
    closed = tour + [tour[0]]
    for u, v in zip(closed[:-1], closed[1:]):
        p, q = pos[u], pos[v]
        if u == "start" or v == "end" or u == "end":
            color, ls = "white", "--"
        elif u.startswith("box"):
            color, ls = "tab:red", "-"
        else:  # goal -> box
            color, ls = "tab:purple", "-"
        ax.annotate(
            "",
            xy=q, xytext=p,
            arrowprops=dict(arrowstyle="->", color=color, lw=1.8, ls=ls,
                            shrinkA=8, shrinkB=8),
        )

    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_title(f"TSP tour ({len(state.boxes)} boxes, {len(state.goals)} goals)")
    ax.legend(loc="best")

    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        print(f"saved plot to {save_path}")
    else:
        plt.show()


def validate_tour(state, tour: list[str]) -> None:
    """Sanity checks: alternation, full coverage, correct endpoints."""
    n_boxes = len(state.boxes)
    n_goals = len(state.goals)
    assert tour[0] == "start", f"tour must start at 'start', got {tour[0]!r}"
    assert tour[-1] == "end", f"tour must end at 'end', got {tour[-1]!r}"
    assert len(tour) == n_boxes + n_goals + 2, (
        f"tour length {len(tour)} != {n_boxes + n_goals + 2}"
    )

    body = tour[1:-1]  # boxes/goals only
    for i, name in enumerate(body):
        expected = "box" if i % 2 == 0 else "goal"
        assert name.startswith(expected), (
            f"position {i+1} should be a {expected}, got {name!r}"
        )
    assert set(body) == {b.name for b in state.boxes} | {g.name for g in state.goals}, \
        "tour does not visit every box and goal exactly once"
    print("tour validated: alternation + coverage OK")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--save", type=str, default=None,
                        help="Path to save the plot. If omitted, opens a window.")
    args = parser.parse_args()

    env = BoxPushTrainingEnv()
    world_state = env.reset(seed=args.seed)

    planner = GTSPPlanner()
    state = planner.snapshot(world_state, env.attribute_dict)

    print(f"snapshot: {len(state.boxes)} boxes, {len(state.goals)} goals")
    print(f"  robot @ {state.robot_position}")

    tour = planner.solve()
    print(f"tour: {tour}")

    validate_tour(state, tour)
    plot_tour(env, state, tour, save_path=args.save)


if __name__ == "__main__":
    main()
