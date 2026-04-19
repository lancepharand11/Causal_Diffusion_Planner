"""
Quick sanity-check: plot 5 (static_map, movable_map) pairs from a zarr replay.

Usage:
    python -m envs_training.training_offline_methods.visualizer <path_to_replay.zarr> [--seq]

    
Flags:
    --seq   Show 5 sequential samples starting from a random offset (default: 5 random samples)
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import zarr


def print_dataset_stats(root):
    """Print min, max, mean, std for every numeric dataset and episode-level info."""
    data = root["data"]

    numeric_datasets = [
        "all_poses", "box_placed", "target_box_idx",
        "goal_box_position", "goal_robot_position",
        "static_map", "movable_map", "rgb", "rgb_unrotated",
    ]
    print("=" * 60)
    print("Dataset statistics")
    print("=" * 60)
    for name in numeric_datasets:
        if name not in data:
            continue
        arr = data[name][:]
        print(f"\n{name}  shape={arr.shape}  dtype={arr.dtype}")

        # per-channel stats for all_poses: x, y, theta
        if name == "all_poses":
            labels = ["x", "y", "θ"]
            for ch, label in enumerate(labels):
                col = arr[:, :, ch]
                valid = col[~np.isnan(col)]
                print(f"  {label}:  min={valid.min():.4f}  max={valid.max():.4f}  "
                      f"mean={valid.mean():.4f}  std={valid.std():.4f}")
            nan_count = np.isnan(arr).sum()
            if nan_count > 0:
                print(f"  NaNs={nan_count} (padding)")
            continue

        if np.issubdtype(arr.dtype, np.floating):
            nan_count = np.isnan(arr).sum()
            valid = arr[~np.isnan(arr)] if nan_count > 0 else arr
            print(f"  min={valid.min():.4f}  max={valid.max():.4f}  "
                  f"mean={valid.mean():.4f}  std={valid.std():.4f}"
                  + (f"  NaNs={nan_count}" if nan_count > 0 else ""))
        else:
            print(f"  min={arr.min()}  max={arr.max()}  "
                  f"mean={arr.astype(np.float64).mean():.4f}  "
                  f"std={arr.astype(np.float64).std():.4f}")

    # string datasets
    for name in ["skill_label", "in_contact_with"]:
        if name not in data:
            continue
        arr = data[name][:]
        unique, counts = np.unique(arr, return_counts=True)
        print(f"\n{name}  len={len(arr)}  unique values:")
        for val, cnt in zip(unique, counts):
            label = repr(val) if val == "" else val
            print(f"  {label}: {cnt}  ({100*cnt/len(arr):.1f}%)")

    # episode info
    if "meta" in root and "episode_ends" in root["meta"]:
        ends = root["meta"]["episode_ends"][:]
        lengths = np.diff(np.concatenate([[0], ends]))
        print(f"\nEpisodes: {len(ends)}")
        print(f"  total steps: {ends[-1]}")
        print(f"  episode lengths: min={lengths.min()}  max={lengths.max()}  "
              f"mean={lengths.mean():.1f}  std={lengths.std():.1f}")

    print("\n" + "=" * 60 + "\n")


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python -m envs_training.training_offline_methods.visualizer <replay.zarr> [--seq]")
        sys.exit(1)

    sequential = "--seq" in sys.argv
    zarr_path = [a for a in sys.argv[1:] if not a.startswith("--")][0]

    root = zarr.open_group(zarr_path, mode="r")
    data = root["data"]

    print_dataset_stats(root)

    n_steps = data["static_map"].shape[0]
    k = min(5, n_steps)

    if sequential:
        start = np.random.randint(0, max(1, n_steps - k))
        indices = np.arange(start, start + k)
    else:
        indices = np.sort(np.random.choice(n_steps, size=k, replace=False))

    # load per-step metadata for sampled indices
    skills = data["skill_label"][:] if "skill_label" in data else None
    contacts = data["in_contact_with"][:] if "in_contact_with" in data else None
    target_idx = data["target_box_idx"][:] if "target_box_idx" in data else None

    # occupancy maps
    fig1, axes1 = plt.subplots(2, len(indices), figsize=(3 * len(indices), 6))
    if len(indices) == 1:
        axes1 = axes1[:, np.newaxis]

    for col, idx in enumerate(indices):
        static = data["static_map"][idx]
        movable = data["movable_map"][idx]

        # build subtitle with step metadata
        parts = [f"t={idx}"]
        if skills is not None:
            parts.append(skills[idx])
        if target_idx is not None and target_idx[idx] >= 0:
            parts.append(f"box={target_idx[idx]}")
        if contacts is not None and contacts[idx] != "":
            parts.append(f"contact={contacts[idx]}")
        subtitle = "  ".join(parts)

        axes1[0, col].imshow(static, cmap="gray", vmin=0, vmax=1)
        axes1[0, col].set_title(f"static\n{subtitle}", fontsize=8)
        axes1[0, col].axis("off")

        axes1[1, col].imshow(movable, cmap="gray", vmin=0, vmax=1)
        axes1[1, col].set_title(f"movable\n{subtitle}", fontsize=8)
        axes1[1, col].axis("off")

    fig1.suptitle(f"Occupancy maps  ({zarr_path})", fontsize=12)
    fig1.tight_layout()

    # RGB images (rotated + unrotated)
    has_unrotated = "rgb_unrotated" in data
    n_rgb_rows = 2 if has_unrotated else 1
    fig2, axes2 = plt.subplots(n_rgb_rows, len(indices), figsize=(4 * len(indices), 4 * n_rgb_rows))
    if len(indices) == 1 and n_rgb_rows == 1:
        axes2 = np.array([[axes2]])
    elif len(indices) == 1:
        axes2 = axes2[:, np.newaxis]
    elif n_rgb_rows == 1:
        axes2 = axes2[np.newaxis, :]

    for col, idx in enumerate(indices):
        parts = [f"t={idx}"]
        if skills is not None:
            parts.append(skills[idx])
        subtitle = "  ".join(parts)

        axes2[0, col].imshow(data["rgb"][idx])
        axes2[0, col].set_title(f"rgb (rotated)\n{subtitle}", fontsize=8)
        axes2[0, col].axis("off")

        if has_unrotated:
            axes2[1, col].imshow(data["rgb_unrotated"][idx])
            axes2[1, col].set_title(f"rgb (unrotated)\n{subtitle}", fontsize=8)
            axes2[1, col].axis("off")

    fig2.suptitle(f"RGB  ({zarr_path})", fontsize=12)
    fig2.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()
