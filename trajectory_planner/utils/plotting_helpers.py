import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch 


def frame_to_img_vis(frame):
    """
    frame: (C,H,W) or (H,W,C), numpy or torch, values in [0,1] or [0,255].
    Returns img_vis: (H,W,C) float in [0,1].
    """
    # Convert to numpy (H,W,C) as float
    if isinstance(frame, torch.Tensor):
        f = frame.detach().cpu()
        if f.ndim == 3 and f.shape[0] in (1, 3, 4):
            # (C,H,W) -> (H,W,C)
            img = f.permute(1, 2, 0).numpy()
        else:
            img = f.numpy()
    else:
        img = np.asarray(frame)
        # (C,H,W) -> (H,W,C)
        if img.ndim == 3 and img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
            img = np.transpose(img, (1, 2, 0))

    if img.ndim == 2:
        # grayscale (H,W) → (H,W,1), just so shapes are consistent
        img = img[..., None]

    # Convert dtype to float32
    if img.dtype not in (np.float32, np.float64):
        img = img.astype(np.float32)

    max_val = float(img.max()) if img.size > 0 else 0.0
    # If it's likely in [0,255], normalize
    if max_val > 1.5:
        img = img / 255.0

    return np.clip(img, 0.0, 1.0)


def draw_current_with_next(ax, frame_curr, pose_curr, pose_next, title: str):
    """
    Draw on the CURRENT frame:
    - current centroid + heading
    - next centroid (from next frame)
    - arrow from current centroid -> next centroid
    and add a legend explaining these.

    pose_curr / pose_next: (cx, cy, phi, centers)
    centers = (cx_front, cy_front, cx_back, cy_back) or None
    """
    img_vis = frame_to_img_vis(frame_curr)
    ax.imshow(img_vis, origin="upper")
    H_vis, W_vis = img_vis.shape[:2]

    cx0, cy0, phi0, centers0 = pose_curr
    cx1, cy1, phi1, centers1 = pose_next

    if centers0 is None or centers1 is None:
        ax.set_title(title + "\n(detection failed)")
        ax.axis("off")
        return

    cx_front0, cy_front0, cx_back0, cy_back0 = centers0

    # heading from back0 -> front0
    du = cx_front0 - cx_back0
    dv = cy_front0 - cy_back0
    norm = np.hypot(du, dv) + 1e-8
    du_n = du / norm
    dv_n = dv / norm
    arrow_scale = 0.20 * min(H_vis, W_vis)
    dx_img = arrow_scale * du_n
    dy_img = arrow_scale * dv_n

    # current centroid (yellow X)
    ax.scatter([cx0], [cy0], s=60, marker="x", color="yellow")
    # front/back
    ax.scatter([cx_front0], [cy_front0], s=40, marker="o", color="red")
    ax.scatter([cx_back0], [cy_back0], s=40, marker="o", color="blue")
    # heading arrow (yellow)
    ax.arrow(cx0, cy0, dx_img, dy_img, head_width=4, head_length=6, color="yellow")

    # next centroid from next pose (green star)
    cx_next, cy_next, _, _ = pose_next
    ax.scatter([cx_next], [cy_next], s=70, marker="*", color="lime")

    # displacement arrow current -> next (magenta)
    ax.arrow(cx0, cy0, cx_next - cx0, cy_next - cy0,
            head_width=4, head_length=6, color="magenta", alpha=0.7)

    # legend handles
    handles = [
        Line2D([0], [0], marker="x", linestyle="None", color="yellow",
            markersize=8, label="current centroid (t)"),
        Line2D([0], [0], marker="*", linestyle="None", color="lime",
            markersize=10, label="next centroid (t+1)"),
        Line2D([0], [0], color="yellow", linestyle="-",
            label="heading direction"),
        Line2D([0], [0], color="magenta", linestyle="-",
            label="displacement to next"),
    ]
    ax.legend(handles=handles, loc="lower right")

    ax.set_title(f"{title}\nφ_t={phi0:.2f}, φ_t+1={phi1:.2f}")
    ax.axis("off")


def draw_next_pose(ax, frame_next, pose_next, title: str):
    """
    Draw pose overlay on the NEXT frame only, with a small legend.

    pose_next: (cx, cy, phi_world, centers)
    centers = (cx_front, cy_front, cx_back, cy_back) or None
    """
    img_vis = frame_to_img_vis(frame_next)
    ax.imshow(img_vis, origin="upper")
    H_vis, W_vis = img_vis.shape[:2]

    cx, cy, phi_world, centers = pose_next
    if centers is None:
        ax.set_title(title + "\n(detection failed)")
        ax.axis("off")
        return

    cx_front, cy_front, cx_back, cy_back = centers

    du = cx_front - cx_back
    dv = cy_front - cy_back
    norm = np.hypot(du, dv) + 1e-8
    du_n = du / norm
    dv_n = dv / norm
    arrow_scale = 0.20 * min(H_vis, W_vis)
    dx_img = arrow_scale * du_n
    dy_img = arrow_scale * dv_n

    ax.scatter([cx], [cy], s=60, marker="x", color="yellow")
    ax.scatter([cx_front], [cy_front], s=40, marker="o", color="red")
    ax.scatter([cx_back], [cy_back], s=40, marker="o", color="blue")
    ax.arrow(cx, cy, dx_img, dy_img, head_width=4, head_length=6, color="yellow")

    # legend for this panel (simpler)
    handles = [
        Line2D([0], [0], marker="x", linestyle="None", color="yellow",
            markersize=8, label="centroid"),
        Line2D([0], [0], color="yellow", linestyle="-",
            label="heading direction"),
    ]
    ax.legend(handles=handles, loc="lower right")

    ax.set_title(f"{title}\nφ={phi_world:.2f} rad ({np.degrees(phi_world):.1f}°)")
    ax.axis("off")


def plot_pair(step_idx: int,
            curr_frame, curr_pose,
            next_frame, next_pose):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    draw_current_with_next(
        axes[0], curr_frame, curr_pose, next_pose,
        title=f"Current frame t={step_idx}"
    )
    draw_next_pose(
        axes[1], next_frame, next_pose,
        title=f"Next frame t+1={step_idx+1}"
    )
    plt.tight_layout()
    plt.show()
    