"""
Guidance cost functions for the causal diffusion planner.

! IMP: every cost operates on UNNORMALIZED, WORLD-frame tensors. The planner is
responsible for unnormalizing + transforming the predicted trajectories before
calling into here.

Three roles, following the spec in energy_claude.md:
    - Push shaping:   C_place, C_pred
    - Safety:         C_coll_b (box vs placed), C_coll_r (robot vs placed)
    - Mode actuation: C_retreat (gated by m_retreat = soft OR of B_bad and B_placed)
"""

import math
import numpy as np
import torch
import torch.nn.functional as F
from typing import Optional


# helpers
def tweedie_x0(x_t, eps_pred, alpha_bar_t):
    """
    One step clean est by Tweedie formula
    """
    return (x_t - (1 - alpha_bar_t).sqrt() * eps_pred) / alpha_bar_t.sqrt()


def dps_normalize_grad(grad, eps: float = 1e-8):
    """
    Per-sample gradient-norm normalization
    
    args:
        - grad: (B, Tp, D)
    returns: (B, Tp, D) unit-norm gradient per sample.
    ! IMP: caller still multiplies by guidance_scale
    """
    B = grad.shape[0]
    gn = grad.reshape(B, -1).norm(dim=-1, keepdim=True).reshape(B, 1, 1)
    return grad / (gn + eps)


def push_direction(target_current, target_first_pred, eps=1e-7):
    """
    args:
        - target_current: (B, 2) current observed target box position
        - target_first_pred: (B, 2) first predicted target box position

    returns: (B, 2) unit vector of push direction. detached.
    """
    delta = (target_first_pred - target_current).detach()
    mag = torch.norm(delta, dim=-1, keepdim=True).clamp(min=eps)
    return delta / mag


def _phi(e, r):
    """
    Soft linear near-goal slot. phi = 1 at e=0, ramps linearly to 0 at e=r.
    ! IMP: pass a detached tensor in
    """
    return torch.clamp(1.0 - e / r, min=0.0)


def _psi_barrier(x):
    """
    Barrier transform from {Diffusion Planner} for approx hard constraint -> differentiable 
    """
    return torch.exp(x) - x - 1.0


# mode indicatorss
def bad_approach_indicator(robot_pose_world,
                           target_pose_world,
                           goal_pose_world,
                           c_align: float,
                           c_head: float,
                           r_g: float,
                           r_contact: float,
                           eps: float = 1e-7):
    """
    Detects an unscuessful push by doing a soft OR of two pieces
      - position side: robot is on the wrong side of the box w.r.t the push axis
      - heading: robot is close to the box AND box is near the goal AND robot heading
                 points the wrong way

    args:
        - robot_pose_world: (B, 3) [x, y, theta] in WORLD frame at plan start
        - target_pose_world: (B, 2) box xy at plan start
        - goal_pose_world: (B, 2) goal xy
        - c_align: cos threshold for the position-side check (in (0, 1])
        - c_head: cos threshold for the heading check (in (0, 1])
        - r_g: near-goal slot radius (m), used by phi_near
        - r_contact: robot-near-box radius (m), used by w_prox

    returns: (B,) detached scalar in [0, 1].
    """
    with torch.no_grad():
        r_xy = robot_pose_world[..., :2]
        r_th = robot_pose_world[..., 2]

        # the required push axis at plan start
        d_vec = goal_pose_world - target_pose_world
        d_hat = d_vec / d_vec.norm(dim=-1, keepdim=True).clamp(min=eps)

        # position side: cos angle between (box - robot) and push axis
        u_vec = target_pose_world - r_xy
        u_hat = u_vec / u_vec.norm(dim=-1, keepdim=True).clamp(min=eps)
        cos_a = (u_hat * d_hat).sum(dim=-1)

        b_pos = ((c_align - cos_a) / (c_align + 1.0)).clamp(min=0.0)

        # heading side, gated by box-near-goal AND robot-near-box
        e_box_goal = (target_pose_world - goal_pose_world).norm(dim=-1)
        phi_near = _phi(e_box_goal, r_g)

        d_robot_box = (r_xy - target_pose_world).norm(dim=-1)
        w_prox = (1.0 - d_robot_box / r_contact).clamp(min=0.0)

        theta_d = torch.atan2(d_hat[..., 1], d_hat[..., 0])
        cos_h = torch.cos(r_th - theta_d)
        b_head_raw = ((c_head - cos_h) / (c_head + 1.0)).clamp(min=0.0)

        b_head = phi_near * w_prox * b_head_raw

        # soft OR
        return 1.0 - (1.0 - b_pos) * (1.0 - b_head)


def already_placed_indicator(target_pose_world,
                             goal_pose_world,
                             r_placed: float):
    """
    args:
        - target_pose_world: (B, 2) box xy at plan start
        - goal_pose_world: (B, 2)
        - r_placed: placed-radius (m). usually the goal tolerance.

    returns: (B,) detached scalar in [0, 1].
    """
    with torch.no_grad():
        e = (target_pose_world - goal_pose_world).norm(dim=-1)
        return _phi(e, r_placed)


def retreat_gate(b_bad, b_placed):
    """
    Soft OR of bad-approach and already-placed. Both must be detached.
    returns: (B,) in [0, 1].
    """
    return 1.0 - (1.0 - b_bad) * (1.0 - b_placed)


# push mode cost terms
def asymmetric_placement_cost(target_endpoint, goal, d_hat,
                              alpha: float, w_under: float,
                              delta: float, r_g: float):
    """
    Endpoint placement cost gated by a near-goal phi.

    Asymmetric pinball along the push axis -> overshoot is more costly than undershoot

    args:
        - target_endpoint: (B, 2) predicted box position at the last horizon step
        - goal: (B, 2)
        - d_hat: (B, 2) unit push axis (detached)
        - alpha: overshoot weight (>1)
        - w_under: undershoot slope (linear branch)
        - delta: Huber transition width (m)
        - r_g: near-goal slot radius (m) for the phi gate

    returns: (B,) per sample cost.
    """
    e = target_endpoint - goal
    e_norm = torch.norm(e, dim=-1)
    phi = _phi(e_norm.detach(), r_g)

    e_par = (e * d_hat).sum(dim=-1)
    e_perp_sq = (e_norm.pow(2) - e_par.pow(2)).clamp(min=0.0)

    # undershoot Huber -> linear when far below 0, quadratic in the last delta meters
    far = (-(e_par + delta)).clamp(min=0.0)  # active for e_par < -delta
    near = ((-e_par).clamp(min=0.0) - far).clamp(min=0.0, max=delta)  # -delta < e_par < 0
    rho_under = w_under * (far + near.pow(2) / (2.0 * delta))

    # overshoot quadratic and penalized heavy by alpha
    rho_over = alpha * e_par.clamp(min=0.0).pow(2)

    return phi * (e_perp_sq + rho_under + rho_over)


def predictive_overshoot_cost(target_traj, goal, d_hat, eps: float = 1e-6):
    """
    For each segment t, extrapolate the along-axis box velocity for the remaining
    horizon and penalize the predicted along-axis landing position past the goal.

    Lookahead per spec: steps(t) = (T_p - 2 - t) -> how many segs after segment t ends (at pos t + 1 now)

    args:
        - target_traj: (B, Tp, 2) predicted box trajectory
        - goal: (B, 2)
        - d_hat: (B, 2) unit push axis (detached)

    returns: (B,) per sample cost. count-normalized over segments where p_hat > 0.
    """
    Tp = target_traj.shape[1]

    e = target_traj - goal.unsqueeze(1)  # (B, Tp, 2)
    pos_par = (e * d_hat.unsqueeze(1)).sum(dim=-1)  # (B, Tp)
    v_par = pos_par[:, 1:] - pos_par[:, :-1]  # (B, Tp-1) along-axis velocity per segment

    # steps(t) = T_p - 2 - t, t in [0, Tp - 2]
    steps_ahead = torch.arange(Tp - 2, -1, -1, device=pos_par.device, dtype=pos_par.dtype)
    p_hat = pos_par[:, 1:] + v_par.clamp(min=0.0) * steps_ahead  # (B, Tp-1)

    over = p_hat.clamp(min=0.0).pow(2)  # (B, Tp-1)
    active = (p_hat.detach() > 0).float()

    num = over.sum(dim=-1)
    den = active.sum(dim=-1) + eps
    return num / den


# safety based terms
def build_sdf_robot_frame(static_occ,
                          goal_world,
                          robot_pose,
                          occ_size: int,
                          local_map_width: float,
                          goal_exclusion_radius: float,
                          ):
    """
    Builds SDF (in meters) over the static obstacle set

    Excludes a disk of radius goal_exclusion_radius around the goal so the
    cost doesn't fight placement at the moment of arrival
    
    ! NOTE: previously-placed boxes are already baked into static_occ by the env

    args:
        - static_occ: (B, H, W) binary occupancy in the obs-step robot frame (1 = obstacle, 0 = free)
        - goal_world: (B, 2) goal xy in WORLD frame
        - robot_pose: (B, 3) [x, y, theta] in WORLD frame at obs_step
        - occ_size: H == W in pixels
        - local_map_width: meters covered by the map 
        - goal_exclusion_radius: meters. radius of the free-space disk painted
                                 around the goal before EDT.

    returns: (B, 1, H, W) SDF in METERS, detached. positive in free space,
             negative inside obstacles (with magnitude = distance to nearest
             free pixel). Signed so the spatial gradient points outward
             everywhere, including deep inside an obstacle interior.
    """
    from scipy.ndimage import distance_transform_edt

    device = static_occ.device
    B, H, W = static_occ.shape
    assert H == W == occ_size, f"static_occ shape ({H},{W}) != occ_size ({occ_size})"

    ppm = float(occ_size) / float(local_map_width)
    half = occ_size / 2.0

    # goal in robot frame -> pixel
    g_rf = _to_robot_frame_xy(goal_world, robot_pose[..., :2], robot_pose[..., 2])
    g_col = (half + g_rf[..., 0] * ppm).round().long()
    g_row = (half - g_rf[..., 1] * ppm).round().long()
    rad_px = max(1, int(round(goal_exclusion_radius * ppm)))

    # paint goal-exclusion disk as free
    occ = static_occ.detach().clone().bool()
    if rad_px > 0:
        ys = torch.arange(H, device=device)
        xs = torch.arange(W, device=device)
        yy, xx = torch.meshgrid(ys, xs, indexing='ij')  # (H, W)
        for b in range(B):
            cy, cx = g_row[b].item(), g_col[b].item()
            disk = ((yy - cy).pow(2) + (xx - cx).pow(2)) <= (rad_px ** 2)
            occ[b] = occ[b] & ~disk

    # Signed EDT: + outside obstacle and - inside so gradient now points toward the nearest free pixel (once sign flipped)
    occ_np = occ.cpu().numpy().astype(np.uint8)
    sdf = np.zeros((B, H, W), dtype=np.float32)
    for b in range(B):
        free = (occ_np[b] == 0)
        if free.all():
            sdf[b] = float(occ_size)  # large positive (no obstacles)
        elif (~free).all():
            sdf[b] = -float(occ_size)  # large negative (no free space)
        else:
            edt_out = distance_transform_edt(free).astype(np.float32)
            edt_in = distance_transform_edt(~free).astype(np.float32)
            sdf[b] = edt_out - edt_in

    sdf_m = torch.from_numpy(sdf).to(device) / ppm  # pixel -> meters
    return sdf_m.unsqueeze(1).detach()  # (B, 1, H, W)


def sample_sdf_world(sdf_field,
                     world_xy,
                     robot_pose,
                     occ_size: int,
                     local_map_width: float):
    """
    Bilinear lookup of a robot-frame SDF at a batch of WORLD-frame xy points.
    Differentiable in world_xy.

    args:
        - sdf_field: (B, 1, H, W) detached SDF in meters
        - world_xy: (B, T, 2) world frame points
        - robot_pose: (B, 3) [x, y, theta] in WORLD frame
        - occ_size: pixels per side
        - local_map_width: meters per side

    returns: (B, T) SDF values in meters
    """
    H = W = occ_size

    rf_xy = _to_robot_frame_xy(world_xy, robot_pose[..., :2].unsqueeze(1), robot_pose[..., 2].unsqueeze(1))  # (B, T, 2)

    ppm = float(occ_size) / float(local_map_width)
    half = occ_size / 2.0

    col = half + rf_xy[..., 0] * ppm
    row = half - rf_xy[..., 1] * ppm

    # grid_sample expects (B, 1, T, 2) with [-1, 1] coords
    # align_corners makes gradient well defined and pixel positions exactly match the EDT pixel grid.
    grid = torch.empty_like(rf_xy)
    grid[..., 0] = 2.0 * col / (W - 1) - 1.0
    grid[..., 1] = 2.0 * row / (H - 1) - 1.0

    vals = F.grid_sample(sdf_field, grid.unsqueeze(1),
                         mode='bilinear', padding_mode='border', align_corners=True)
    return vals.squeeze(1).squeeze(1)  # (B, T)


def _collision_cost_from_sdf_vals(sdf_vals,
                                  d_margin: float,
                                  omega_c: float,
                                  eps: float = 1e-6):
    """
    Shared {Diffusion Planner, Eq. 12} barrier-shaped, count-normalized
    collision cost over a per-step SDF series.

    args:
        - sdf_vals: (B, T) SDF in meters at each predicted step
        - d_margin: penetration margin (m). penalizes when SDF < d_margin.
        - omega_c: barrier sharpness (1=quadratic-ish, >5=aggressive)

    returns: (B,) per sample cost.
    """
    V = (d_margin - sdf_vals).clamp(min=0.0)  # (B, T)
    active = (V.detach() > 0).float()

    barrier = _psi_barrier(omega_c * V) * active  # zeros where inactive
    num = barrier.sum(dim=-1)
    den = active.sum(dim=-1) + eps
    return (1.0 / omega_c) * num / den


def box_collision_cost(target_traj_world, sdf_field, robot_pose,
                       occ_size: int, local_map_width: float,
                       d_margin: float, omega_c: float):
    """
    args:
        - target_traj_world: (B, Tp, 2) predicted box xy in world frame
        - sdf_field: (B, 1, H, W) detached SDF in meters (robot frame)
        - robot_pose: (B, 3)

    returns: (B,) per sample cost.
    """
    sdf_vals = sample_sdf_world(sdf_field, target_traj_world, robot_pose, occ_size, local_map_width)
    return _collision_cost_from_sdf_vals(sdf_vals, d_margin, omega_c)


def robot_collision_cost(robot_traj_world_xy, sdf_field, robot_pose,
                         occ_size: int, local_map_width: float,
                         d_margin: float, omega_c: float):
    """
    args:
        - robot_traj_world_xy: (B, Tp, 2) predicted robot xy in world frame

    returns: (B,) per sample cost.
    """
    sdf_vals = sample_sdf_world(sdf_field, robot_traj_world_xy, robot_pose, occ_size, local_map_width)
    return _collision_cost_from_sdf_vals(sdf_vals, d_margin, omega_c)



def retreat_cost(robot_traj_world_xy, target_current_world,
                 m_retreat, r_clear: float, eps: float = 1e-6):
    """
    Drives the robot away from the CURRENT observed box position when the plan-start
    geometry doesn't support a push (m_retreat > 0).

    ! IMP: distance is taken to x_c (current observed box), NOT to the predicted box trajectory. 
        - Cuz the planner could "satisfy" retreat by predicting that the box flies away on its own? 

    args:
        - robot_traj_world_xy: (B, Tp, 2)
        - target_current_world: (B, 2) x_c, plan-start observed box xy
        - m_retreat: (B,) detached gate
        - r_clear: clearance radius (m)

    returns: (B,) per sample cost.
    """
    d = (robot_traj_world_xy - target_current_world.unsqueeze(1)).norm(dim=-1)  # (B, Tp)
    intrusion = (r_clear - d).clamp(min=0.0)
    active = (intrusion.detach() > 0).float()

    num = intrusion.pow(2).sum(dim=-1)
    den = active.sum(dim=-1) + eps
    return m_retreat * num / den


# helper
def _to_robot_frame_xy(world_xy, robot_xy, robot_heading):
    """
    Same convention as CausalTrajDecoder.to_robot_frame -> rotate by R(pi/2 - heading).
    Broadcasts over leading dims.
    """
    delta = world_xy - robot_xy
    theta = math.pi / 2.0 - robot_heading
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    dx = delta[..., 0]
    dy = delta[..., 1]
    x_rf = cos_t * dx - sin_t * dy
    y_rf = sin_t * dx + cos_t * dy
    return torch.stack([x_rf, y_rf], dim=-1)


def guidance_cost(target_traj_unnorm,
                  robot_traj_world_xy,
                  goal_unnorm,
                  target_current_unnorm,
                  robot_pose,
                  m_retreat,
                  is_push,
                  *,
                  occ_size: int,
                  local_map_width: float,
                  d_margin: float,
                  r_g: float,
                  alpha: float,
                  w_under: float,
                  delta: float,
                  omega_c: float,
                  r_clear: float,
                  sdf_field: Optional[torch.Tensor] = None,
                  d_hat_override: Optional[torch.Tensor] = None,
                  reduce: bool = True,
                  debug: bool = False
                  ) -> torch.Tensor:
    """
    Total guidance cost (summed over batch -> scalar).
    All trajectory inputs must be UNNORMALIZED, WORLD frame.

    args:
        - target_traj_unnorm: (B, Tp, 2) predicted box xy
        - robot_traj_world_xy: (B, Tp, 2) predicted robot xy
        - goal_unnorm: (B, 2)
        - target_current_unnorm: (B, 2) x_c, plan-start box xy (also drives push axis)
        - robot_pose: (B, 3) [x, y, theta] world frame at obs_step
        - m_retreat: (B,) detached retreat gate
        - is_push: (B,) bool that indicates if the skill is pushBoxToGoal or not
        - occ_size: pixel side of static map
        - sdf_field: (B, 1, H, W) detached SDF in meters, robot frame.
                     None -> skip both collision terms.
        - d_hat_override: (B, 2) prefer caller-provided fixed push axis
                          ! recommended -> set once per plan from goal-target geometry
        - reduce: True (default, guidance path) -> each term summed over the batch
                  to a scalar, since DPS/MPGD only need d(total)/d(x) and the batch
                  is independent. False -> per-sample (B,) terms, needed by the CEM
                  baseline (cem.py), which ranks samples against each other.

    returns: cost
    """
    if d_hat_override is not None:
        d_hat = d_hat_override
    else:
        d_hat = push_direction(target_current_unnorm, target_traj_unnorm[:, 0])

    # push shaping
    c_place = asymmetric_placement_cost(
        target_traj_unnorm[:, -1], goal_unnorm, d_hat,
        alpha=alpha, w_under=w_under, delta=delta, r_g=r_g,
    ) * is_push.float()

    if target_traj_unnorm.shape[1] >= 2:
        c_pred = predictive_overshoot_cost(target_traj_unnorm, goal_unnorm, d_hat) * is_push.float()
    else:
        c_pred = torch.zeros_like(c_place)

    # safety
    if sdf_field is not None:
        c_coll_b = box_collision_cost(
            target_traj_unnorm, sdf_field, robot_pose,
            occ_size, local_map_width, d_margin=d_margin, omega_c=omega_c,
        ) * is_push.float()
        c_coll_r = robot_collision_cost(
            robot_traj_world_xy, sdf_field, robot_pose,
            occ_size, local_map_width, d_margin=d_margin, omega_c=omega_c,
        )
    else:
        c_coll_b = torch.zeros_like(c_place)
        c_coll_r = torch.zeros_like(c_place)

    # mode actuation
    c_retreat = retreat_cost(
        robot_traj_world_xy, target_current_unnorm,
        m_retreat=m_retreat, r_clear=r_clear,
    ) * is_push.float()

    # raw per-term sums. cost-side weights were dead under per-term unit-norm
    # in the planner — they cancelled exactly in dps_normalize_grad. Each term's
    # relative contribution is set by the per-term step scale (c_*) on the
    # planner side, not here.
    terms = {
        'place':   c_place,
        'pred':    c_pred,
        'coll_b':  c_coll_b,
        'coll_r':  c_coll_r,
        'retreat': c_retreat,
    }
    if reduce:
        terms = {k: v.sum() for k, v in terms.items()}
    total = sum(terms.values())

    if debug:
        with torch.no_grad():
            print(f"  [cost-diag] place={c_place[0].item():.5f} "
                  f"pred={c_pred[0].item():.5f} "
                  f"coll_b={c_coll_b[0].item():.5f} "
                  f"coll_r={c_coll_r[0].item():.5f} "
                  f"retreat={c_retreat[0].item():.5f} "
                  f"m_retreat={m_retreat[0].item():.3f}")

    return total, terms
