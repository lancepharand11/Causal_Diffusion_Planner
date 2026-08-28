"""
Guidance cost functions for the causal diffusion planner.

! IMP: every cost operates on UNNORMALIZED, WORLD-frame tensors. The planner is
responsible for unnormalizing + transforming the predicted trajectories before
calling into here.
"""


import torch
from typing import Optional


T_OUTLINE = [0, 1, 2, 5, 6, 7, 4, 3]

#
# helpers
#
def tweedie_x0(x_t, eps_pred, alpha_bar_t):
    """
    One step clean est by Tweedie formula
    """
    return (x_t - (1 - alpha_bar_t).sqrt() * eps_pred) / alpha_bar_t.sqrt()


def _closest_on_outline(kp_world: torch.Tensor,
                        pts: torch.Tensor):
    """
    Closest point on the T's boundary to each query point
    
    args:
        - kp_world: (B, Kp) T block keypoints
        - pts: (B, M, 2) query points
        
    NOTE: M would be Tp in the case where the points are a future traj
    
    returns: q (B, M, 2) closest boundary points, d (B, M) distances
    """
    B, M, _ = pts.shape

    kp = kp_world.reshape(B, -1, 2)  # (B, N, 2)
    a_ = kp[:, T_OUTLINE].unsqueeze(1)  # (B, 1, N, 2)
    b_ = a_.roll(shifts=-1, dims=2)
    ab = b_ - a_  # edges as vectors
    p = pts.unsqueeze(2)  # (B, M, 1, 2)
    
    dot = ((p - a_) * ab).sum(dim=-1, keepdim=True)  # (B, M, N, 1)
    
    # normalize to a frac, which says how far along the edge r_Xy is
    t = dot / ab.pow(2).sum(-1, keepdim=True)
    q = a_ + t.clamp(0.0, 1.0) * ab
    d, closest_idx = (q - p).norm(dim=-1).min(dim=-1)  # (B, M)
    q = q.gather(2, closest_idx[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
    
    return q, d


def kabsch(source : torch.Tensor, target : torch.Tensor):
    """
    aligns two sets of points, both shape (B, Kp)
    
    returns: 
        - optimal rotation matrices (B, 2, 2)
        - centroid source (B, 1, 2)
        - centroid target (B, 1, 2)  
    """
    B, kp = source.shape
    
    centroid_s = source.reshape(B, -1, 2).mean(dim=1, keepdim=True)  # (B, 1, 2)
    centroid_t = target.reshape(B, -1, 2).mean(dim=1, keepdim=True)  # (B, 1, 2)
    s_prime = source.reshape(B, -1, 2) - centroid_s
    t_prime = target.reshape(B, -1, 2) - centroid_t 
    C = s_prime.transpose(-2, -1) @ t_prime  # (B, 2, 2)
    U, _, Vh = torch.linalg.svd(C)
    
    d = torch.sign(torch.linalg.det(Vh.transpose(-2, -1) @ U.transpose(-2, -1)))
    b = torch.eye(2, device=source.device, dtype=source.dtype).repeat(B, 1, 1)
    b[:, 1, 1] = d
    
    R = Vh.transpose(-2, -1) @ b @ U.transpose(-2, -1)
    return R, centroid_s, centroid_t


def push_direction(target_current, target_first_pred, eps=1e-7):
    """
    args:
        - target_current: (B, Kp) current observed T position
        - target_first_pred: (B, Kp) first predicted T position

    returns: (B, 8, 2) unit vector of push direction. detached.
    """
    B, _ = target_current.shape
    delta = (target_first_pred.reshape(B, -1, 2) - target_current.reshape(B, -1, 2)).detach()
    mag = torch.norm(delta, dim=-1, keepdim=True).clamp(min=eps)
    return delta / mag


def _phi(e, r):
    """
    Soft linear near-goal slot. phi = 1 at e=0, ramps linearly to 0 at e=r.
    ! IMP: pass a detached tensor in
    """
    return torch.clamp(1.0 - e / r, min=0.0)


#
# mode indicators
#
def bad_approach_indicator(robot_pose_world: torch.Tensor,
                           block_kp_world: torch.Tensor,
                           goal_pose_world,
                           c_align: float,
                           r_placed: float,
                           eps: float = 1e-7):
    """
    Detects an unsuccessful push

    args:
        - robot_pose_world: (B, 2) [x, y] in WORLD frame at plan start
        - block_kp_world: (B, Kp) T block's xy keypoints at plan start
        - goal_pose_world: (B, Kp) goal xy keypoints
        - c_align: cos threshold for the position-side check (in (0, 1])
        - r_placed: placed-radius (m). usually the goal tolerance.

    returns: (B,) detached scalar in [0, 1].
    """
    with torch.no_grad():
        R, block_kp_cent, goal_cent = kabsch(block_kp_world, goal_pose_world)
        dtrans = (goal_cent - block_kp_cent).squeeze(dim=1)  # (B, 2) translation needed
        c = block_kp_cent.squeeze(dim=1)  # (B, 2)
        r_xy = robot_pose_world[:, :2]

        # contact point
        contact_p, _ = _closest_on_outline(block_kp_world, r_xy.unsqueeze(1))
        contact_p = contact_p.squeeze(dim=1)  # (B, 2)

        # push dir
        d_vec = contact_p - r_xy
        d_hat = d_vec / d_vec.norm(dim=-1, keepdim=True).clamp(min=eps)

        # ideal disp, where the contact point needs to end up
        I = torch.eye(2, device=R.device, dtype=R.dtype).unsqueeze(0)
        disp = torch.einsum('bij,bj->bi', R - I, contact_p - c) + dtrans  # (B, 2)
        dist = disp.norm(dim=-1)  # (B,)
        disp_hat = disp / dist.clamp(min=eps).unsqueeze(-1)

        # cos between the push and the motion that contact point needs
        cos_a = (d_hat * disp_hat).sum(dim=-1)  # (B,)
        b_pos = ((c_align - cos_a) / (c_align + 1.0)).clamp(min=0.0) * (dist > r_placed).float()

        return b_pos


def already_placed_indicator(block_kp: torch.Tensor,
                             goal_pose_world: torch.Tensor,
                             r_placed: float):
    """
    args:
        - block_kp: (B, Kp) T block keypoints at plan start
        - goal_pose_world: (B, Kp) goal region keypoints
        - r_placed: placed-radius (m). usually the goal tolerance.

    returns: (B,) detached scalar in [0, 1].
    """
    with torch.no_grad():
        B, _ = block_kp.shape
        e = (block_kp.reshape(B, -1, 2) - goal_pose_world.reshape(B, -1, 2)).norm(dim=-1)  # (B, N)
        return _phi(e.amax(dim=-1), r_placed)  # NOTE: look at max kp error only


def retreat_gate(b_bad, b_placed):
    """
    Soft OR of bad-approach and already-placed. Both must be detached.
    returns: (B,) in [0, 1].
    """
    return 1.0 - (1.0 - b_bad) * (1.0 - b_placed)


# push mode cost terms
def asymmetric_placement_cost(block_kp_endpoint: torch.Tensor, 
                              goal: torch.Tensor, 
                              d_hat: torch.Tensor,
                              alpha: float, w_under: float,
                              delta: float, r_g: float):
    """
    Endpoint placement cost gated by a near-goal phi.

    Asymmetric pinball along the push axis -> overshoot is more costly than undershoot

    args:
        - block_kp_endpoint: (B, Kp) predicted T block keypoints at the last horizon step
        - goal: (B, Kp)
        - d_hat: (B, N, 2) unit push axis per keypoint (detached)
        - alpha: overshoot weight (>1)
        - w_under: undershoot slope (linear branch)
        - delta: Huber transition width (m)
        - r_g: near-goal slot radius (m) for the phi gate

    returns: (B,) per sample cost (summed over each keypoint)
    """
    B, _ = block_kp_endpoint.shape
    
    e = (block_kp_endpoint.reshape(B, -1, 2) - goal.reshape(B, -1, 2))  # (B, N, 2)
    e_norm = torch.norm(e, dim=-1)
    phi = _phi(e_norm.amax(dim=-1).detach(), r_g)

    e_par = (e * d_hat).sum(dim=-1)  # (B, N)
    e_perp_sq = (e_norm.pow(2) - e_par.pow(2)).clamp(min=0.0)

    # undershoot Huber -> linear when far below 0, quadratic in the last delta meters
    far = (-(e_par + delta)).clamp(min=0.0)  # active for e_par < -delta
    near = ((-e_par).clamp(min=0.0) - far).clamp(min=0.0, max=delta)  # -delta < e_par < 0
    rho_under = w_under * (far + near.pow(2) / (2.0 * delta))

    # overshoot quadratic and penalized heavy by alpha
    rho_over = alpha * e_par.clamp(min=0.0).pow(2)

    return phi * (e_perp_sq + rho_under + rho_over).sum(dim=-1)


def predictive_overshoot_cost(target_traj: torch.Tensor, 
                              goal: torch.Tensor, 
                              d_hat: torch.Tensor, 
                              eps: float = 1e-6):
    """
    For each segment t, extrapolate the along-axis box velocity for the remaining
    horizon and penalize the predicted along-axis landing position past the goal.

    Lookahead per spec: steps(t) = (T_p - 2 - t) -> how many segs after segment t ends (at pos t + 1 now)

    args:
        - target_traj: (B, Tp, Kp) predicted T block keypoints trajectory
        - goal: (B, Kp)
        - d_hat: (B, N, 2) unit push axis per keypoint (detached)

    returns: (B,) per sample cost. count-normalized over segments where p_hat > 0.
    """
    B, Tp, _ = target_traj.shape

    e = target_traj - goal.unsqueeze(1)  # (B, Tp, Kp)
    pos_par = (e.reshape(B, Tp, -1, 2) * d_hat.unsqueeze(1)).sum(dim=-1)  # (B, Tp, N)
    v_par = pos_par[:, 1:, :] - pos_par[:, :-1, :]  # (B, Tp-1, N) along-axis velocity per keypoint

    # steps(t) = T_p - 2 - t, t in [0, Tp - 2]
    steps_ahead = torch.arange(Tp - 2, -1, -1, device=pos_par.device, dtype=pos_par.dtype)
    p_hat = pos_par[:, 1:] + v_par.clamp(min=0.0) * steps_ahead[None, :, None]  # (B, Tp-1, N)

    over = p_hat.clamp(min=0.0).pow(2)
    active = (p_hat.detach() > 0).float()

    num = over.sum(dim=(-2, -1))
    den = active.sum(dim=(-2, -1)) + eps
    return num / den


def retreat_cost(robot_traj_world_xy: torch.Tensor, 
                 target_current_world: torch.Tensor,
                 m_retreat, r_clear: float, eps: float = 1e-6):
    """
    Drives the robot away from the CURRENT observed box position when the plan-start
    geometry doesn't support a push (m_retreat > 0).

    ! IMP: distance is taken to x_c (current observed box), NOT to the predicted box trajectory. 
        - Cuz the planner could "satisfy" retreat by predicting that the box flies away on its own? 

    args:
        - robot_traj_world_xy: (B, Tp, 2)
        - target_current_world: (B, Kp) plan-start observed T block keypoints
        - m_retreat: (B,) detached gate
        - r_clear: clearance radius (m)

    returns: (B,) per sample cost.
    """
    # distance to the T's surface
    _, d = _closest_on_outline(target_current_world, robot_traj_world_xy)  # (B, Tp)
    intrusion = (r_clear - d).clamp(min=0.0)
    active = (intrusion.detach() > 0).float()

    num = intrusion.pow(2).sum(dim=-1)
    den = active.sum(dim=-1) + eps
    return m_retreat * num / den


def guidance_cost(target_traj_unnorm,
                  robot_traj_world_xy,
                  goal_unnorm,
                  target_current_unnorm,
                  m_retreat,
                  r_g: float,
                  alpha: float,
                  w_under: float,
                  delta: float,
                  r_clear: float,
                  d_hat_override: Optional[torch.Tensor] = None,
                  reduce: bool = True,
                  debug: bool = False
                  ) -> torch.Tensor:
    """
    Total guidance cost (summed over batch -> scalar).
    All trajectory inputs must be UNNORMALIZED, WORLD frame.

    args:
        - target_traj_unnorm: (B, Tp, Kp) predicted T block keypoints
        - robot_traj_world_xy: (B, Tp, 2) predicted robot xy
        - goal_unnorm: (B, Kp)
        - target_current_unnorm: (B, Kp) plan-start T block keypoints (also drives push axis)
        - m_retreat: (B,) detached retreat gate
        - d_hat_override: (B, N, 2) unit push vector per keypoint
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
    )

    if target_traj_unnorm.shape[1] >= 2:
        c_pred = predictive_overshoot_cost(target_traj_unnorm, goal_unnorm, d_hat)
    else:
        c_pred = torch.zeros_like(c_place)

    # mode actuation
    c_retreat = retreat_cost(
        robot_traj_world_xy, target_current_unnorm,
        m_retreat=m_retreat, r_clear=r_clear,
    )

    terms = {
        'place': c_place,
        'pred': c_pred,
        'retreat': c_retreat,
    }
    if reduce:
        terms = {k: v.sum() for k, v in terms.items()}
    total = sum(terms.values())

    if debug:
        with torch.no_grad():
            print(f"  [cost-diag] place={c_place[0].item():.5f} "
                  f"pred={c_pred[0].item():.5f} "
                  f"retreat={c_retreat[0].item():.5f} "
                  f"m_retreat={m_retreat[0].item():.3f}")

    return total, terms
