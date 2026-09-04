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


def pose_error(kp: torch.Tensor, goal_kp: torch.Tensor, eps=1e-7):
    """
    args:
        - kp: (B, Kp) world frame
        - goal_kp: (B, Kp) world frame
        
    NOTE: using over Kabsch for cleaner gradients
        
    returns: theta needed to get to goal (B,), dist between centroids (B, 2), centroid of T block
    """
    B, _ = kp.shape
    source = kp.reshape(B, -1, 2)
    target = goal_kp.reshape(B, -1, 2)
    cent_s, cent_t = source.mean(dim=-2), target.mean(dim=-2)  # (B, 2)
    source_tf = source - cent_s.unsqueeze(-2)
    target_tf = target - cent_s.unsqueeze(-2)
    dot = (source_tf * target_tf).sum(dim=(-2, -1))
    cross = (source_tf[..., 0] * target_tf[..., 1] - source_tf[..., 1] * target_tf[..., 0]).sum(dim=-1)
    theta = torch.atan2(cross, dot + eps)
    
    return theta, cent_t - cent_s, cent_s


def rot(a: torch.Tensor):
    """
    2x2 CCW rotation BY ANGLE a

    args: a (B,) angles
    returns: (B, 2, 2)
    """
    c, s = torch.cos(a), torch.sin(a)
    return torch.stack([torch.stack([c, -s], dim=-1),
                        torch.stack([s,  c], dim=-1)], dim=-2)



#
# mode indicators
#
def bad_approach_indicator(robot_pose_world: torch.Tensor,
                           block_kp_world: torch.Tensor,
                           goal_pose_world,
                           b_placed: torch.Tensor,
                           c_align: float,
                           r_contact: float,
                           eps: float = 1e-7):
    """
    Detects an unsuccessful push

    args:
        - robot_pose_world: (B, 2) [x, y] in WORLD frame at plan start
        - block_kp_world: (B, Kp) T block's xy keypoints at plan start
        - goal_pose_world: (B, Kp) goal xy keypoints
        - b_placed: (B,) already-placed indicator -> a placed block can't be badly approached
        - c_align: cos threshold for the position-side check (in (0, 1])
        - r_contact: dist from robot to the T block where the robot is considered in contact

    returns: b_pos (B,) and w_contact (B,), both detached in [0, 1]. w_contact is reused
    by guidance_cost to gate the block-space terms -> no second outline projection
    """
    with torch.no_grad():
        B, _ = robot_pose_world.shape
        r_xy = robot_pose_world[:, :2]

        # contact point on the T's BOUNDARY + how far the agent is from it
        contact_p, d_rb = _closest_on_outline(block_kp_world, r_xy.unsqueeze(1))
        contact_p, d_rb = contact_p.squeeze(1), d_rb.squeeze(1)
        w_contact = _phi(d_rb, r_contact)  # NOTE: this is a replacement for skill token, nothing new

        theta0, _, block_kp_cent = pose_error(block_kp_world, goal_pose_world)
        R = rot(theta0)  # (B, 2, 2)
        goal_cent = goal_pose_world.reshape(B, -1, 2).mean(dim=-2)  # (B, 2)

        dtrans = goal_cent - block_kp_cent  # (B, 2) translation needed
        c = block_kp_cent  # (B, 2)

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
        b_pos = w_contact * ((c_align - cos_a) / (c_align + 1.0)).clamp(min=0.0) * (1 - b_placed).float()

        return b_pos, w_contact


def already_placed_indicator(t_err: torch.Tensor,
                             r_placed: float):
    """
    args:
        - t_err: (B, ) dist between centroids of T block and goal
        - r_placed: dist between block and goal where its considered placed (px)

    returns: (B,) detached scalar in [0, 1].
    """
    return _phi(t_err, r_placed)


def retreat_gate(b_bad, b_placed):
    """
    Soft OR of bad-approach and already-placed. Both must be detached.
    returns: (B,) in [0, 1].
    """
    return b_placed
    # return 1.0 - (1.0 - b_bad) * (1.0 - b_placed)


# push mode cost terms
def asymmetric_placement_cost(block_cent_endpoint: torch.Tensor,
                              goal_cent: torch.Tensor,
                              d_hat: torch.Tensor,
                              alpha: float, w_under: float,
                              delta: float, r_g: float):
    """
    Endpoint placement cost gated by a near-goal phi.

    Asymmetric pinball along the push axis -> overshoot is more costly than undershoot

    args:
        - block_cent_endpoint: (B, 2) predicted T block CENTROID at the last horizon step
        - goal_cent: (B, 2) goal centroid
        - d_hat: (B, 2) unit push axis (detached)
        - alpha: overshoot weight (>1)
        - w_under: undershoot slope (linear branch)
        - delta: Huber transition width (px)
        - r_g: near-goal slot radius (px) for the phi gate

    returns: (B,) per sample cost
    """
    # ! centroid, not per keypoint -> rotation is c_rot's job now
    e = block_cent_endpoint - goal_cent  # (B, 2)
    e_norm = torch.norm(e, dim=-1)
    phi = _phi(e_norm.detach(), r_g)

    e_par = (e * d_hat).sum(dim=-1)  # (B,)
    e_perp_sq = (e_norm.pow(2) - e_par.pow(2)).clamp(min=0.0)

    # undershoot Huber -> linear when far below 0, quadratic in the last delta meters
    far = (-(e_par + delta)).clamp(min=0.0)  # active for e_par < -delta
    near = ((-e_par).clamp(min=0.0) - far).clamp(min=0.0, max=delta)  # -delta < e_par < 0
    rho_under = w_under * (far + near.pow(2) / (2.0 * delta))

    # overshoot quadratic and penalized heavy by alpha
    rho_over = alpha * e_par.clamp(min=0.0).pow(2)

    return phi * (e_perp_sq + rho_under + rho_over)


def rotation_cost(theta_end: torch.Tensor, theta_g: float):
    """
    Endpoint rotation cost, gated so it only fires when alignment is reachable

    args:
        - theta_end: (B,) rotation still needed at the last horizon step, from pose_error
        - theta_g: gate radius (rad). Off beyond this -> a big turn isn't doable in one horizon

    returns: (B,) per sample cost
    """
    # ! gate MUST stay detached
    gate = _phi(theta_end.abs().detach(), theta_g)
    return gate * theta_end.pow(2)


def predictive_overshoot_cost(target_traj: torch.Tensor,
                              goal_cent: torch.Tensor,
                              d_hat: torch.Tensor,
                              eps: float = 1e-6):
    """
    For each segment t, extrapolate the along-axis box velocity for the remaining
    horizon and penalize the predicted along-axis landing position past the goal.

    Lookahead per spec: steps(t) = (T_p - 2 - t) -> how many segs after segment t ends (at pos t + 1 now)

    args:
        - target_traj: (B, Tp, 2) predicted T block CENTROID trajectory
        - goal_cent: (B, 2) goal centroid
        - d_hat: (B, 2) unit push axis (detached)

    returns: (B,) per sample cost. count-normalized over segments where p_hat > 0.
    """
    Tp = target_traj.shape[1]

    e = target_traj - goal_cent.unsqueeze(1)  # (B, Tp, 2)
    pos_par = (e * d_hat.unsqueeze(1)).sum(dim=-1)  # (B, Tp)
    v_par = pos_par[:, 1:] - pos_par[:, :-1]  # (B, Tp-1) along-axis velocity

    # steps(t) = T_p - 2 - t, t in [0, Tp - 2]
    steps_ahead = torch.arange(Tp - 2, -1, -1, device=pos_par.device, dtype=pos_par.dtype)
    p_hat = pos_par[:, 1:] + v_par.clamp(min=0.0) * steps_ahead  # (B, Tp-1)

    over = p_hat.clamp(min=0.0).pow(2)
    active = (p_hat.detach() > 0).float()

    num = over.sum(dim=-1)
    den = active.sum(dim=-1) + eps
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
                  w_contact,
                  r_g: float,
                  alpha: float,
                  w_under: float,
                  delta: float,
                  r_clear: float,
                  theta_g: float,
                  reduce: bool = True,
                  debug: bool = False,
                  eps=1e-7
                  ) -> torch.Tensor:
    """
    Total guidance cost. All trajectory inputs UNNORMALIZED, WORLD frame.

    args:
        - target_traj_unnorm: (B, Tp, Kp) predicted T block keypoints
        - robot_traj_world_xy: (B, Tp, 2) predicted robot xy
        - goal_unnorm: (B, Kp) goal keypoints
        - target_current_unnorm: (B, Kp) plan-start T block keypoints (drives the push axis)
        - m_retreat: (B,) detached retreat gate
        - w_contact: (B,) detached, 1 at contact -> 0 at r_contact. No longer applied to any
          term, kept so the rollout traces can still log it
        - theta_g: rotation gate radius (rad)
        - reduce: True -> terms summed over the batch to a scalar for DPS/MPGD.
                  False -> per-sample (B,), needed to rank plans

    returns: (total, terms)
    """
    Tp = target_traj_unnorm.shape[1]

    # push axis locked to plan-start geometry
    _, dtrans, _ = pose_error(target_current_unnorm, goal_unnorm)
    d_hat = dtrans / dtrans.norm(dim=-1, keepdim=True).clamp(min=eps)

    B = target_traj_unnorm.shape[0]
    cent_traj = target_traj_unnorm.reshape(B, Tp, -1, 2).mean(dim=-2)  # (B, Tp, 2)
    goal_cent = goal_unnorm.reshape(B, -1, 2).mean(dim=-2)  # (B, 2)
    theta_end, _, _ = pose_error(target_traj_unnorm[:, -1], goal_unnorm)

    # OLD: every term was * w_contact. It stood in for the mobile robot's is_push, which is
    # 1 on every step here -> not equivalent. w_contact was 0 on 53% of replans and on 31 of
    # the last 34, so guidance died through the endgame
    c_place = asymmetric_placement_cost(
        cent_traj[:, -1], goal_cent, d_hat,
        alpha=alpha, w_under=w_under, delta=delta, r_g=r_g,
    )
    c_rot = rotation_cost(theta_end, theta_g=theta_g)

    if Tp >= 2:
        c_pred = predictive_overshoot_cost(cent_traj, goal_cent, d_hat)
    else:
        c_pred = torch.zeros_like(c_place)

    c_retreat = retreat_cost(
        robot_traj_world_xy, target_current_unnorm,
        m_retreat=m_retreat, r_clear=r_clear,
    )

    terms = {
        'place': c_place,
        'rot': c_rot,
        'pred': c_pred,
        'retreat': c_retreat,
    }
    if reduce:
        terms = {k: v.sum() for k, v in terms.items()}
    total = sum(terms.values())

    if debug:
        with torch.no_grad():
            print(f"  [cost-diag] place={c_place[0].item():.5f} rot={c_rot[0].item():.5f} "
                  f"pred={c_pred[0].item():.5f} retreat={c_retreat[0].item():.5f} "
                  f"m_retreat={m_retreat[0].item():.3f}")

    return total, terms
