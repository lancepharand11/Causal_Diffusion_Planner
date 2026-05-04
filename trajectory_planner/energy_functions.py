"""
Guidance cost functions for the causal diffusion planner.

! IMP: all costs operate on UNNORMALIZED values
"""

import torch 
import torch.nn.functional as F
from typing import Optional
import spfa


def tweedie_x0(x_t, eps_pred, alpha_bar_t):
    """
    Returns one step clean estimate using Tweedie formula 
    """
    return (x_t - (1 - alpha_bar_t).sqrt() * eps_pred) / alpha_bar_t.sqrt()

def push_direction(target_current, target_first_pred, eps=1e-7):
    """
    args:
        - target_current: (B, 2) current observed target box position
        - target_first_pred: (B, 2) first predicted target box position 
        - eps: to avoid divide by zero

    returns: unit vector of push direction
    ! NOTE: should be detached tensors here 
    """
    delta = (target_first_pred - target_current).detach()
    mag = torch.norm(delta, keepdim=True).clamp(min=eps)
    return delta / mag

def near_goal_slot(e_norm, r_g : float):
    """
    "Activation function" for the cost functions  

    args:
        - e_norm: (B,) endpoint error norm 
        - r_g: goal radius 
    """
    return torch.clamp(1.0 - e_norm / r_g, min=0.0)

def asymmetric_placement_cost(target_endpoint, goal, d_hat, alpha, r_g):
    """
    Squared pinball penalty along the push axis 

    args:
        - target_endpoint: (B, 2) predicted final object position (last element of future horizon)
        - goal: (B, 2) goal position g 
        - d_hat: (B, 2) unit vector push dir
        - alpha: overshoot penalty (>1)
        - r_g: goal radius for near-goal indicator

    returns: (B, ) per sample cost 
    """
    e = target_endpoint - goal 
    e_norm = torch.norm(e, dim=-1)
    phi = near_goal_slot(e_norm.detach(), r_g)  # (B, )

    e_par = (e * d_hat).sum(dim=-1)  # (B, )
    e_perp_sq = (torch.pow(e_norm, 2) - torch.pow(e_par, 2)).clamp(min=0.0)

    is_overshoot = (e_par > 0).float()
    rho = torch.pow(e_par, 2) * (1.0 + (alpha - 1.0) * is_overshoot)

    return phi * (e_perp_sq + rho)

def terminal_stopping_cost(target_traj : torch.Tensor, goal, d_hat : torch.Tensor, r_g):
    """
    Penalizes forward momentum at the traj endpoint at the end of horizon 

    args:
        - target_traj: (B, Tp, 2) predicted object traj 
        - goal: (B, 2)
        - d_hat: (B, 2) unit push dir 
        - r_g: goal radius 

    reutrns: cost (B, )
    """
    e = target_traj[:, -1, :] - goal
    e_norm = torch.norm(e, dim=-1)
    phi = near_goal_slot(e_norm.detach(), r_g)  # (B,)

    v_term_est = target_traj[:, -1, :] - target_traj[:, -2, :]
    fwd_v_est = ((v_term_est * d_hat).sum(dim=-1)).clamp(min=0.0)
    return phi * torch.pow(fwd_v_est, 2)

# ! not using this for now 
def clearance_cost(target_traj, sdf_field, d_margin, world_to_grid_scale, world_to_grid_offset):
    """
    SDF based prox penalty for non-target obstacles 

    args:
        - target_traj: (B, Tp, 2) target traj in world coords 
        - sdf_field: (B, 1, H, W) in m, and make sure detach 
        - d_margin: margin before penalizing starts 
        - world_to_grid_scale: ppm 
        - world_to_grid_offset: (B, 2) offset to convert world (x, y) -> grid (col, row)

    ! NOTE: mask the target goal region as unoccupied so clearance doesn't penalize the object approaching the goal
    """
    B, Tp, _ = target_traj.shape
    H, W = sdf_field.shape[2:]

    # world to pixel 
    grid_xy = target_traj * world_to_grid_scale + world_to_grid_offset.unsqueeze(1)

    # pixel to grid_sample's [-1, 1] range
    grid_norm = torch.empty_like(grid_xy)
    grid_norm[..., 0] = 2.0 * grid_xy[..., 0] / (W - 1) - 1.0 
    grid_norm[..., 1] = 2.0 * grid_xy[..., 1] / (H - 1) - 1.0

    # grid sample 
    # ! TODO: double check shapes here
    # should be (B, Tp)
    sdf_vals = F.grid_sample(sdf_field, grid_norm.unsqueeze(1), mode='bilinear', 
                             padding_mode='border', align_corners=True).squeeze(1).squeeze(1)

    cost = (d_margin - sdf_vals).clamp(min=0.0)
    return torch.pow(cost, 2).mean(dim=-1)

# ! dropping this for now, will add later if needed
# def compute_spfa_ref_path(global_static_map, ):
#     """
#     Compute SPFA shortest path from object to goal, arc length resampled to Tp waypoints 

#     args:
#         - global_static_map: (B, 1, H_env, W_env) static map of entire env (dilated)
#         - obj_current_unnorm: (B, 2) current object position in world coords 
#         - goal_
#     """

# def route_cost(target_traj, ref_path):
#     """
#     Long-range quadratic deviation from SPFA reference path.
#     Provides gradient at every waypoint -> should be more usefully in the interleave sampling model

#     args:
#         - target_traj: (B, Tp, 2) predicted object traj in world coords
#         - ref_path: (B, Tp, 2) SPFA reference path, resampled by arc length
#                     to match the trajectory horizon. Detached.

#     returns: (B,) per-sample cost
#     """
#     # exclude last timestep
#     diff = target_traj[:, :-1, :] - ref_path[:, :-1, :].detach()
#     return (diff.pow(2).sum(dim=-1)).mean(dim=-1)  # (B,)


def guidance_cost(target_traj_unnorm,
                  goal_unnorm,
                  target_current_unnorm,
                  alpha: float = 7.0,
                  beta: float = 1.0,
                  gamma: float = 0.5,
                  delta: float = 0.1,
                  r_g: float = 0.10,
                  sdf_field=None,
                  d_margin: float = 0.10,
                  world_to_grid_scale: float = 1.0,
                  world_to_grid_offset: Optional[torch.Tensor] = None,
                  ref_path: Optional[torch.Tensor] = None,
                  d_hat_override: Optional[torch.Tensor] = None,
                  ) -> torch.Tensor:
    """
    Full guidance cost (mean over batch).
    ! IMP: All inputs must be in UNNORMALIZED world coordinates.

    args:
        target_traj_unnorm: (B, Tp, 2) tweedie-predicted clean object trajectory
        goal_unnorm: (B, 2) goal position
        target_current_unnorm: (B, 2) current observed object position (for push dir)
        alpha: overshoot penalty ratio (> 1)
        beta: terminal stopping cost weight
        gamma: clearance cost weight
        r_g: goal radius (meters) for near-goal gate
        sdf_field: (B, 1, H, W) optional ESDF for clearance
        d_margin: clearance margin (meters)
        world_to_grid_scale: pixels per meter
        world_to_grid_offset: (B, 2) for SDF lookup coordinate conversion
        d_hat_override: (B, 2) optional pre-computed push direction
            ! IMP: use this 
    returns: scalar (mean over batch)
    """
    # prefer caller-provided d_hat -> should be fixed by the user 
    if d_hat_override is not None:
        d_hat = d_hat_override
    else:
        d_hat = push_direction(target_current_unnorm, target_traj_unnorm[:, 0])

    # Placement cost
    total = asymmetric_placement_cost(target_traj_unnorm[:, -1], goal_unnorm, d_hat, alpha, r_g) 

    # Terminal stopping cost
    if target_traj_unnorm.shape[1] >= 2:
        total = total + beta * terminal_stopping_cost(target_traj_unnorm, goal_unnorm, d_hat, r_g)

    # Clearance cost (can skip by passing sdf_field=None)
    if sdf_field is not None and world_to_grid_offset is not None:
        total = total + gamma * clearance_cost(
            target_traj_unnorm, sdf_field, d_margin,
            world_to_grid_scale, world_to_grid_offset
        )
    
    # if ref_path is not None: 
    #     total = total + delta * route_cost(target_traj_unnorm, ref_path)

    return total.sum()
