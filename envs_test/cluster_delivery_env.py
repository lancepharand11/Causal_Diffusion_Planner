"""
Multiple docking stations delivery envs for multi-box testing for the causal diffusion planner

Env: 6 fixed goal slots in three 2x1 clusters spread across the arena with a large
static obstacle in the center. 6 boxes, random positions every episode
"""

import pygame

from envs_test.multi_box_test_env import MultiBoxTestEnv, run_from_args


# Per-cluster docking-station visuals
_DOCKING_STATIONS = [
    ("Docking Station A", (60, 130, 220), (-1.22, 0.06),  90, (-1.435, -0.05, -1.385, 0.17)),
    ("Docking Station B", (235, 130, 45), ( 1.22, 0.06),  90, ( 1.385, -0.05,  1.435, 0.17)),
    ("Docking Station C", (160,  70, 200), ( 0.00, -0.66),  0, (-0.14, -0.825,  0.14, -0.775)),
]


class ClusterDeliveryTestEnv(MultiBoxTestEnv):
    DEFAULT_TEST_CFG = "cluster_delivery_config.yaml"
    CAPTION = "Cluster Delivery Test"
    ENV_LABEL = "Cluster-Delivery"

    def render(self, highlight_goal=True, show_goals=True, show_goal_labels=True,
               show_hud=True, show_path=True, update_display=True):
        if not self.render_on or self.renderer is None:
            return
        self.renderer.window.fill(self.renderer.background_color)
        if show_goals:
            self._draw_goals(highlight_current=highlight_goal, show_labels=show_goal_labels)
        self._draw_shapes(highlight_target=highlight_goal)
        # cosmetic-only overlay: wall pymunk bodies stay solid (robot can't pass),
        # we just paint the background over the wall section to fake an opening.
        # gate on show_hud so DP's clean RGB capture matches training (no overlays).
        if show_hud:
            self._draw_wall_openings()
            self._draw_docking_labels()
        if show_path:
            self._draw_planned_path()
        if show_hud:
            self._draw_hud()
        if update_display:
            pygame.display.update()

    def _draw_wall_openings(self):
        bg = self.renderer.background_color
        for _, _, _, _, (x1, y1, x2, y2) in _DOCKING_STATIONS:
            tl = self.renderer.to_pygame((x1, y2))
            br = self.renderer.to_pygame((x2, y1))
            rect = pygame.Rect(tl[0], tl[1], br[0] - tl[0] + 1.0, br[1] - tl[1] + 1.0)
            pygame.draw.rect(self.renderer.window, bg, rect)

    def _draw_docking_labels(self):
        font = pygame.font.SysFont(None, 22, bold=False)
        pad = 5
        for label, color, world_pos, rot, _ in _DOCKING_STATIONS:
            inner = font.render(label, True, (255, 255, 255))
            box = pygame.Surface(
                (inner.get_width() + 2 * pad, inner.get_height() + 2 * pad)
            )
            box.fill(color)
            box.blit(inner, (pad, pad))
            if rot != 0:
                box = pygame.transform.rotate(box, rot)
            rect = box.get_rect()
            rect.center = self.renderer.to_pygame(world_pos)
            self.renderer.window.blit(box, rect.topleft)


if __name__ == "__main__":
    run_from_args(ClusterDeliveryTestEnv)


    """
     python envs_test/cluster_delivery_env.py --model_type interleave \
                        --ckpt_path multi_box_planner_ckpts/20260512-1130_4_ddim_int_seq/epoch_0080.pt \
                        --apply_guidance \
                        --guidance_method mpgd \
                        --assignment tsp \
                        --debug_plot_no_guidance \
                        --goal_tolerance 0.01 \
                        --trained_ddp \
                        --render \
                        --eval_out_dir trajectory_planner/eval \
                        --seed 8
    """
    
    """
    python envs_test/cluster_delivery_env.py --model_type interleave \
                        --ckpt_path multi_box_planner_ckpts/20260512-1130_4_ddim/epoch_0080.pt \
                        --assignment tsp \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
                        --seed 8
    """
    
    
    """
    python envs_test/cluster_delivery_env.py --model_type sequential \
                        --ckpt_path multi_box_planner_ckpts/20260505-2327_4_ddim/epoch_0100.pt \
                        --apply_guidance \
                        --debug_plot_no_guidance \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
                        --seed 8
    """
    

    """
    python envs_test/cluster_delivery_env.py --model_type interleave \
                        --ckpt_path multi_box_planner_ckpts/20260505-2327_4_ddim/epoch_0100.pt \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
                        --seed 8
    """


    """
    python envs_test/cluster_delivery_env.py --model_type compdiffuser \
                        --ckpt_path baselines/CompDiffuser/checkpoints_compdiffuser/20260513-1136_horizon10_ho4/epoch_0130.pt \
                        --goal_tolerance 0.04 \
                        --trained_ddp \
                        --n_comp 2 --b_s 40 --top_n 10 --probe_b_s 4 --cfg_scale 2.0 \
                        --render \
                        --eval_out_dir baselines/CompDiffuser/eval \
                        --seed 8
    """


    """
    python envs_test/cluster_delivery_env.py --model_type sam \
                        --ckpt_path baselines/SAMPolicy/checkpoint/3626589/model-sam_model150000.pt \
                        --goal_tolerance 0.04 \
                        --render \
                        --seed 42
    """


    """
    python envs_test/cluster_delivery_env.py --model_type "Diffusion Policy" \
                        --ckpt_path baselines/DiffusionPolicy/checkpoints_diffusion_policy/20260518-0122_no_resnet/epoch_0080.pt \
                        --goal_tolerance 0.04 \
                        --render \
                        --trained_ddp \
                        --seed 8
    """
