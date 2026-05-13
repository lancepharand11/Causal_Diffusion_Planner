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

    def render(self):
        if not self.render_on or self.renderer is None:
            return
        self.renderer.window.fill(self.renderer.background_color)
        self._draw_goals()
        self._draw_shapes()
        # cosmetic-only overlay: wall pymunk bodies stay solid (robot can't pass),
        # we just paint the background over the wall section to fake an opening
        self._draw_wall_openings()
        self._draw_docking_labels()
        self._draw_planned_path()
        self._draw_hud()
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
                        --ckpt_path multi_box_planner_ckpts/20260512-1130_4_ddim/epoch_0080.pt \
                        --apply_guidance \
                        --guidance_method dps \
                        --assignment tsp \
                        --debug_plot_no_guidance \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --render \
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
                        --ckpt_path baselines/CompDiffuser/checkpoints_compdiffuser/20260510-2001_K4_ho4/epoch_0130.pt \
                        --goal_tolerance 0.02 \
                        --trained_ddp \
                        --n_comp 2 --b_s 40 --top_n 10 --probe_b_s 4 --cfg_scale 2.0 \
                        --render \
                        --seed 12
    """
    
    """
    python envs_test/cluster_delivery_env.py --model_type sam \
                        --ckpt_path baselines/SAMPolicy/checkpoint/3541011/model-sam_model250000.pt \
                        --goal_tolerance 0.04 \
                        --render \
                        --seed 8
    """
