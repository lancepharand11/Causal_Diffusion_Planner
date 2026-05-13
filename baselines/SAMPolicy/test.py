"""
Quick local sanity-check for SAM training: runs N_EPISODES of online DQN
with smooth pygame rendering. Prints per-episode reward decomposition and
action distribution so you can see whether the policy collapses to action 0.

Usage:
    python -m baselines.SAMPolicy.test
"""

import random
from collections import Counter

import numpy as np
import torch
import torch.optim as optim
from torch.nn.functional import smooth_l1_loss

from baselines.SAMPolicy.policy import (
    DenseActionSpacePolicy,
    ReplayBuffer,
    _action_count,
)
from baselines.SAMPolicy.guide_policy import SAMGuidePolicy
from envs_training.training_SAM_policy.env import BoxPushSAMEnv

# tiny knobs -> override the cfg's train block so the test finishes in seconds
N_EPISODES = 10
LEARNING_STARTS = 100      # take a few random-action episodes before DQN updates begin
BATCH_SIZE = 8
TARGET_UPDATE_FREQ = 200
REPLAY_CAPACITY = 2000
GAMMA = 0.99
LEARNING_RATE = 0.01
GRAD_NORM_CLIP = 10.0
WEIGHT_DECAY = 1e-4
USE_DOUBLE_DQN = True

EXPLORATION_EPS_START = 1.0
EXPLORATION_EPS_END = 0.1
EXPLORATION_DECAY_STEPS = 1000

# Force the guide-policy to drive every step (no DQN action selection). Use this
# to visually verify the guide's navigate -> push -> disengage geometry in pygame
# before launching real training.
GUIDE_ONLY = True


def dqn_update(policy_net, target_net, optimizer, batch, transform_func, device):
    """one DQN step -> mirrors BoxPushSAM.update_policy without the self.* dependencies"""
    state_batch = torch.cat([transform_func(s) for s in batch.state]).to(device)
    action_batch = torch.tensor(batch.action, dtype=torch.long).to(device)
    reward_batch = torch.tensor(batch.reward, dtype=torch.float32).to(device)
    ministeps_batch = torch.tensor(batch.ministeps, dtype=torch.float32).to(device)

    non_final_mask = torch.tensor(
        tuple(s is not None for s in batch.next_state), dtype=torch.bool, device=device
    )
    non_final_next_states = torch.cat(
        [transform_func(s) for s in batch.next_state if s is not None]
    ).to(device, non_blocking=True)

    output = policy_net(state_batch)  # (B, 1, H, W)
    bsz = state_batch.size(0)
    state_action_values = output.view(bsz, -1).gather(1, action_batch.unsqueeze(1)).squeeze(1)

    next_state_values = torch.zeros(bsz, dtype=torch.float32, device=device)
    if non_final_next_states.size(0) > 0:
        if USE_DOUBLE_DQN:
            with torch.no_grad():
                best_action = (
                    policy_net(non_final_next_states)
                    .view(non_final_next_states.size(0), -1)
                    .max(1)[1]
                    .view(non_final_next_states.size(0), 1)
                )
                next_state_values[non_final_mask] = (
                    target_net(non_final_next_states)
                    .view(non_final_next_states.size(0), -1)
                    .gather(1, best_action)
                    .view(-1)
                )
        else:
            next_state_values[non_final_mask] = (
                target_net(non_final_next_states)
                .view(non_final_next_states.size(0), -1)
                .max(1)[0]
                .detach()
            )

    expected = reward_batch + torch.pow(GAMMA, ministeps_batch) * next_state_values
    loss = smooth_l1_loss(state_action_values, expected)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), GRAD_NORM_CLIP)
    optimizer.step()
    return loss.item()


def main():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)

    env = BoxPushSAMEnv()
    env.render_each_frame = True  # smooth pygame playback during _drive_to_waypoint
    n_actions = _action_count(env)
    print(f"env ready -> action_count={n_actions}, num_channels={env.num_channels}, "
          f"obs_shape={env.observation_space.shape}")

    policy = DenseActionSpacePolicy(
        n_actions=n_actions,
        num_input_channels=env.num_channels,
        final_exploration=EXPLORATION_EPS_END,
        train=True,
    )
    target_net = policy.build_network()
    target_net.load_state_dict(policy.policy_net.state_dict())
    target_net.eval()

    optimizer = optim.SGD(
        policy.policy_net.parameters(),
        lr=LEARNING_RATE,
        momentum=0.9,
        weight_decay=WEIGHT_DECAY,
    )
    replay_buffer = ReplayBuffer(REPLAY_CAPACITY)

    state, _ = env.reset()
    env.render()  # initial frame

    guide = SAMGuidePolicy(debug=True) if GUIDE_ONLY else None
    if guide is not None:
        guide.reset(env)
        print(f"[guide-only] env tour: {env._tsp_tour_pairs}")

    global_step = 0
    episode = 0
    ep_reward = 0.0
    ep_reward_task = 0.0
    ep_reward_pbrs = 0.0
    ep_reward_wall = 0.0
    ep_action_counter = Counter()
    last_loss = float("nan")

    while episode < N_EPISODES:
        # linear epsilon decay
        progress = min(max(global_step - LEARNING_STARTS, 0) / EXPLORATION_DECAY_STEPS, 1.0)
        eps = EXPLORATION_EPS_START - progress * (EXPLORATION_EPS_START - EXPLORATION_EPS_END)

        if guide is not None:
            action = guide.act(env)
        else:
            action, _ = policy.step(state, exploration_eps=eps)
        next_state, reward, terminated, truncated, info = env.step(action)
        if guide is not None:
            # how much did the robot actually translate this action? if ~0 with
            # ministeps > 1, the action was spent rotating in place (heading
            # alignment) rather than driving forward.
            print(f"        -> moved={info.get('distance_traveled', 0):.3f}m "
                  f"ministeps={info['ministeps']:.1f} "
                  f"hit_placed={info['hit_placed_box']} reward={reward:+.2f}")
        done = terminated or truncated

        ep_reward += reward
        ep_reward_task += info["reward_task"]
        ep_reward_pbrs += info["reward_pbrs"]
        ep_reward_wall += info["reward_wall_penalty"]
        ep_action_counter[action] += 1

        replay_buffer.push(state, action, reward, info["ministeps"], next_state if not done else None)
        state = next_state

        if global_step >= LEARNING_STARTS and len(replay_buffer) >= BATCH_SIZE:
            batch = replay_buffer.sample(BATCH_SIZE)
            last_loss = dqn_update(
                policy.policy_net, target_net, optimizer, batch,
                policy.apply_transform, policy.device,
            )

        if (global_step + 1) % TARGET_UPDATE_FREQ == 0:
            target_net.load_state_dict(policy.policy_net.state_dict())

        global_step += 1

        if done:
            episode += 1
            if terminated:
                tag = "DONE"
            elif info.get("knockout_truncate"):
                tag = "TRUNC-KO"
            elif env.current_box_idx is None:
                tag = "TRUNC-TOUR"   # env exhausted its tour; episode ran out clock
            else:
                tag = "TRUNC-TIME"   # hit episode_t_max
            stay_frac = ep_action_counter[0] / max(info["step"], 1)
            uniq_actions = len(ep_action_counter)
            knockouts = info.get("episode_knockout_count", "?")
            print(
                f"\n[ep {episode}/{N_EPISODES}] {tag}  "
                f"reward={ep_reward:+.2f}  "
                f"(task={ep_reward_task:+.2f}  pbrs={ep_reward_pbrs:+.2f}  wall={ep_reward_wall:+.2f})  "
                f"placed={info['cumulative_boxes_placed']}/{len(env.goal_slots)}  "
                f"knockouts={knockouts}  "
                f"hit_placed_last={info['hit_placed_box']}  "
                f"steps={info['step']}  "
                f"stay_frac={stay_frac:.2%}  uniq_actions={uniq_actions}  "
                f"eps={eps:.2f}  loss={last_loss:.4f}",
                flush=True,
            )

            # reset accumulators for next episode
            ep_reward = 0.0
            ep_reward_task = 0.0
            ep_reward_pbrs = 0.0
            ep_reward_wall = 0.0
            ep_action_counter = Counter()

            if episode < N_EPISODES:
                state, _ = env.reset()
                env.render()
                if guide is not None:
                    guide.reset(env)
                    print(f"[guide-only] env tour: {env._tsp_tour_pairs}")

    env.close()
    print("\ndone.")


if __name__ == "__main__":
    main()