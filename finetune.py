"""
Phase A fine-tune: load policy_net.pt, train longer with lower LR and less exploration.
Run: python finetune.py
"""

import argparse
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.agent import DuelingDQN, mask_q_values, select_greedy_action
from env.game2048 import Game2048

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ReplayBuffer:
    def __init__(self, capacity=200_000):
        self.buffer = []
        self.capacity = capacity

    def push(self, transition):
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append(transition)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        s, a, r, s2, d, m, m2 = zip(*batch)

        return (
            torch.tensor(np.array(s), dtype=torch.float32),
            torch.tensor(a, dtype=torch.long),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(np.array(s2), dtype=torch.float32),
            torch.tensor(d, dtype=torch.float32),
            torch.tensor(np.array(m), dtype=torch.float32),
            torch.tensor(np.array(m2), dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


@torch.no_grad()
def greedy_eval(policy_net, num_games=20):
    env = Game2048()
    peaks = []

    for _ in range(num_games):
        state = env.reset()
        mask = env.get_action_mask()
        peak = 0

        for _ in range(5_000):
            state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
            mask_t = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).to(device)
            q = policy_net(state_t)
            action = select_greedy_action(q, mask_t)
            state, _, done, _ = env.step(action)
            mask = env.get_action_mask()
            peak = max(peak, env.max_tile())
            if done:
                break

        peaks.append(peak)

    peaks = np.array(peaks)
    return float(peaks.mean()), int(peaks.max())


def main():
    parser = argparse.ArgumentParser(description="Fine-tune a saved 2048 DQN checkpoint")
    parser.add_argument("--resume", default="policy_net.pt", help="Checkpoint to load")
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--epsilon-start", type=float, default=0.05)
    parser.add_argument("--epsilon-min", type=float, default=0.01)
    parser.add_argument("--epsilon-decay", type=float, default=0.99995)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save", default="policy_net.pt")
    parser.add_argument("--save-best", default="policy_net_best.pt")
    args = parser.parse_args()

    env = Game2048()
    buffer = ReplayBuffer()

    policy_net = DuelingDQN().to(device)
    policy_net.load_state_dict(
        torch.load(args.resume, map_location=device, weights_only=True)
    )
    target_net = DuelingDQN().to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=args.lr)
    loss_fn = nn.SmoothL1Loss()

    gamma = 0.99
    batch_size = 128
    learning_starts = 1_000
    gradient_clip = 5.0
    target_update_freq = 2_000

    epsilon = args.epsilon_start
    step_count = 0
    best_eval_mean = -1.0
    recent_peaks = deque(maxlen=100)

    def select_action(state, action_mask):
        nonlocal epsilon

        legal = [i for i in range(4) if action_mask[i] > 0]
        if not legal:
            return 0

        if random.random() < epsilon:
            return random.choice(legal)

        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        mask_t = torch.tensor(action_mask, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            q = policy_net(state_t)
        return select_greedy_action(q, mask_t)

    def train_step():
        if len(buffer) < max(batch_size, learning_starts):
            return

        s, a, r, s2, d, m, m2 = buffer.sample(batch_size)
        s = s.to(device)
        a = a.to(device)
        r = r.to(device)
        s2 = s2.to(device)
        d = d.to(device)
        m2 = m2.to(device)

        q_values = policy_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_q_policy = mask_q_values(policy_net(s2), m2)
            next_actions = next_q_policy.argmax(dim=1)
            next_q = target_net(s2).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = r + gamma * next_q * (1 - d)

        loss = loss_fn(q_values, target)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy_net.parameters(), gradient_clip)
        optimizer.step()

    print(
        f"Fine-tuning from {args.resume} | lr={args.lr} | "
        f"episodes={args.episodes} | epsilon {args.epsilon_start} -> {args.epsilon_min}"
    )

    for episode in range(args.episodes):
        state = env.reset()
        action_mask = env.get_action_mask()
        total_reward = 0.0
        max_tile = 0

        for _ in range(2_000):
            action = select_action(state, action_mask)
            next_state, reward, done, _ = env.step(action)
            next_mask = env.get_action_mask()

            buffer.push(
                (state, action, reward, next_state, float(done), action_mask, next_mask)
            )

            state = next_state
            action_mask = next_mask
            total_reward += reward
            max_tile = max(max_tile, env.max_tile())

            train_step()
            step_count += 1
            epsilon = max(args.epsilon_min, epsilon * args.epsilon_decay)

            if step_count % target_update_freq == 0:
                target_net.load_state_dict(policy_net.state_dict())

            if done:
                break

        recent_peaks.append(max_tile)

        if episode % args.log_every == 0:
            avg_peak = sum(recent_peaks) / len(recent_peaks) if recent_peaks else 0.0
            print(
                f"Episode {episode:5d} | reward: {total_reward:7.2f} | "
                f"max_tile: {max_tile:5d} | avg_max_100: {avg_peak:6.1f} | "
                f"epsilon: {epsilon:.3f} | steps: {step_count}"
            )

        if episode > 0 and episode % args.eval_every == 0:
            eval_mean, eval_best = greedy_eval(policy_net, args.eval_games)
            tag = ""
            if eval_mean > best_eval_mean:
                best_eval_mean = eval_mean
                torch.save(policy_net.state_dict(), args.save_best)
                tag = "  [new best]"
            print(
                f"  >>> Greedy eval ({args.eval_games} games): "
                f"mean_max={eval_mean:.1f} best={eval_best}{tag}"
            )

    torch.save(policy_net.state_dict(), args.save)
    print(f"Saved {args.save}")
    if best_eval_mean >= 0:
        print(f"Best greedy mean_max={best_eval_mean:.1f} -> {args.save_best}")


if __name__ == "__main__":
    main()
