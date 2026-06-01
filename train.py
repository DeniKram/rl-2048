import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agents.agent import DuelingDQN, mask_q_values, select_greedy_action
from env.game2048 import Game2048

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

env = Game2048()

policy_net = DuelingDQN().to(device)
target_net = DuelingDQN().to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=2.5e-4)
loss_fn = nn.SmoothL1Loss()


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


buffer = ReplayBuffer()

gamma = 0.99
batch_size = 128
learning_starts = 1_000
gradient_clip = 5.0

epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.99995

target_update_freq = 2_000
step_count = 0

num_episodes = 10_000
log_every = 50


def select_action(state, action_mask):
    global epsilon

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
        return None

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
    return loss.item()


for episode in range(num_episodes):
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
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if step_count % target_update_freq == 0:
            target_net.load_state_dict(policy_net.state_dict())

        if done:
            break

    if episode % log_every == 0:
        print(
            f"Episode {episode:5d} | reward: {total_reward:7.2f} | "
            f"max_tile: {max_tile:5d} | epsilon: {epsilon:.3f} | steps: {step_count}"
        )

torch.save(policy_net.state_dict(), "policy_net.pt")
print("Saved policy_net.pt")
