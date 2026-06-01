import torch
import torch.nn as nn

from env.game2048 import STATE_CHANNELS

MASK_FILL = -1e9


class DuelingDQN(nn.Module):
    def __init__(self):
        super().__init__()

        self.feature = nn.Sequential(
            nn.Conv2d(STATE_CHANNELS, 64, kernel_size=2, stride=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=2, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 2 * 2, 256),
            nn.ReLU(),
        )

        self.value = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        self.advantage = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4),
        )

    def forward(self, x):
        x = self.feature(x)
        value = self.value(x)
        advantage = self.advantage(x)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))


def mask_q_values(q_values, action_mask):
    illegal = action_mask <= 0
    return q_values.masked_fill(illegal, MASK_FILL)


def select_greedy_action(q_values, action_mask):
    q_masked = mask_q_values(q_values, action_mask)
    return int(q_masked.argmax(dim=1).item())
