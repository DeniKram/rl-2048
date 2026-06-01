import random

from game2048 import Game2048

env = Game2048()
state = env.reset()

for _ in range(10):
    legal = env.get_legal_actions()
    action = random.choice(legal)
    state, reward, done, _ = env.step(action)

    env.render()
    print("reward:", reward, "legal:", legal)

    if done:
        break
