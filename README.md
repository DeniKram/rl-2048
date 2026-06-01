# rl-2048

Train a **2048** player with **deep reinforcement learning** in **PyTorch**. A custom game environment, a **Dueling Double DQN** agent (CNN on the board), and scripts to train, fine-tune, and watch the network play.

Training and fine-tuning were run on a **personal NVIDIA GPU** (CUDA). The agent learns entirely from self-play—no human demonstrations.

## Result

Greedy evaluation with the best checkpoint (`policy_net_best.pt`) after fine-tuning:

| Metric | Value |
|--------|------:|
| **Best tile** | **512** |
| Steps (demo game) | 439 |
| Training eval peak | 1024 (single greedy eval during fine-tune) |

Final board from a recorded demo game:

```text
    2 |     4 |    16 |     4
  512 |    16 |    32 |    64
    4 |   256 |     8 |     4
    2 |     4 |    32 |     2
```

Full replay notes: [`results/demo_game.md`](results/demo_game.md) · stats: [`results/summary.json`](results/summary.json)

## Approach

| Component | Description |
|-----------|-------------|
| **Environment** | `env/game2048.py` — rules, legal-move masking, shaped rewards, one-hot board state `(16×4×4)` |
| **Agent** | `agents/agent.py` — Dueling DQN with small CNN |
| **Training** | `train.py` — replay buffer, ε-greedy exploration, Double DQN targets |
| **Fine-tune** | `finetune.py` — load checkpoint, lower LR, less exploration, greedy eval + `policy_net_best.pt` |
| **Play** | `play.py` — run games and export Markdown/JSON for demos |

## Requirements

- Python 3.10+
- PyTorch with CUDA (optional; CPU works but is slower)

```bash
python -m venv venv
venv\Scripts\pip install -r requirements.txt   # Windows
# source venv/bin/activate && pip install -r requirements.txt   # Linux/macOS
```

## Usage

**Train from scratch** (~10k episodes):

```bash
python train.py
```

**Fine-tune** from `policy_net.pt` (recommended after first training):

```bash
python finetune.py
```

**Play** with the best weights and save a report for README/docs:

```bash
python play.py --weights policy_net_best.pt --save results/demo_game.md --log-every 10
```

Checkpoints:

- `policy_net.pt` — weights after the last training run  
- `policy_net_best.pt` — best weights by greedy eval (use this for play)

## Project layout

```
agents/agent.py      # DuelingDQN network
env/game2048.py      # 2048 environment
train.py             # initial training
finetune.py          # phase-A fine-tuning
play.py              # run agent & export results
results/             # demo replays and summaries
```

## License

MIT (add a `LICENSE` file if you publish formally).
