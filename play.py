"""
Play 2048 with a trained DQN checkpoint and save a report for GitHub/docs.

Examples:
  python play.py
  python play.py --weights policy_net_best.pt --games 5 --save-dir results
  python play.py --games 1 --save results/demo_game.md --log-every 5
"""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from agents.agent import DuelingDQN, select_greedy_action
from env.game2048 import Game2048

ACTION_NAMES = ("up", "down", "left", "right")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class GameResult:
    seed: int | None
    steps: int
    total_reward: float
    max_tile: int
    final_board: list[list[int]]


def load_policy(weights_path: str) -> DuelingDQN:
    net = DuelingDQN().to(DEVICE)
    net.load_state_dict(
        torch.load(weights_path, map_location=DEVICE, weights_only=True)
    )
    net.eval()
    return net


def format_board(board) -> str:
    lines = []
    for row in board:
        cells = [f"{v:5d}" if v else "    ." for v in row]
        lines.append(" | ".join(cells))
    return "\n".join(lines)


def select_action(net: DuelingDQN, state, action_mask) -> int:
    state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    mask_t = torch.tensor(action_mask, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        q = net(state_t)
    return select_greedy_action(q, mask_t)


def play_one_game(
    net: DuelingDQN,
    seed: int | None = None,
    max_steps: int = 20_000,
    log_every: int = 0,
) -> tuple[GameResult, list[str]]:
    env = Game2048()
    if seed is not None:
        env.seed(seed)

    lines: list[str] = []
    state = env.reset()
    mask = env.get_action_mask()
    total_reward = 0.0
    step = 0

    def log_block(title: str):
        lines.append(f"### {title}\n")
        lines.append("```text")
        lines.append(format_board(env.board))
        lines.append("```\n")

    log_block(f"Start (seed={seed})")

    while step < max_steps:
        action = select_action(net, state, mask)
        state, reward, done, _ = env.step(action)
        mask = env.get_action_mask()
        total_reward += reward
        step += 1

        if log_every > 0 and step % log_every == 0:
            lines.append(
                f"- **Step {step}** — `{ACTION_NAMES[action]}` "
                f"(reward {reward:+.2f}, max tile {env.max_tile()})\n"
            )
            lines.append("```text")
            lines.append(format_board(env.board))
            lines.append("```\n")

        if done:
            break

    result = GameResult(
        seed=seed,
        steps=step,
        total_reward=round(total_reward, 2),
        max_tile=env.max_tile(),
        final_board=env.board.tolist(),
    )
    log_block("Game over")
    return result, lines


def write_game_markdown(path: Path, weights: str, result: GameResult, body_lines: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = [
        "# 2048 — AI game replay\n",
        f"- **Weights:** `{weights}`\n",
        f"- **Played at:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n",
        f"- **Seed:** {result.seed}\n",
        f"- **Steps:** {result.steps}\n",
        f"- **Total reward:** {result.total_reward}\n",
        f"- **Max tile:** {result.max_tile}\n",
        "\n## Replay\n",
        *body_lines,
    ]
    path.write_text("".join(content), encoding="utf-8")


def write_summary(path: Path, weights: str, results: list[GameResult]):
    path.parent.mkdir(parents=True, exist_ok=True)
    peaks = [r.max_tile for r in results]
    payload = {
        "weights": weights,
        "games": len(results),
        "mean_max_tile": sum(peaks) / len(peaks) if peaks else 0,
        "best_max_tile": max(peaks) if peaks else 0,
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Play 2048 with a trained policy")
    parser.add_argument("--weights", default="policy_net_best.pt", help="Checkpoint file")
    parser.add_argument("--games", type=int, default=1, help="Number of games")
    parser.add_argument("--seed", type=int, default=None, help="RNG seed (single game)")
    parser.add_argument("--save-dir", default="results", help="Directory for outputs")
    parser.add_argument(
        "--save",
        default=None,
        help="Markdown path for one game (default: results/game_<time>.md)",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=0,
        help="Log board every N moves in markdown (0 = start/end only)",
    )
    parser.add_argument("--quiet", action="store_true", help="Less console output")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if not weights_path.is_file():
        raise SystemExit(f"Weights not found: {weights_path}")

    net = load_policy(str(weights_path))
    save_dir = Path(args.save_dir)
    all_results: list[GameResult] = []

    for game_idx in range(args.games):
        seed = args.seed if args.games == 1 else (args.seed + game_idx if args.seed is not None else None)
        result, body = play_one_game(net, seed=seed, log_every=args.log_every)
        all_results.append(result)

        if not args.quiet:
            print(f"\n=== Game {game_idx + 1}/{args.games} ===")
            print(f"steps={result.steps}  max_tile={result.max_tile}  reward={result.total_reward}")
            print(format_board(result.final_board))

        if args.games == 1 or args.save:
            md_path = Path(args.save) if args.save else save_dir / f"game_{game_idx + 1:03d}.md"
            if args.games == 1 and not args.save:
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                md_path = save_dir / f"game_{stamp}.md"
            write_game_markdown(md_path, str(weights_path), result, body)
            if not args.quiet:
                print(f"Saved replay: {md_path}")

    summary_path = save_dir / "summary.json"
    write_summary(summary_path, str(weights_path), all_results)
    if not args.quiet:
        peaks = [r.max_tile for r in all_results]
        print(f"\nSaved summary: {summary_path}")
        print(f"Mean max tile: {sum(peaks) / len(peaks):.1f}  |  Best: {max(peaks)}")


if __name__ == "__main__":
    main()
