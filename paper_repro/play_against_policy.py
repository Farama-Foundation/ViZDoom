import sys
from argparse import ArgumentParser
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_repro.marl.human_policy_duel import play_against_policy  # noqa: E402


def main() -> None:
    parser = ArgumentParser(
        description="Play multi_duel against a trained IPPO policy at normal FPS."
    )
    parser.add_argument("-e", "--episodes", type=int, default=1)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to a saved BenchMARL checkpoint (.pt) file",
    )
    parser.add_argument("--port", type=int, default=5029)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("human_vs_policy_results.json"),
        help="JSON file for per-episode and aggregate metrics",
    )
    args = parser.parse_args()
    play_against_policy(
        args.checkpoint,
        episodes=args.episodes,
        port=args.port,
        seed=args.seed,
        output=args.output,
    )


if __name__ == "__main__":
    main()
