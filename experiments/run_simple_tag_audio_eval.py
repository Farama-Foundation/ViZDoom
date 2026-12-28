"""Run independent audio-evaluation shards, keeping all results on shared storage."""

import argparse
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hunter-checkpoint", nargs="+", required=True)
    parser.add_argument("--prey-checkpoint", required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--base-port", type=int, default=30000)
    parser.add_argument("--start-manifest", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("deterministic", "sampled"),
        default=["deterministic"],
    )
    parser.add_argument(
        "--ablations",
        nargs="+",
        choices=("intact", "muted", "shuffled", "blind", "blind_muted"),
        default=["intact", "muted", "shuffled", "blind", "blind_muted"],
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    script_dir = Path(__file__).resolve().parent
    jobs = list(
        itertools.product(
            args.hunter_checkpoint,
            args.modes,
            args.ablations,
        )
    )

    def run(item):
        index, (checkpoint, mode, ablation) = item
        name = f"{Path(checkpoint).stem}_{mode}_{ablation}"
        command = [
            sys.executable,
            str(script_dir / "evaluate_simple_tag_audio.py"),
            str(args.experiment),
            "--hunter-checkpoint",
            checkpoint,
            "--prey-checkpoint",
            args.prey_checkpoint,
            "--episodes",
            str(args.episodes),
            "--output",
            str(args.output / name),
            "--modes",
            mode,
            "--ablations",
            ablation,
            "--base-port",
            str(args.base_port + index * 100),
            "--seed",
            str(args.seed),
            "--device",
            str(args.device),
        ]
        if args.start_manifest:
            command += ["--start-manifest", str(args.start_manifest)]
        print(f"Starting {name}", flush=True)
        with (args.output / f"{name}.log").open("w") as log:
            result = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        print(f"Finished {name}: exit {result.returncode}", flush=True)
        return result.returncode

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        statuses = list(pool.map(run, enumerate(jobs)))
    return int(any(statuses))


if __name__ == "__main__":
    raise SystemExit(main())
