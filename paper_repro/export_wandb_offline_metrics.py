"""Export the history rows of offline W&B run files to one long CSV.

Usage: python paper_repro/export_wandb_offline_metrics.py EXP_DIR... --out metrics.csv
[--prefix eval/ --prefix counters/total_frames]

Reads ``EXP_DIR/wandb/latest-run/run-*.wandb`` directly, so no W&B server or
API key is needed. Rows: run, step (counters/total_frames when logged, else
_step), metric, value.
"""

import argparse
import csv
import json
from pathlib import Path

from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal import datastore


STEP_KEY = "counters/total_frames"


def history_rows(path):
    store = datastore.DataStore()
    store.open_for_scan(str(path))
    while True:
        data = store.scan_data()
        if data is None:
            return
        record = wandb_internal_pb2.Record()
        record.ParseFromString(data)
        if record.WhichOneof("record_type") != "history":
            continue
        row = {}
        for item in record.history.item:
            key = item.key or "/".join(item.nested_key)
            try:
                row[key] = json.loads(item.value_json)
            except json.JSONDecodeError:
                continue
        yield row


def find_wandb_file(exp: Path) -> Path:
    for pattern in ("wandb/latest-run/run-*.wandb", "wandb/run-*/run-*.wandb"):
        files = sorted(exp.glob(pattern))
        if files:
            return files[-1]
    raise AssertionError(f"no offline run file under {exp}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", action="append", default=None)
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="preserve existing rows in --out and deduplicate by (run, step, metric)",
    )
    args = parser.parse_args()
    prefixes = tuple(args.prefix or ("eval/", "validity/", STEP_KEY))
    merged = {}
    if args.merge_existing and args.out.is_file():
        with args.out.open(newline="") as handle:
            for row in csv.DictReader(handle):
                merged[(row["run"], float(row["step"]), row["metric"])] = float(
                    row["value"]
                )
    for exp in args.experiments:
        wandb_file = find_wandb_file(exp)
        run = wandb_file.stem.removeprefix("run-")
        last_step = 0
        for row in history_rows(wandb_file):
            step = row.get(STEP_KEY, row.get("_step", last_step))
            last_step = step
            for key, value in row.items():
                if isinstance(value, (int, float)) and key.startswith(prefixes):
                    merged[(run, float(step), key)] = float(value)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["run", "step", "metric", "value"])
        for (run, step, key), value in sorted(merged.items()):
            writer.writerow([run, step, key, value])
    print(f"wrote {len(merged)} rows to {args.out}")


if __name__ == "__main__":
    main()
