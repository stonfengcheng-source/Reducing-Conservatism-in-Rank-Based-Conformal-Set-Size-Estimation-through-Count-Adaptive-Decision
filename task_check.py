"""Print Table 11 from the saved per-classifier mean squared errors."""

import argparse
import csv
from collections import defaultdict
from math import fsum, sqrt
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parent / "reproduction/results/mse.csv"
TOLERANCE = 1e-12


def mean(values):
    return fsum(values) / len(values)


def summarize(rows, normalized):
    """Average MSE within tasks, then across tasks, before taking square roots."""
    tasks = defaultdict(list)
    for row in rows:
        divisor = (int(row["K"]) - 1) ** 2 if normalized else 1
        pair = tuple(float(row[key]) / divisor for key in ("Minimax", "Conditional"))
        tasks[row["suite"], row["dataset"]].append(pair)

    if not tasks:
        raise ValueError("No multiclass tasks in this sample")
    pairs = [tuple(map(mean, zip(*models))) for models in tasks.values()]
    base, corrected = zip(*pairs)
    lower = sum(b - a < -TOLERANCE for a, b in pairs)
    higher = sum(b - a > TOLERANCE for a, b in pairs)
    tied = len(pairs) - lower - higher
    return len(pairs), sqrt(mean(base)), sqrt(mean(corrected)), lower, tied, higher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    with args.csv_path.open(encoding="utf-8", newline="") as stream:
        multi = [row for row in csv.DictReader(stream) if int(row["K"]) > 2]
    without_imagenet = [r for r in multi if r["suite"] != "imagenet-multiclass"]

    print("| Scale | Sample | Tasks | Minimax | Conditional | Lower | Tied | Higher |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for scale in ("Labels", "Normalized"):
        for sample, rows in (("All", multi), ("No ImageNet", without_imagenet)):
            n, base, corrected, lower, tied, higher = summarize(rows, scale == "Normalized")
            print(f"| {scale} | {sample} | {n} | {base:.5f} | {corrected:.5f} | "
                  f"{lower} | {tied} | {higher} |")


if __name__ == "__main__":
    main()
