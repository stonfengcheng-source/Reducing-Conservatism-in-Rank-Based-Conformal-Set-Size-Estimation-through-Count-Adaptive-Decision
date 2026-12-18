"""Pool the Restricted estimator across six training runs per design."""
from collections import defaultdict
import csv
import math
from pathlib import Path

groups = defaultdict(dict)
with Path(__file__).with_name("restricted.csv").open(newline="") as source:
    for row in csv.DictReader(source):
        key = (int(row["N"]), int(row["n"]), int(row["p"]), row["protocol"])
        if row["model"] in groups[key]:
            raise ValueError(f"Duplicate run for {key}")
        groups[key][row["model"]] = float(row["mse"])
if len(groups) != 22:
    raise ValueError("Expected eleven designs with two targets each")
print("N n coverage protocol Restricted_RMSE")
for key, runs in sorted(groups.items()):
    if len(runs) != 6:
        raise ValueError(f"Incomplete group {key}")
    print(*key, f"{math.sqrt(math.fsum(runs.values()) / 6):.5f}")
