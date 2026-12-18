"""Pool empirical MSE by table and evaluate frozen 90% rank rules."""
import csv
import json
from pathlib import Path
from math import sqrt, fsum
from itertools import accumulate

root = Path(__file__).resolve().parent / "reproduction"


def estimate(histogram, method="Restricted"):
    """Use rank counts (best to worst), half calibration, 90% target."""
    if not 2 <= len(histogram) <= 1000 or any(type(x) is not int or x < 0 for x in histogram):
        raise ValueError("Expected 2–1000 nonnegative integer rank counts")
    N = sum(histogram)
    if N not in (200, 1000, 5000):
        raise ValueError("Expected N=200, 1000 or 5000")
    def design(file):
        return next(r for r in json.loads((root/file).read_text()) if r['N'] == N)
    name = {"Restricted":"smooth", "Conditional":"decision", "Minimax":"decision"}[method]
    action = design(f"study/{name}_design.json")["action"]
    bounds = design("results/correction/adaptive_rank.json")
    counts = list(accumulate(histogram[:-1]))
    active = method == "Conditional" and counts[-1] > counts[0]
    def value(x):
        if active and not bounds["lo"] <= x <= bounds["hi"]:
            return float(x < bounds["lo"])
        return action[x] / 10**16
    return 1 + fsum(map(value, counts))


if __name__ == "__main__":
    with (root/"results/census/frequencies.csv").open(encoding="utf8") as f:
        tables = list(csv.DictReader(f))
    assert len(tables) == 1791
    assert all(sum(map(int, r["ranks"].split())) == int(r["source_n"]) for r in tables)
    with (root/"results/mse.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    for group, size in (("binary",1159), ("multiclass",632)):
        data = [r for r in rows if (int(r["K"])==2)==(group=="binary")]
        assert len(data)==size
        for method in ("Minimax","Restricted","Conditional"):
            values = [float(r[method]) for r in data]
            print(group, method, "RMSE %.5f" % sqrt(fsum(values)/size),
                  "tables with RMSE >= 1", sum(x>=1 for x in values))
    print("Example estimate", estimate([4578,422]))
