"""Replay expected and realized size errors without training."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binom

here = Path(__file__).resolve().parent

def load(file):
    with np.load(file, allow_pickle=False) as z:
        p, y = z['probs'], z['labels']
    if p.shape != (10000, 10) or y.shape != (10000,) or not np.isfinite(p).all() or not np.all((0 <= y) & (y < 10)):
        raise ValueError(file)
    t = p[np.arange(len(y)), y, None]
    return (p > t).sum(1) + ((p == t) & (np.arange(10) < y[:, None])).sum(1)

def replay(name, rank, rules):
    prob = np.bincount(rank, minlength=10) / 10000
    rng = np.random.default_rng(20261217)
    rows = np.array([rng.permutation(rank) for _ in range(200)])
    for design, vector in rules.items():
        N, n, p = map(int, design.split('_'))
        k = ((n + 1) * p + 99) // 100
        target = 1 + binom.cdf(k-1, n, prob.cumsum()[:-1].clip(0, 1)).sum()
        realized = 1 + np.partition(rows[:, N:N+n], k-1, axis=1)[:, k-1]
        split = np.stack([(rows[:, :N] <= j).sum(1) for j in range(9)], 1)
        draws = np.random.default_rng(20261218).multinomial(N, prob, 20000)
        for protocol, counts, truth in [('split', split, realized), ('mean', draws.cumsum(1)[:, :9], target)]:
            loss = (1 + np.asarray(vector)[counts].sum(1) - truth)**2
            yield name, N, n, p, protocol, loss.mean()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--outputs', type=Path, help='Folder containing the six training exports')
    parser.add_argument('--csv', type=Path, help='Optional new CSV path')
    args = parser.parse_args()
    ranks = json.loads((here/'ranks.json').read_text())
    rules = json.loads((here/'decisions.json').read_text())
    results = []
    for name, digits in ranks.items():
        rank = load(args.outputs/(name+'.npz')) if args.outputs else np.array(list(digits), dtype=int)
        results.extend(replay(name, rank, rules))
    keys = ['model','N','n','p','protocol']
    df = pd.DataFrame(results, columns=keys+['mse'])
    if not args.outputs:
        ref = pd.read_csv(here/'restricted.csv').set_index(keys).sort_index()
        got = df.set_index(keys).sort_index()
        assert len(ref) == 132 and got.index.equals(ref.index)
        np.testing.assert_allclose(got.mse, ref.mse, atol=1e-13, rtol=1e-8)
        print('Matched all 132 stored MSEs.')
    if args.csv:
        df.to_csv(args.csv, index=False, mode='x')
    print(df.groupby(keys[1:]).mse.mean().unstack()**0.5)

if __name__ == '__main__':
    main()
