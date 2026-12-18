# RankSize

**Reducing Conservatism in Rank-Based Conformal Set Size Estimation through Count-Adaptive Decisions**

RankSize estimates the expected number of labels in a conformal prediction set after fresh calibration. Estimation error is measured in labels. It is distinct from prediction-set coverage.

## CIFAR-10

Six runs combine ResNet-18 and MobileNetV3-Small with seeds 17, 29 and 43. Each model uses the same 10,000 CIFAR-10 test images. Pooled RMSE is the square root of the average of the six mean squared errors.

- **mean** draws 20,000 evaluation histograms from each empirical rank law and scores the estimate against its expected size over fresh calibration.
- **split** uses 200 random permutations per run. Evaluation and calibration rows are disjoint within a permutation. The target is the realized calibration size in labels. Repeated permutations share test cases.
- **Pooling** averages the six MSEs before taking the square root. The three seeds per model do not represent six independent test sets. Differences between rows can reflect the distance of each classifier's accuracy from the coverage threshold.

### Restricted estimator

For N = 1,000 and n = 500, the expected-size RMSE is 0.09152 at 80% coverage, 0.04864 at 90% and 0.17937 at 95%.

![CIFAR-10 diagnostics](figures/cifar10.png)

Run `python cifar10/pooled.py` with Python 3 to pool the [Restricted results](cifar10/restricted.csv) across six runs for all eleven designs. The script uses only the standard library.

## Additional figures

[Frontiers](figures/frontiers.png) · [Pointwise risk](figures/pointwise.png) · [Protection](figures/protection.png)

## Data

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Krizhevsky, Nair and Hinton. The public tables contain aggregate errors. Raw probabilities, test labels and model weights are omitted.

## Rank-based estimation

Run `python reproduce.py` from the repository root with Python 3.12. It pools stored table-level MSEs for 1,159 binary and 632 multiclass CalArena prediction tables. The main design uses 5,000 evaluation samples and 2,500 calibration samples at 90% target coverage. Each table has equal weight. The Restricted RMSE is 0.06299 labels for binary tasks and 0.08509 for multiclass tasks. Conditional reduces the number of multiclass tables with RMSE of at least one label from 164 to 17 relative to Minimax.

To estimate expected set size from a new histogram of true-label ranks, use the following example. The histogram lists counts in order from first to last rank.

```python
from reproduce import estimate
print(estimate([4578, 422], "Restricted"))
print(estimate([4400, 400, 200], "Conditional"))
```

The stored decisions cover N = 200, 1,000 and 5,000 with half-size calibration and 90% target coverage. See [data sources](reproduction/DATA.md) and the [intermediate rank rule](reproduction/study/ADAPTIVE_RANK.md).

## Numerical certificates

Run from the repository root with assertions enabled. The first calculation uses NumPy. Larger designs can take substantially longer.

```sh
cd reproduction
python study/decision_proof.py --max-N 200 --out sample_bounds.json
python study/smooth_proof.py --out restricted_bounds.json
python study/adaptive_rank.py --out rank_bounds.json
```

This release contains selected estimates, numerical certificates and aggregate results. The pooling scripts read saved errors. They do not retrain networks or regenerate individual prediction tables.
