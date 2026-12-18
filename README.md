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
