# Reducing Conservatism in Rank-Based Conformal Set Size Estimation through Count-Adaptive Decisions

How many labels will a classifier return after fresh calibration? This repository provides estimators of expected set size, numerical risk certificates and evaluation scripts. The estimators use true-label rank counts from a fixed classifier.

![Risk curves and count-dependent decisions from Figure 2](figures/risk.png)

## Quick start

Use Python 3.12 from the repository root. These commands use only the standard library and summarize saved errors.

```sh
python reproduce.py
python cifar10/pooled.py
python task_check.py
```

To estimate expected set size on a new rank histogram, supply counts from best to worst rank. The example uses 5,000 evaluation cases, 2,500 future calibration cases and 90% target coverage.

```python
from reproduce import estimate
print(estimate([4578, 422], "Restricted"))
print(estimate([4400, 400, 200], "Conditional"))
```

The lookup tables in this API support evaluation sizes of 200, 1,000 and 5,000 with calibration size N/2 and 90% coverage. Restricted uses a count-specific decision under a worst-case MSE limit. Conditional uses intermediate ranks to decide whether to apply a correction.

## Table 11 — Multiclass task-weighted RMSE

Run [`python task_check.py`](task_check.py) to reproduce Table 11 for N = 5,000 evaluation cases, n = 2,500 calibration cases and target coverage p = 0.90. The script reads [the saved per-model errors](reproduction/results/mse.csv) and prints the table below. No training or downloads are needed.

| Scale | Sample | Tasks | Minimax | Conditional | Lower | Tied | Higher |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Labels | All | 80 | 18.63485 | 0.32768 | 73 | 1 | 6 |
| Labels | No ImageNet | 79 | 4.06240 | 0.32908 | 72 | 1 | 6 |
| Normalized | All | 80 | 0.13582 | 0.04490 | 73 | 1 | 6 |
| Normalized | No ImageNet | 79 | 0.13544 | 0.04518 | 72 | 1 | 6 |

The full sample contains 632 multiclass prediction tables from 80 tasks. Excluding the eight ImageNet tables leaves 624 tables from 79 tasks. Each task is one `(suite, dataset)` pair.

- **Labels** uses the saved mean squared errors (MSEs). **Normalized** divides each MSE by (K − 1)², where K is the number of classes.
- For each estimator, average the MSEs within each task, give each task equal weight, then take the square root. Round only the final RMSE to five decimal places.
- **Lower**, **Tied** and **Higher** compare the task-level MSE of Conditional with Minimax on each scale. Absolute differences of at most 10⁻¹² count as ties.

## Recompute results on CPU

Install dependencies in a fresh virtual environment. The following scripts work offline after installation.

```sh
python -m pip install -r requirements.txt
python ablation/run.py
python cifar10/evaluate.py
```

| Analysis | Inputs and calculation | Expected result |
| --- | --- | --- |
| Binary count ablation | Integrate squared error over the binomial count distribution for each of 1,159 empirical rank histograms. Replace decisions inside or outside the inclusive interval 4,422–4,578. | Restricted reduces pooled RMSE by 4.10% relative to Hard and 1.12% relative to Soft. |
| Multiclass rank ablation | Start from saved Always MSE and target for 632 tables. Recompute the adjustment for samples with no intermediate ranks. | Minimax and Conditional have 164 and 17 tables with RMSE of at least one label, respectively. |
| CIFAR-10 | Recompute six runs across 11 designs and two evaluation protocols from saved rank sequences. | All 132 Restricted MSEs match the reference CSV within numerical tolerance. |

The ablations measure empirical error. Replacing individual decisions can violate the risk limit. The multiclass calculation reuses the unconditional loss rather than recomputing the full joint distribution. See [CalArena sources and terms](reproduction/DATA.md) and the [rank correction](reproduction/study/ADAPTIVE_RANK.md).

## CIFAR-10

![CIFAR-10 diagnostics](figures/cifar10.png)

ResNet-18 and MobileNetV3-Small each use seeds 17, 29 and 43. All six models share the same 10,000 test images. The saved rank sequences encode ranks 1 through 10 as digits 0 through 9 in test order. They omit labels, probabilities and images.

- **mean** uses 20,000 evaluation histograms per run and design. The target is expected set size over fresh calibration.
- **split** uses 200 permutations. Evaluation and calibration cases are disjoint within each permutation. The target is realized set size. Permutations can reuse test cases.
- **Pooling** takes the square root of the mean of six MSEs. At N = 1,000 and n = 500, expected-size RMSE is 0.09152, 0.04864 and 0.17937 for coverage targets of 80%, 90% and 95%.

### Optional training and evaluation from probabilities

Use a separate Python 3.12 environment with an NVIDIA GPU and a driver compatible with CUDA 12.6. The script downloads [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) to cifar10/raw/data. Existing full exports are reused. Training outcomes may vary across systems.

```sh
python -m pip install -r requirements-train.txt
python cifar10/raw/train.py smoke
python cifar10/raw/train.py full
python cifar10/evaluate.py --outputs cifar10/raw/outputs --csv new_results.csv
```

The evaluator reads six NPZ files with probs and labels arrays. It resolves ties by ascending class index and writes a new CSV. The default replay checks the archived results. New model outputs are evaluated without imposing archived scores.

## Numerical certificates

Run with Python assertions enabled. Larger designs can take substantially longer.

```sh
cd reproduction
python study/decision_proof.py --max-N 200 --out sample_bounds.json
python study/smooth_proof.py --out restricted_bounds.json
python study/adaptive_rank.py --out rank_bounds.json
```

[Frontiers](figures/frontiers.png) · [Pointwise risk](figures/pointwise.png) · [Protection](figures/protection.png)

## Scope

This release includes selected numerical certificates, rank statistics and the main ablations. External estimator comparisons and the full optimization pipeline are outside this release.
