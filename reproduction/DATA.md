# Data, attribution and scope

The input to the offline study is `results/census/frequencies.csv`. One row records the number of times the observed class was ranked 1st through Kth by a given frozen classifier on a given test table. We process the CalArena test splits, rank predictions in decreasing order, resolve ties by ascending original column index, and sum integer counts. We retain classes even when there are no examples with that true class. We neither pool predictions across classifiers nor use the separate calibration files as observations.

## Source and transformation

Eugène Berta, David Holzmüller, Francis Bach and Michael I. Jordan, [CalArena](https://arxiv.org/abs/2605.30188), 2026. The [pinned release](https://huggingface.co/datasets/probkit/CalArena/tree/c2d20acde32ad811aa0a86f7452e106213e29cf2) specifies [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the benchmark. The original predictions retain their respective source terms. See the [dataset card](https://huggingface.co/datasets/probkit/CalArena) and the license archive there. The supplemental material contains transformed histograms and computed statistics. It omits the raw per-example probabilities, images, record-level labels and third-party code.
