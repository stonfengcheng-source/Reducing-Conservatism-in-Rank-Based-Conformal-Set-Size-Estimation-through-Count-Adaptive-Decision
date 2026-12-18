# Adaptive Rank certificate

This calculation uses no prediction table. Run from the reproduction root with Python assertions enabled.

~~~text
python study/adaptive_rank.py --out results/correction/adaptive_rank.json
python study/adaptive_rank.py --recheck
~~~

The first command reads the finite designs in **study/decision_design.json** and the two earlier certificates, **results/correction/independent_finite.json** and **results/correction/exact_action.json**. The second command regenerates those certificates and compares them against their recorded values. It also reads **results/correction/smooth_bounds.json** to run the comparison in **study/exact_action.py**. Only the Python standard library and the included study files are required.

## Rule

For level .90 and half splits, let X_j count true ranks no larger than j, with L = K−1. Use the finite integer action a_x in **decision_design.json**, dividing by 10^16. Let A_x equal one below s, a_x on the inclusive count range [s,t], and zero above t.

| N | k | s | t |
|---:|---:|---:|---:|
| 200 | 91 | 150 | 199 |
| 1,000 | 451 | 837 | 952 |
| 5,000 | 2,251 | 4,359 | 4,628 |

Estimate the expected size by one plus the sum of A_{X_j} for j from 1 to L when X_L > X_1. Otherwise use a_{X_j} for every j. The latter case includes every binary table. These count ranges were found by probing the scalar binomial problem and verifying the inequalities below on the full parameter range, without using any empirical prediction data. They are sufficient bounds. Their optimality is not asserted.

## What is certified

For each of these three designs and every 2 ≤ K ≤ 1,000, the worst MSE over distributions of true ranks is exactly (K−1)^2 times the worst MSE of the underlying scalar action in both of the following cases.

- Using the stored action gives the same certified numerical upper bound as the original finite Rank rule. The calculation treats the stated integer fractions exactly. The scalar risk of that action is certified to within 10^−13 of the minimax value.
- Using the mathematical exact minimax scalar action gives an exact minimax rule for Rank. Certification of this statement uses probability bounds on the unknown optimum. The stored finite action suffices to run the implemented procedure.

For K ≥ 3 the estimate cannot be written as a sum of functions of individual counts. On the four count vectors (x,y,…,y) with x in {0,1} and y in {1,2}, three estimates equal K. The fourth is strictly smaller.

The direct argument in the paper uses two facts.

1. Each marginal loss can increase only when its count is in a clipped tail and some true rank is intermediate. A union bound over positions of such a rank gives the conditional bound using N−1 binomial trials. The unconditional bound simply counts tail events with N trials.
2. Even if all counts coincide, pair differences of the gated actions equal the differences for the always-saturated A. This identity allows a lower bound on the Jensen gap via covariance with an inter-rank count.

In the JSON, **denominator** scales all recorded quantities for risks, derivatives, costs and conditional budgets. **central** gives exact decimal endpoints l and u. **outer_risk_upper** bounds scalar risk outside this interval. **derivative_lower** bounds the expected one-count decrement of A, equal to minus the derivative of its binomial mean divided by N. **derivative_transfer_upper** bounds the difference in this decrement between the two saturated actions. **cost_upper** bounds the unconditional positive change in each marginal squared loss. Multiplying it by 999 costs no more than the scalar risk margin guaranteed by **lower** minus **outer_risk_upper**. **conditional_cost_upper** bounds the expected positive change given a specified intermediate-rank observation, whenever the population accuracy of the cut is in [l,u]. This is below **conditional_budget_lower**, a conservative lower bound on the available Jensen gap per N times the probability of an intermediate rank, when all cuts are in [l,u]. If that probability vanishes the decision is unchanged.

## Numerical details

Each probability uses a subprobability mass in integer units of 10^−30. To upper-bound an event, subtract the subprobability of its complement from one. Signed sums of first differences charge the maximum absolute negative difference once as a possible loss over the entire mass. A positive difference multiplied by a binomial mass on an interval uses the smaller of the endpoint masses, since a binomial point probability is unimodal in its parameter. For each clipped tail the change bound maximizes the quadratic d(2b−d) over the interval of possible distances d from the relevant endpoint, with b the corresponding distance of the target. This maximum, clipped below at zero, is monotone in b. Multiplying each cost bound and tail probability at the appropriate opposite endpoints gives a full interval enclosure. The script bisects rational intervals until all inequalities hold.

The marginal cost bound uses the action interval from **exact_action.json**, which also encloses the stored action. Let g be the scalar bracket width. At any prior atom v of mass α, the expected squared difference between the two scalar actions is at most 4g/α. Simultaneous saturation leaves this bound valid. To move to q in the central interval, the script bisects the gaps between the prior atoms and bounds H(q,v) = (1+(q−v)^2/[v(1−v)])^N at the two endpoints in each nearest-atom region. Cauchy–Schwarz and the binomial derivative formula bound the error in the expected decrement by 2√(gH(q,v)/α)/(1−q) on that region.

For outer risks the script repeats the likelihood-ratio comparison of **exact_action.py** from the extreme prior atoms out to the tail cutoffs, with a stronger requirement outside the central range [l,u]. Specifically it bounds both actions' scalar risks by the scalar lower endpoint minus 999 times the stated unconditional cost allowance c. Beyond the tail cutoffs, stochastic monotonicity applies to the exact action. For the integer action the script uses the monotone envelopes of **independent_finite.py**. Raw integer values, endpoints and subdivision leaf counts are in **adaptive_rank.json**.
