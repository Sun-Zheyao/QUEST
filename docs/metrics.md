# Metric definitions

For observation i, the count pair satisfies 0 ≤ kᵢ ≤ nᵢ, nᵢ > 0, and
yᵢ = kᵢ/nᵢ. Point predictions and interval endpoints are on the ratio scale.
For confidence level c, let α = 1 − c and let [Lᵢ, Uᵢ] be the interval.
Endpoints count as covered.

## Interval and point metrics

The interval score is

ISα(y,L,U) = (U − L) + (2/α)(L − y)1{y < L}
+ (2/α)(y − U)1{y > U}.

The multi-level interval score is

WMLIS = (1/3) Σ_{α ∈ {0.20,0.10,0.05}} [(1/N) Σᵢ ISα(yᵢ,Lᵢα,Uᵢα)].

The matrix tables label this quantity `WMIS`. The weights act across
confidence levels, not across observations or trial denominators. At one
confidence level, the score is the corresponding mean interval score.
It is nonnegative but has no upper bound of one: a narrow interval with
miscoverage can have a large score because of its penalty term.

Coverage(c) = (1/N) Σᵢ 1{Lᵢc ≤ yᵢ ≤ Uᵢc}.

Absolute_coverage_error(c) = |Coverage(c) − c|.

Coverage_deficit(c) = max(c − Coverage(c), 0).

Mean_interval_width(c) = (1/N) Σᵢ (Uᵢc − Lᵢc).

MAE = (1/N) Σᵢ |yᵢ − μ̂ᵢ|.

Denominator_weighted_MAE = Σᵢ nᵢ|yᵢ − μ̂ᵢ| / Σᵢ nᵢ.

The trial-normalized binomial cross-entropy is

CE = −Σᵢ [kᵢ log μ̂ᵢ + (nᵢ − kᵢ)log(1 − μ̂ᵢ)] / Σᵢ nᵢ.

The implementation clips probabilities only inside logarithms to avoid
undefined numeric operations. The combinatorial term is not included in CE.
For tables averaged over confidence levels, coverage error and width are
averaged across the three levels. Point metrics do not change with interval
confidence level.

## Aggregation

Metrics are first calculated within each frozen dataset/fold test set.
Dataset-level tables average its five folds. Main and ablation summary
means first average datasets within a source family and then source families
with equal weights. Reported SD is across the five resulting outer-fold
macro scores, not across individual observations. Three datasets belong to
each of ten source families. Coverage errors are calculated before averaging;
the absolute value of an averaged coverage deviation is a different metric.
