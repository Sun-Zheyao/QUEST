# Experimental protocol

## Data and partition contract

The 30 instances form ten source families, with three instances per family.
The identifiers D01–D30 and F01–F10 are used consistently in code and tables.
`data/catalog.json` identifies source datasets, features and count definitions.
The included frozen partitions define five outer folds. Every observation
has one assignment within each fold. Time-ordered folds also retain
`FUTURE_UNUSED` records for observations outside the allowed training/test
window; these observations must not be added to a fitting partition. Outer TEST is
not used to fit preprocessing, select hyperparameters or choose sensitivity
defaults. Internal training allocation is 50/25/25 by default, subject to
the frozen group/time-aware partition construction.

DM learns the two mean components. DE learns conditional concentration.
DC selects the continuous mean-path coordinate λ and calibrated evidence
coordinate v. The optimizer evaluates the structural endpoints and uses
DIRECT within [0,1] with the formal 12/9 budgets and length tolerance 10⁻³.
v = τ/(1+τ); interior δ = log τ. Concentration bounds are 20 and 5,000,
spline knots 4, spline degree 3, evidence regularization 10⁻³, and soft
coverage-deficit penalty 10⁶. The 80/90/95% interval score weights are uniform.

The source modules expose each stage directly. The main implementation
in `quest.core_e4` and the ablation-enabled implementation in `quest.core_ablation`
have separate entry points to retain their experiment-specific computation
paths. Ablation hooks do not alter the Full mechanism when unset.


## Complete ablation

Each of 30 datasets and five folds receives a Full reference and the
following fifteen conditions. Unchanged fitted components can be shared
within a dataset/fold. The condition-specific selection objective remains
independent and uses no TEST information.

| Condition | Mechanism |
| --- | --- |
| A01 | Mean path restricted to λ=1 |
| A02 | Mean path restricted to λ=0 |
| A03 | Continuous λ selected by point MAE |
| A04 | Global rather than conditional concentration |
| A05 | Binomial limit |
| A06 | Normal approximation with clipped intervals |
| A07 | τ=1, equivalently v=0.5 |
| A08 | Single-level 90% selection |
| A09 | Remove coverage constraints |
| A10 | Replace the predictive denominator by the rounded median of pre-test training denominators (minimum one) in interval selection and prediction; retain actual denominators in features and evidence fitting; diagnostic only |
| A11 | Mean-B weight equal to one |
| A12 | Remove the 0.5 empirical-logit smoothing |
| A13 | Reuse DE as DC; leakage diagnostic only |
| A14 | Remove soft fallback |
| A15 | Unbounded concentration |

A10 and A13 are explicitly diagnostic conditions, not permissible production
models. A14 can in principle have no hard-feasible solution; the supplied
completed experiment has 150 successful A14 cells. That property is not
guaranteed for a different dataset.
