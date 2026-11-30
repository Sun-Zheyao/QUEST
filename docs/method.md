# Method

For covariates `x`, a success count `k`, and a known positive integer
denominator `n`, the response is `y = k/n`. The predictive target is the
observed rate of a new aggregate with its known denominator.

## Conditional mean

Two LightGBM learners are fitted on `DM`. The first minimizes binomial
cross-entropy with sample weight `n`. The second minimizes squared error
for `log((k + 0.5)/(n - k + 0.5))` with sample weight `sqrt(n)`.
After applying the logistic link to the second learner, their predictions
are combined as

`mu_lambda(x) = lambda * p_A(x) + (1 - lambda) * p_B(x)`.

The endpoints `lambda = 0` and `lambda = 1` are evaluated explicitly.

## Conditional concentration

The predictive hierarchy is

`theta | x ~ Beta(mu_lambda * kappa_lambda, (1 - mu_lambda) * kappa_lambda)`

`K | theta, x, n ~ Binomial(n, theta)`.

For each evaluated mixture, `DE` fits concentration by penalized
beta-binomial negative log likelihood. Its default form is

`kappa_lambda(x) = 20 + (5000 - 20) * sigmoid(eta_lambda(x))`,

where `eta_lambda` contains an intercept, numeric spline features, and
encoded categorical features. The squared-coefficient penalty excludes
the intercept and has coefficient `0.001`.

## Predictive interval selection

The temperature coordinate is `v = tau/(1 + tau)`. For interior `v`,
the predictive concentration is `kappa_lambda/tau`. The boundary `v = 0`
uses the binomial limit; `v = 1` uses the zero-concentration limiting count
distribution. Both limits are implemented directly.

On `DC`, the inner profile searches `v` at a fixed `lambda`, and the
outer profile searches `lambda`. DIRECT uses the specified 12/9 budgets,
with a length tolerance of `0.001`. The final selection is over the
evaluated pairs. It minimizes mean interval score among pairs satisfying
the empirical coverage conditions at all selected confidence levels.
If none is feasible, the soft criterion adds `1e6` times the sum of
squared positive coverage deficits. Deterministic tie breaking prefers
smaller `lambda`, then smaller `v`.

The intervals are obtained from the beta-binomial count quantiles and
divided by `n`. Their variance before temperature adjustment is

`mu * (1 - mu) * (kappa + n) / (n * (kappa + 1))`.

## Computation

Mean learners use LightGBM. The CUDA backend evaluates the evidence
likelihood in `torch.float64` and fits it using L-BFGS. Integer quantiles
use a beta-binomial probability recurrence and explicit limiting laws.
CPU and GPU backends implement the same predictive family but have
different numerical optimization paths.

The ablation implementation exposes explicit changes to the named
mechanisms. Its Full reference and the main implementation have separate
entry points so that each retains its original computational path.
The full intervention list is in [protocol.md](protocol.md).
