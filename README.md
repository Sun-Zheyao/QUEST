# QUEST

**Predictive uncertainty for observed rates with known trial counts.**

QUEST predicts a future aggregate rate `K/n` from covariates and its known
denominator `n`. It combines two conditional mean estimators with a
beta-binomial count model. Separate data partitions fit the mean components,
estimate concentration, and select predictive intervals.

The method returns a point prediction and nested 80%, 90%, and 95%
prediction intervals on the attainable rate support `{0, 1/n, ..., 1}`.
The intervals concern a future observed rate, rather than a confidence
interval for an unobserved success probability.

## What is included

- The QUEST estimator and its CPU and CUDA evidence implementations.
- The main experiment on 30 datasets with five outer folds.
- Fifteen ablations, each evaluated on the same 30 datasets and five folds,
  with a separate Full reference for each dataset/fold.
- Frozen data, exact fold assignments, source descriptions, and reference
  metrics for these two experiments.

Other models and other experiments are outside this repository.

## Quick start

Use Python 3.10 or 3.11. Linux is recommended for full GPU runs.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r environment/requirements.txt
python -m pip install -e .
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.
For GPU execution, install a CUDA-enabled PyTorch build using the
[official installation selector](https://pytorch.org/get-started/locally/).
Check the driver and CUDA compatibility before choosing the build.
The recorded execution environment is described in
[environment/reference.json](environment/reference.json).

Inspect the supplied results without a GPU or model training:

```bash
python scripts/summarize_results.py main --reference
python scripts/summarize_results.py ablations --reference
```

Prepare all frozen datasets and run the numerical unit tests:

```bash
python scripts/prepare_data.py
python -m unittest discover -s tests -v
```

## Reproduce an experiment

First run one dataset/fold using the full experimental settings:

```bash
python scripts/run_experiment.py main --datasets D30 --folds 0 --backend gpu
python scripts/run_experiment.py ablations --datasets D30 --folds 0 --backend gpu
```

Then run the complete matrices:

```bash
python scripts/run_experiment.py main --backend gpu --jobs 6 --threads-per-job 2
python scripts/run_experiment.py ablations --backend gpu --jobs 6 --threads-per-job 2
python scripts/summarize_results.py main
python scripts/summarize_results.py ablations --inference
```

`--backend cpu` supports machines without CUDA. The supplied reference
metrics were obtained using CUDA evidence fitting. CPU and GPU optimizers
can reach different numerical solutions; use the recorded software and GPU
environment when comparing directly with those metrics.

The reference device has 24 GB GPU memory and 90 GB system memory. Concurrency
controls independent dataset/fold jobs, not statistical settings. Start with
one job on smaller machines and increase only while memory permits. Repeating
a command resumes completed cells. Both experiments write new results under
`Results/`; supplied references are never overwritten.

## How QUEST fits a predictive distribution

1. **Mean estimation (`DM`).** A count-weighted cross-entropy model estimates
   one mean. A second model estimates an empirical logit using square-root
   denominator weights. Their convex mixture is indexed by `lambda`.
2. **Concentration estimation (`DE`).** For each requested mixture,
   penalized beta-binomial likelihood estimates a positive conditional
   concentration using spline and categorical features.
3. **Interval selection (`DC`).** Continuous profile optimization selects
   the mixture and a concentration temperature using the average interval
   score at three confidence levels, subject to empirical coverage
   constraints. Structural endpoints are included explicitly.
4. **Prediction.** Exact count quantiles are divided by the new denominator.
   Held-out `TEST` observations are used only for evaluation.

The outer and inner DIRECT budgets are 12 and 9. These are optimizer
budgets, not a fixed parameter grid or a proof of global optimality.
Coverage constraints are empirical selection criteria; they are not
distribution-free guarantees for future observations.

## Repository map

| Location | Purpose |
| --- | --- |
| `src/quest/` | Estimator, configuration, distribution and metric formulas |
| `ExperimentsCode/common/` | CUDA backends, exact quantiles, data access, ablation mechanisms |
| `scripts/` | Data preparation, execution, aggregation and result comparison |
| `notebooks/` | Interactive estimator and experiment examples |
| `data/` | Source catalog and losslessly encoded frozen data and splits |
| `reference_results/` | Main and ablation metrics indexed by dataset, fold and condition |
| `environment/` | Recorded hardware, software and dependency versions |
| `docs/` | [Method](docs/method.md), [protocol](docs/protocol.md), [metrics](docs/metrics.md), [reproduction](docs/reproduction.md) |
| `tests/` | Count validation, quantiles, interval scoring and result-matrix checks |

See [data/README.md](data/README.md) for dataset sources and
[reference_results/README.md](reference_results/README.md) for the
correspondence between supplied results and reproduction commands.
