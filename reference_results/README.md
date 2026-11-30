# Reference results

These files contain results only for QUEST and its fifteen ablations.
They contain no comparisons with other models.

| File | Records | Reproduction command |
| --- | ---: | --- |
| `main_fold_metrics.json` | 150 | `python scripts/run_experiment.py main` |
| `ablation_fold_metrics.json` | 2400 | `python scripts/run_experiment.py ablations` |

The second file contains 2250 ablation records (`A01` through `A15`) and
150 independent `FULL` records. The separate main QUEST and ablation Full
runs have their own reference values and must not be substituted for one
another. Every record is identified by `dataset_id`, `fold`, and
`condition_id`; `family_id` identifies its source family.

`WMLIS` averages interval scores at 80%, 90%, and 95%, with equal weights
across confidence levels and equal weights across observations within a
test partition. Trial counts weight `denominator_weighted_MAE`, not WMLIS.
The aggregate table first averages the three datasets in each source
family, then the ten families, separately within each outer fold. Its
standard deviation is across the resulting five fold-level macro scores.
See [metric definitions](../docs/metrics.md).

Inspect references with `python scripts/summarize_results.py main --reference`
or `python scripts/summarize_results.py ablations --reference`.
Full per-observation predictions and console logs are not included;
the reproduction commands generate them in `Results/`.
