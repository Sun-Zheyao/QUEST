# Frozen data

The 30 datasets form ten source families, with three instances per family.
They contain aggregate success/trial counts, not a synthetic replacement
for those observations. `catalog.json` gives the source URLs, feature
lists, years or other source identifiers, and the construction of `k` and `n`.
Source providers retain their data rights and applicable usage terms.

`frozen.zip` contains all 30 frozen instances. The preparation command
automatically extracts only the selected datasets. Each `frozen/Dxx/`
directory contains:

- `data.parquet`: processed covariates, counts, ratios, and grouping keys.
- `split.npz`: compact integer assignments for five frozen outer folds.
- `split.json`: assignment column names, dtypes, and partition categories.
- `gate_report.json`: count and data-quality metadata.

`python scripts/prepare_data.py` losslessly restores the processed data
and full assignment manifests. A subset of row identifiers is encoded
implicitly from stable source keys; the preparation script reconstructs
those identifiers with the same deterministic formula.

The experiment loader checks count validity, unique row identity, data/split
alignment, nonempty fitting partitions, and the frozen leakage rules.
Do not replace these assignments with a new random split when comparing
against `reference_results/`.
