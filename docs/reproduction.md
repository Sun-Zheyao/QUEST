# Reproduction

## Environment

The recorded main and ablation runs used Linux x86-64, Python 3.10.20,
an RTX 4090, 12 allocated CPU cores, and 90 GB RAM. PyTorch was
`2.13.0+cu130`, with CUDA runtime 13.0 and NVIDIA driver 580.76.05.
`environment/requirements.txt` records the experiment's direct scientific
dependencies. PyTorch is installed separately because its wheel must
match the operating system and CUDA driver.

For a new environment, create a virtual environment, install those
requirements, install a suitable CUDA PyTorch wheel, and install this
repository with `python -m pip install -e .`. When the exact recorded
wheel is unavailable, record the replacement version when reporting a
rerun. No external model checkpoint, R runtime, account, or API key is
needed by the QUEST and ablation code.

Verify GPU availability with:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## Data

`data/frozen.zip` contains all 30 processed instances and frozen assignments.
Run `python scripts/prepare_data.py` from the repository root. It restores
the selected `data/frozen/Dxx/` files and the `Data/processed/Dxx/`
directories used by the experiment code.
Identifiers, row order, count values, categorical values, and partition
assignments are preserved. `--datasets D30` restores only a selected
instance. Source descriptions are in `data/catalog.json`.

No random split is generated during reproduction. `DM`, `DE`, `DC` and
`TEST` are disjoint within each outer fold. Time-aware assignments can
also contain `FUTURE_UNUSED`; these rows are not added to fitting or testing.
The mean preprocessing is fitted on `DM`; evidence preprocessing is
fitted on `DE`. The seed is `20260809`.

## Run outputs and restart

Main cells are stored under `Results/main/runs/`. Ablation cells are stored
under `Results/E5/_ablation/runs/`, and their separate Full references
under `Results/E5/_ablation/reference_full/`.

A successful cell includes `status.json`, `metrics.json`,
`predictions.parquet`, and `selection_table.parquet`. Log files are in
the experiment's `logs/` directory. Main `status.json` is written last,
after its other artifacts. The ablation group preserves mathematically
identical fitted components while making condition-specific selections.

Re-run the same command to resume. Completed main cells are skipped.
For a partially completed ablation group, its Full fit is reconstructed
and already completed conditions are retained. Do not run overlapping
launchers against the same output directory concurrently.

## Aggregate and compare

```bash
python scripts/summarize_results.py main
python scripts/summarize_results.py ablations
python scripts/compare_results.py main
python scripts/compare_results.py ablations
```

Each comparison joins records by condition, dataset and fold. It reports
missing cells and absolute metric differences. Small floating-point
differences and numerical-optimizer differences can occur across hardware
and package versions. Count intervals can change at a discrete quantile
boundary, so compare both per-cell metrics and the saved selected pairs.

For the complete 2250-condition ablation matrix and 150 Full references,
append `--inference` to the ablation aggregation command. It runs the
registered family-level paired procedure and saves the detailed output.
Partial runs can be summarized, but are identified by their smaller
cell counts and must not be treated as complete-matrix estimates.

## CPU use

Select `--backend cpu`. CUDA-enabled PyTorch is not required. The evidence
optimizer then follows the CPU implementation, so this path is useful
for functional evaluation but is not a substitute for reproducing the
recorded CUDA numerical trajectory.
