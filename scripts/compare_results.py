"""Compare regenerated and reference metrics using exact experiment identities."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from summarize_results import collect, METRICS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("main", "ablations"))
    parser.add_argument("--atol", type=float, default=1e-7)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--require-match", action="store_true")
    args = parser.parse_args()
    reference = collect(args.experiment, True)
    rerun = collect(args.experiment, False)
    keys = ["condition_id", "dataset_id", "fold"]
    joined = reference.merge(rerun, on=keys, how="outer", suffixes=("_reference", "_rerun"), indicator=True, validate="one_to_one")
    matched = joined.loc[joined._merge.eq("both")].copy()
    report = {"experiment": args.experiment, "reference_cells": len(reference),
              "rerun_cells": len(rerun), "matched_cells": len(matched),
              "missing_cells": int(joined._merge.eq("left_only").sum()),
              "unexpected_cells": int(joined._merge.eq("right_only").sum()),
              "absolute_tolerance": args.atol, "relative_tolerance": args.rtol, "metrics": {}}
    for metric in METRICS:
        left, right = matched[f"{metric}_reference"].to_numpy(float), matched[f"{metric}_rerun"].to_numpy(float)
        differences = np.abs(left - right)
        close = np.isclose(left, right, atol=args.atol, rtol=args.rtol, equal_nan=False)
        report["metrics"][metric] = {"max_absolute_difference": float(differences.max()) if len(differences) else None,
            "mean_absolute_difference": float(differences.mean()) if len(differences) else None,
            "cells_within_tolerance": int(close.sum()), "compared_cells": len(close)}
    destination = ROOT / "Results/summaries"
    destination.mkdir(parents=True, exist_ok=True)
    (destination / f"{args.experiment}_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if args.require_match and (report["missing_cells"] or report["unexpected_cells"] or any(r["cells_within_tolerance"] != len(matched) for r in report["metrics"].values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
