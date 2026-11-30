"""Summarize supplied references or regenerated QUEST experiment records."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
METRICS = ["WMLIS", "Absolute_coverage_error", "Mean_interval_width", "MAE", "denominator_weighted_MAE"]


def collect(experiment, reference=False):
    if reference:
        filename = "main_fold_metrics.json" if experiment == "main" else "ablation_fold_metrics.json"
        records = json.loads((ROOT / "reference_results" / filename).read_text())
    elif experiment == "main":
        records = [json.loads(p.read_text()) for p in (ROOT / "Results/main/runs").glob("*/metrics.json")
                   if json.loads((p.parent / "status.json").read_text()).get("status") == "PASS"]
    else:
        from ExperimentsCode.common.full_ablation_analysis import collect_metrics
        frame, _ = collect_metrics(ROOT)
        records = frame.to_dict("records")
    if not records:
        raise ValueError("No completed result records were found")
    frame = pd.DataFrame(records)
    if "condition_id" not in frame:
        frame["condition_id"] = "QUEST"
    frame["Absolute_coverage_error"] = frame[[f"coverage_error_{c}" for c in (80, 90, 95)]].mean(axis=1)
    frame["Mean_interval_width"] = frame[[f"width_{c}" for c in (80, 90, 95)]].mean(axis=1)
    if frame.duplicated(["condition_id", "dataset_id", "fold"]).any():
        raise ValueError("Duplicate condition/dataset/fold records")
    return frame


def summarize(frame):
    family_fold = frame.groupby(["condition_id", "family_id", "fold"])[METRICS].mean()
    macro_fold = family_fold.groupby(["condition_id", "fold"]).mean()
    means = macro_fold.groupby("condition_id").mean()
    stds = macro_fold.groupby("condition_id").std(ddof=1)
    output = []
    for condition in means.index:
        selected = frame[frame.condition_id.eq(condition)]
        record = {"condition_id": condition, "completed_cells": len(selected),
                  "datasets": selected.dataset_id.nunique(), "families": selected.family_id.nunique()}
        for metric in METRICS:
            record[metric] = {"mean": float(means.loc[condition, metric]), "sd_across_outer_folds": float(stds.loc[condition, metric])}
        output.append(record)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("main", "ablations"))
    parser.add_argument("--reference", action="store_true", help="Inspect supplied results without fitting any model")
    parser.add_argument("--inference", action="store_true", help="Compute the registered full-ablation family inference for a complete regenerated matrix")
    args = parser.parse_args()
    frame = collect(args.experiment, args.reference)
    result = summarize(frame)
    directory = ROOT / "Results/summaries"
    directory.mkdir(parents=True, exist_ok=True)
    filename = f"{args.experiment}_{'reference' if args.reference else 'rerun'}_summary.json"
    (directory / filename).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(pd.DataFrame([{"condition": r["condition_id"], "cells": r["completed_cells"],
                         "WMLIS": r["WMLIS"]["mean"], "ACE": r["Absolute_coverage_error"]["mean"],
                         "width": r["Mean_interval_width"]["mean"]} for r in result]).to_string(index=False))
    if args.inference:
        if args.experiment != "ablations" or args.reference:
            parser.error("--inference applies to the regenerated complete ablation matrix")
        from ExperimentsCode.common.full_ablation_analysis import build_analysis, collect_status
        audit = collect_status(ROOT)
        if not audit["complete"]:
            raise SystemExit("Complete all 2250 ablations and 150 Full references before full inference")
        print(json.dumps(build_analysis(ROOT), indent=2))


if __name__ == "__main__":
    main()
