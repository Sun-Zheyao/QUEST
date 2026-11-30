"""Auditable full-grid aggregation and paired inference for E5 ablations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from .full_ablation import (
    ABLATIONS,
    DATASETS,
    DIAGNOSTIC_ONLY,
    FOLDS,
    PROTOCOL_VERSION,
    RESULT_NAME,
    SEED,
)
from .project import atomic_json, utc_now


LEVELS = (80, 90, 95)
BOOTSTRAP_REPLICATES = 10_000
ROPE_RELATIVE = 0.01
SUMMARY_METRICS = (
    "WMLIS",
    "Absolute_coverage_error",
    "Mean_interval_width",
    "MAE",
    "denominator_weighted_MAE",
    "binomial_CE_per_trial",
)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def collect_status(root: Path, *, result_name=RESULT_NAME):
    root = Path(root)
    result = root / "Results" / result_name
    records = []
    missing = []
    corrupt = []
    for dataset in DATASETS:
        for fold in FOLDS:
            for variant in ABLATIONS:
                run_id = f"E5_{dataset}_f{fold}_QUEST_{variant}_s{SEED}"
                directory = result / "runs" / run_id
                status_path = directory / "status.json"
                if not status_path.is_file():
                    missing.append(run_id)
                    continue
                try:
                    status = _read_json(status_path)
                except Exception as error:
                    corrupt.append({"run_id": run_id, "error": str(error)})
                    continue
                if status.get("protocol_version") != PROTOCOL_VERSION:
                    corrupt.append(
                        {
                            "run_id": run_id,
                            "error": "protocol_version mismatch",
                        }
                    )
                    continue
                metrics_path = directory / "metrics.json"
                metrics_protocol_match = False
                if metrics_path.is_file():
                    try:
                        metrics_protocol_match = (
                            _read_json(metrics_path).get("protocol_version")
                            == PROTOCOL_VERSION
                        )
                    except Exception:
                        metrics_protocol_match = False
                record = {
                    "run_id": run_id,
                    "dataset_id": dataset,
                    "fold": fold,
                    "condition_id": variant,
                    "status": status.get("status", "UNKNOWN"),
                    "expected_failure": bool(status.get("expected_failure")),
                    "error_type": status.get("error_type"),
                    "error": status.get("error"),
                    "metrics_present": metrics_path.is_file(),
                    "metrics_protocol_match": metrics_protocol_match,
                    "predictions_present": (directory / "predictions.parquet").is_file(),
                    "selection_present": (directory / "selection_table.parquet").is_file(),
                }
                record["artifact_complete"] = (
                    record["status"] == "PASS"
                    and record["metrics_present"]
                    and record["metrics_protocol_match"]
                    and record["predictions_present"]
                    and record["selection_present"]
                ) or record["expected_failure"]
                records.append(record)
    frame = pd.DataFrame(records)

    reference_missing = []
    for dataset in DATASETS:
        for fold in FOLDS:
            run_id = f"E5_{dataset}_f{fold}_QUEST_FULL_EXACT_s{SEED}"
            directory = result / "reference_full" / run_id
            required = [
                directory / "status.json",
                directory / "metrics.json",
                directory / "predictions.parquet",
                directory / "selection_table.parquet",
            ]
            if not all(path.is_file() for path in required):
                reference_missing.append(run_id)
                continue
            reference_status = _read_json(required[0])
            reference_metrics = _read_json(required[1])
            acceleration = (
                (reference_metrics.get("diagnostics") or {}).get("acceleration")
                or {}
            )
            if (
                reference_status.get("status") != "PASS"
                or reference_status.get("protocol_version") != PROTOCOL_VERSION
                or reference_metrics.get("protocol_version") != PROTOCOL_VERSION
                or "continuous-profile" not in str(acceleration.get("backend", ""))
            ):
                reference_missing.append(run_id)

    status_counts = (
        frame.status.value_counts().to_dict() if not frame.empty else {}
    )
    bad_artifacts = (
        frame.loc[~frame.artifact_complete, "run_id"].tolist()
        if not frame.empty
        else []
    )
    audit = {
        "expected_ablation_runs": len(DATASETS) * len(FOLDS) * len(ABLATIONS),
        "observed_statuses": int(len(frame)),
        "status_counts": {str(key): int(value) for key, value in status_counts.items()},
        "missing_count": len(missing),
        "missing_examples": missing[:30],
        "corrupt_count": len(corrupt),
        "corrupt_examples": corrupt[:10],
        "bad_artifact_count": len(bad_artifacts),
        "bad_artifact_examples": bad_artifacts[:30],
        "expected_full_references": len(DATASETS) * len(FOLDS),
        "missing_full_references": len(reference_missing),
        "missing_full_reference_examples": reference_missing[:30],
    }
    audit["complete"] = (
        audit["observed_statuses"] == audit["expected_ablation_runs"]
        and not missing
        and not corrupt
        and not bad_artifacts
        and not reference_missing
    )
    return audit


def _metric_row(payload, *, condition_id, status="PASS", expected_failure=False):
    row = {
        "run_id": payload.get("run_id"),
        "dataset_id": payload.get("dataset_id"),
        "family_id": payload.get("family_id"),
        "fold": payload.get("fold"),
        "condition_id": condition_id,
        "status": status,
        "expected_failure": expected_failure,
        "description": (
            "Continuous-profile Full QUEST reference"
            if condition_id == "FULL"
            else ABLATIONS[condition_id]
        ),
        "diagnostic_only": condition_id in DIAGNOSTIC_ONLY,
    }
    for key in (
        "WMLIS",
        "MAE",
        "denominator_weighted_MAE",
        "binomial_CE_per_trial",
        "test_rows",
    ):
        row[key] = payload.get(key)
    for level in LEVELS:
        for prefix in ("coverage", "coverage_error", "width", "IS"):
            row[f"{prefix}_{level}"] = payload.get(f"{prefix}_{level}")
    row["Absolute_coverage_error"] = (
        float(np.mean([row[f"coverage_error_{level}"] for level in LEVELS]))
        if row["WMLIS"] is not None
        else np.nan
    )
    row["Mean_interval_width"] = (
        float(np.mean([row[f"width_{level}"] for level in LEVELS]))
        if row["WMLIS"] is not None
        else np.nan
    )
    diagnostics = payload.get("diagnostics") or {}
    acceleration = diagnostics.get("acceleration") or {}
    resources = payload.get("resources") or {}
    row.update(
        {
            "lambda_star": diagnostics.get("lambda_star"),
            "v_star": diagnostics.get("v_star"),
            "delta_star": diagnostics.get("delta_star"),
            "tau_star": diagnostics.get("tau_star"),
            "selection_mode": diagnostics.get("selection_mode"),
            "interval_mechanism": diagnostics.get("interval_mechanism")
            or acceleration.get("quantile_backend"),
            "backend": acceleration.get("backend"),
            "wall_sec": resources.get("wall_sec"),
            "peak_ram_mb": resources.get("peak_ram_mb"),
            "peak_vram_mb": resources.get("peak_vram_mb"),
            "shared_fit_source": payload.get("shared_fit_source"),
            "profile_K_lambda": (diagnostics.get("profile") or {}).get(
                "K_lambda"
            ),
            "profile_K_pair": (diagnostics.get("profile") or {}).get(
                "K_pair"
            ),
            "protocol_version": payload.get("protocol_version"),
        }
    )
    return row


def collect_metrics(root: Path, *, result_name=RESULT_NAME):
    root = Path(root)
    result = root / "Results" / result_name
    rows = []
    statuses = []
    for directory in sorted((result / "runs").glob("E5_*_QUEST_A*_s*")):
        status_path = directory / "status.json"
        if not status_path.is_file():
            continue
        status = _read_json(status_path)
        if status.get("protocol_version") != PROTOCOL_VERSION:
            continue
        request = status.get("request") or {}
        variant = request.get("condition_id")
        if variant not in ABLATIONS:
            continue
        statuses.append(
            {
                "run_id": directory.name,
                "dataset_id": request.get("dataset_id"),
                "fold": request.get("fold"),
                "condition_id": variant,
                "status": status.get("status"),
                "expected_failure": bool(status.get("expected_failure")),
                "error_type": status.get("error_type"),
                "error": status.get("error"),
            }
        )
        metrics_path = directory / "metrics.json"
        if status.get("status") == "PASS" and metrics_path.is_file():
            payload = _read_json(metrics_path)
            if payload.get("protocol_version") == PROTOCOL_VERSION:
                rows.append(_metric_row(payload, condition_id=variant))

    for directory in sorted((result / "reference_full").glob("E5_*_FULL_EXACT_s*")):
        metrics_path = directory / "metrics.json"
        status_path = directory / "status.json"
        if metrics_path.is_file() and status_path.is_file():
            status = _read_json(status_path)
            payload = _read_json(metrics_path)
            if (
                status.get("status") == "PASS"
                and status.get("protocol_version") == PROTOCOL_VERSION
                and payload.get("protocol_version") == PROTOCOL_VERSION
            ):
                rows.append(_metric_row(payload, condition_id="FULL"))

    return pd.DataFrame(rows), pd.DataFrame(statuses)


def _holm(pvalues):
    values = pd.Series(pvalues, dtype=float)
    ordered = values.sort_values()
    adjusted = pd.Series(index=ordered.index, dtype=float)
    running = 0.0
    count = len(ordered)
    for rank, (index, value) in enumerate(ordered.items()):
        running = max(running, min(1.0, (count - rank) * float(value)))
        adjusted.loc[index] = running
    return adjusted.reindex(values.index)


def _hierarchical_bootstrap(pair, *, replicates, seed):
    rng = np.random.default_rng(seed)
    family_map = {
        family: {
            dataset: group.delta.to_numpy(float)
            for dataset, group in family_frame.groupby("dataset_id")
        }
        for family, family_frame in pair.groupby("family_id")
    }
    families = sorted(family_map)
    output = np.empty(replicates, dtype=float)
    for index in range(replicates):
        sampled_families = rng.choice(families, size=len(families), replace=True)
        family_values = []
        for family in sampled_families:
            datasets = sorted(family_map[family])
            sampled_datasets = rng.choice(datasets, size=len(datasets), replace=True)
            dataset_values = []
            for dataset in sampled_datasets:
                folds = family_map[family][dataset]
                dataset_values.append(float(rng.choice(folds, len(folds), replace=True).mean()))
            family_values.append(float(np.mean(dataset_values)))
        output[index] = float(np.mean(family_values))
    return output


def _walsh_hodges_lehmann(values):
    values = np.asarray(values, dtype=float)
    walsh = [
        (values[i] + values[j]) / 2.0
        for i in range(len(values))
        for j in range(i, len(values))
    ]
    return float(np.median(walsh))


def paired_inference(metrics, *, replicates=BOOTSTRAP_REPLICATES, seed=SEED):
    reference = metrics[metrics.condition_id.eq("FULL")][
        ["family_id", "dataset_id", "fold", "WMLIS"]
    ].rename(columns={"WMLIS": "WMLIS_full"})
    records = []
    for offset, variant in enumerate(ABLATIONS):
        ablation = metrics[metrics.condition_id.eq(variant)][
            ["family_id", "dataset_id", "fold", "WMLIS"]
        ].rename(columns={"WMLIS": "WMLIS_ablation"})
        pair = reference.merge(
            ablation, on=["family_id", "dataset_id", "fold"], how="inner"
        )
        pair["delta"] = pair.WMLIS_ablation - pair.WMLIS_full
        pair["relative_delta"] = pair.delta / pair.WMLIS_full.replace(0, np.nan)
        family = pair.groupby("family_id", as_index=False).delta.mean()
        values = family.delta.to_numpy(float)
        if len(values) >= 2 and np.any(values != 0):
            test = wilcoxon(values, alternative="two-sided", zero_method="wilcox")
            statistic, p_raw = float(test.statistic), float(test.pvalue)
            nonzero = values[values != 0]
            ranks = rankdata(np.abs(nonzero))
            rank_biserial = float(
                (ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum())
                / ranks.sum()
            )
        else:
            statistic, p_raw, rank_biserial = 0.0, 1.0, 0.0
        bootstrap = (
            _hierarchical_bootstrap(
                pair, replicates=replicates, seed=seed + offset
            )
            if len(pair)
            else np.array([np.nan])
        )
        dataset = pair.groupby("dataset_id", as_index=False).agg(
            delta=("delta", "mean"), WMLIS_full=("WMLIS_full", "mean")
        )
        dataset["relative_delta"] = dataset.delta / dataset.WMLIS_full.replace(0, np.nan)
        records.append(
            {
                "condition_id": variant,
                "paired_fold_cells": int(len(pair)),
                "paired_datasets": int(pair.dataset_id.nunique()),
                "paired_families": int(len(values)),
                "delta_WMLIS_ablation_minus_full": float(pair.delta.mean()) if len(pair) else np.nan,
                "relative_delta_WMLIS": float(pair.relative_delta.mean()) if len(pair) else np.nan,
                "family_macro_delta_WMLIS": float(values.mean()) if len(values) else np.nan,
                "ci95_lower": float(np.nanquantile(bootstrap, .025)),
                "ci95_upper": float(np.nanquantile(bootstrap, .975)),
                "wilcoxon_statistic": statistic,
                "p_raw": p_raw,
                "rank_biserial": rank_biserial,
                "hodges_lehmann_shift": _walsh_hodges_lehmann(values) if len(values) else np.nan,
                "full_wins": int((dataset.relative_delta > ROPE_RELATIVE).sum()),
                "ties": int((dataset.relative_delta.abs() <= ROPE_RELATIVE).sum()),
                "ablation_wins": int((dataset.relative_delta < -ROPE_RELATIVE).sum()),
            }
        )
    output = pd.DataFrame(records)
    output["p_holm_15"] = _holm(output.p_raw)
    return output


def _summary(metrics, statuses, inference):
    conditions = ["FULL", *ABLATIONS]
    fold_family = (
        metrics.groupby(["condition_id", "fold", "family_id"], as_index=False)[
            list(SUMMARY_METRICS)
        ].mean()
    )
    fold_macro = (
        fold_family.groupby(["condition_id", "fold"], as_index=False)[
            list(SUMMARY_METRICS)
        ].mean()
    )
    rows = []
    for condition in conditions:
        frame = fold_macro[fold_macro.condition_id.eq(condition)]
        if condition == "FULL":
            counts = {"PASS": len(DATASETS) * len(FOLDS)}
            expected_failures = 0
        else:
            sub = statuses[statuses.condition_id.eq(condition)]
            counts = sub.status.value_counts().to_dict()
            expected_failures = int(sub.expected_failure.fillna(False).sum())
        record = {
            "Condition_ID": condition,
            "Description": (
                "Continuous-profile Full QUEST reference"
                if condition == "FULL"
                else ABLATIONS[condition]
            ),
            "Diagnostic_only": condition in DIAGNOSTIC_ONLY,
            "PASS": int(counts.get("PASS", 0)),
            "FAIL": int(counts.get("FAIL", 0)),
            "Expected_failures": expected_failures,
            "Completion_rate": float(counts.get("PASS", 0) / (len(DATASETS) * len(FOLDS))),
        }
        for metric in SUMMARY_METRICS:
            record[f"{metric}_mean"] = float(frame[metric].mean()) if len(frame) else np.nan
            record[f"{metric}_SD"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else np.nan
            record[f"{metric}_mean_SD_down"] = (
                f"{record[f'{metric}_mean']:.4f} ± {record[f'{metric}_SD']:.4f}"
                if len(frame) > 1
                else "NA"
            )
        rows.append(record)
    output = pd.DataFrame(rows)
    return output.merge(
        inference.rename(columns={"condition_id": "Condition_ID"}),
        on="Condition_ID",
        how="left",
    )


def build_analysis(root: Path, *, result_name=RESULT_NAME):
    root = Path(root)
    result = root / "Results" / result_name
    table = root / "Table"
    table.mkdir(parents=True, exist_ok=True)
    audit = collect_status(root, result_name=result_name)
    metrics, statuses = collect_metrics(root, result_name=result_name)
    if metrics.empty:
        raise RuntimeError("no PASS metrics are available")
    metrics.to_parquet(result / "En_E5_fold_metrics.parquet", index=False)
    statuses.to_parquet(result / "En_E5_run_status.parquet", index=False)
    metrics.to_csv(
        result / "En_E5_dataset_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )


    full_rows = metrics[metrics.condition_id.eq("FULL")].copy()
    variant_rows = statuses.merge(
        metrics.drop(columns=["status", "expected_failure"], errors="ignore"),
        on=["run_id", "dataset_id", "fold", "condition_id"],
        how="left",
    )
    dataset_rows = pd.concat([full_rows, variant_rows], ignore_index=True, sort=False)
    condition_order = {value: index for index, value in enumerate(["FULL", *ABLATIONS])}
    dataset_rows["condition_order"] = dataset_rows.condition_id.map(condition_order)
    dataset_rows = dataset_rows.sort_values(
        ["dataset_id", "condition_order", "fold"], kind="mergesort"
    ).drop(columns="condition_order")
    records = dataset_rows.to_dict("records")
    for record in records:
        for key, value in tuple(record.items()):
            if isinstance(value, (float, np.floating)):
                if np.isnan(value):
                    record[key] = None
                elif np.isposinf(value):
                    record[key] = "Infinity"
                elif np.isneginf(value):
                    record[key] = "-Infinity"
    (result / "En_E5_dataset_fold_metrics.json").write_text(
        json.dumps(
            records,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    inference = paired_inference(metrics)
    inference.to_csv(
        result / "En_E5_full_ablation_inference.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = _summary(metrics, statuses, inference)
    main_csv = table / "总消融结果.csv"
    summary.to_csv(main_csv, index=False, encoding="utf-8-sig")
    payload = {
        "generated_utc": utc_now(),
        "result_name": result_name,
        "protocol_version": PROTOCOL_VERSION,
        "audit": audit,
        "outputs": {
            "main_csv": str(main_csv),
            "dataset_fold_source": str(result / "En_E5_dataset_fold_metrics.csv"),
            "dataset_fold_json": str(result / "En_E5_dataset_fold_metrics.json"),
            "inference": str(result / "En_E5_full_ablation_inference.csv"),
        },
    }
    atomic_json(result / "En_E5_analysis_summary.json", payload)
    return payload
