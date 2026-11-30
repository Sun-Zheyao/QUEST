"""Continuous-profile A01--A15 ablation experiment.

One dataset/fold group fits the exact Full QUEST reference once and reuses only
mathematically identical fitted components.  Each ablation still receives an
independent run artifact and its own exact DC selection rule.  Sharing never
uses TEST outcomes and therefore changes wall-clock cost, not estimands.
"""

from __future__ import annotations

from copy import copy
from dataclasses import asdict
import json
import os
from pathlib import Path
import time
import traceback
from typing import Any

import pandas as pd

from .data import feature_frame, fold_partitions, load_dataset
from .evaluation import fold_metrics, prediction_artifact
from .extended_runner import ExtendedRunRequest
from .modeling import ResourceMonitor
from .project import ExperimentPaths, atomic_json, utc_now
from .quest_intervals import INTERVAL_BETA_BINOMIAL, select_candidate
from .quest_variants import QuestCondition, QuestVariantAdapter


EXPERIMENT_ID = "E5"
RESULT_NAME = "E5/_ablation"
SEED = 20260809
PROTOCOL_VERSION = "E5-continuous-profile-v1"
DATASETS = tuple(f"D{index:02d}" for index in range(1, 31))
FOLDS = tuple(range(5))
ABLATIONS = {
    "A01": "lambda=1 only",
    "A02": "lambda=0 only",
    "A03": "continuous point-selected lambda",
    "A04": "global kappa",
    "A05": "binomial limit",
    "A06": "normal+clip",
    "A07": "tau=1 fixed (v=0.5)",
    "A08": "single-level 90%",
    "A09": "no coverage constraints",
    "A10": "neutralized denominator (diagnostic)",
    "A11": "Mean-B weight=1",
    "A12": "no 0.5 smoothing",
    "A13": "DE reused as DC (leakage diagnostic)",
    "A14": "no soft fallback",
    "A15": "unbounded kappa",
}
DEDICATED_FITS = {
    "A03",
    "A04",
    "A05",
    "A06",
    "A07",
    "A08",
    "A09",
    "A10",
    "A11",
    "A12",
    "A13",
    "A15",
}
DIAGNOSTIC_ONLY = {"A10", "A13"}


def expected_requests(result_name: str = RESULT_NAME):
    return [
        ExtendedRunRequest(
            experiment_id=EXPERIMENT_ID,
            result_name=result_name,
            dataset_id=dataset,
            fold=fold,
            method="QUEST",
            condition_id=variant,
            parameters={
                "ablation": variant,
                "description": description,
                "protocol_version": PROTOCOL_VERSION,
            },
            seed=SEED,
        )
        for dataset in DATASETS
        for fold in FOLDS
        for variant, description in ABLATIONS.items()
    ]


def _features(frame, columns):
    return feature_frame(frame, columns, generic_denominator_feature=True)


def _fit_adapter(
    condition,
    partitions,
    bundle,
    *,
    seed,
    preflight,
    shared_mean_model=None,
):
    adapter = QuestVariantAdapter(
        QuestCondition(
            condition,
            {
                "ablation": condition,
                "description": ABLATIONS.get(condition, "exact Full reference"),
                "protocol_version": PROTOCOL_VERSION,
            },
        ),
        random_state=seed,
        preflight=preflight,
    )
    with ResourceMonitor() as resources:
        adapter.fit(
            _features(partitions["DM"], bundle.feature_columns),
            partitions["DM"]["k"],
            partitions["DM"]["n"],
            _features(partitions["DE"], bundle.feature_columns),
            partitions["DE"]["k"],
            partitions["DE"]["n"],
            _features(partitions["DC"], bundle.feature_columns),
            partitions["DC"]["k"],
            partitions["DC"]["n"],
            shared_mean_model=shared_mean_model,
        )
    return adapter, resources.report()


def _apply_selected(view, table, *, require_hard=False):
    row, mode = select_candidate(table, require_hard=require_hard)
    view.selection_table_ = table
    view.lambda_star_ = float(row["lambda"])
    view.v_star_ = float(row["v"])
    view.delta_star_ = float(row["delta"])
    view.tau_star_ = float(row["tau"])
    view.selected_row_ = row.to_dict()
    view.selection_mode_ = mode
    view.selected_evidence_model_ = view.evidence_models_[view.lambda_star_]
    return view


def _shared_variant(full_adapter, variant, partitions, bundle):
    """Create a lightweight fitted view for a mathematically shared variant."""
    base = full_adapter.model_
    view = copy(base)
    view.interval_kind = INTERVAL_BETA_BINOMIAL
    view.neutralize_denominator = False
    full_table = base.selection_table_.copy()
    if variant == "A01":
        table = full_table[full_table["lambda"].eq(1.0)].copy()
        _apply_selected(view, table)
        view.mean_components_ = "mean-a-only endpoint projection"
    elif variant == "A02":
        table = full_table[full_table["lambda"].eq(0.0)].copy()
        _apply_selected(view, table)
        view.mean_components_ = "mean-b-only endpoint projection"
    elif variant == "A14":
        _apply_selected(view, full_table, require_hard=True)
        view.selection_mode_ = "hard-only-no-fallback"
    else:
        raise ValueError(f"{variant} requires a dedicated continuous profile")

    view.acceleration_ = dict(getattr(base, "acceleration_", {}))
    if variant in {"A01", "A02"}:
        profile = dict(getattr(base, "profile_counts_", {}))
        profile.update(
            {
                "K_lambda": 1,
                "K_pair": int(len(view.selection_table_)),
                "shared_endpoint_profile": True,
            }
        )
        view.profile_counts_ = profile
        view.acceleration_["profile"] = dict(profile)

    adapter = QuestVariantAdapter(
        QuestCondition(
            variant,
            {"ablation": variant, "description": ABLATIONS[variant]},
        ),
        random_state=SEED,
    )
    adapter.model_ = view
    adapter.training_median_n_ = view.training_median_n_
    return adapter


def _request(dataset, fold, variant, result_name):
    return ExtendedRunRequest(
        experiment_id=EXPERIMENT_ID,
        result_name=result_name,
        dataset_id=dataset,
        fold=fold,
        method="QUEST",
        condition_id=variant,
        parameters={
            "ablation": variant,
            "description": ABLATIONS[variant],
            "protocol_version": PROTOCOL_VERSION,
        },
        seed=SEED,
    )


def _complete_run(directory: Path):
    status = directory / "status.json"
    if not status.is_file():
        return False
    payload = json.loads(status.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL_VERSION:
        return False
    if payload.get("status") == "PASS":
        metrics = directory / "metrics.json"
        predictions = directory / "predictions.parquet"
        selection = directory / "selection_table.parquet"
        if not (metrics.is_file() and predictions.is_file() and selection.is_file()):
            return False
        return (
            json.loads(metrics.read_text(encoding="utf-8")).get(
                "protocol_version"
            )
            == PROTOCOL_VERSION
        )
    return bool(payload.get("expected_failure"))


def _write_prediction_run(
    *,
    paths,
    request,
    adapter,
    test,
    bundle,
    resources,
    shared_fit_source,
    started,
):
    directory = paths.results / "runs" / request.run_id
    directory.mkdir(parents=True, exist_ok=True)
    prediction = adapter.predict(
        _features(test, bundle.feature_columns), test["n"].to_numpy(int)
    )
    artifact = prediction_artifact(
        test=test,
        prediction=prediction,
        run_id=request.run_id,
        dataset_id=bundle.dataset_id,
        family_id=bundle.family_id,
        fold=request.fold,
        method=request.condition_id,
        seed=request.seed,
    )
    artifact["condition_id"] = request.condition_id
    artifact.to_parquet(directory / "predictions.parquet", index=False)
    metrics = fold_metrics(artifact)
    metrics.update(
        {
            "condition_id": request.condition_id,
            "variant_description": ABLATIONS[request.condition_id],
            "diagnostic_only": request.condition_id in DIAGNOSTIC_ONLY,
            "resources": resources,
            "diagnostics": prediction.diagnostics,
            "shared_fit_source": shared_fit_source,
            "protocol_version": PROTOCOL_VERSION,
        }
    )
    atomic_json(directory / "metrics.json", metrics)
    adapter.model_.selection_table_.to_parquet(
        directory / "selection_table.parquet", index=False
    )
    status = {
        "status": "PASS",
        "started_utc": started,
        "finished_utc": utc_now(),
        "request": asdict(request),
        "run_id": request.run_id,
        "shared_fit_source": shared_fit_source,
        "protocol_version": PROTOCOL_VERSION,
        "resources": resources,
    }
    atomic_json(directory / "status.json", status)
    (paths.logs / f"{request.run_id}.log").write_text(
        json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return status


def _write_reference(paths, dataset, fold, adapter, test, bundle, resources):
    run_id = f"E5_{dataset}_f{fold}_QUEST_FULL_EXACT_s{SEED}"
    directory = paths.results / "reference_full" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    prediction = adapter.predict(
        _features(test, bundle.feature_columns), test["n"].to_numpy(int)
    )
    artifact = prediction_artifact(
        test=test,
        prediction=prediction,
        run_id=run_id,
        dataset_id=bundle.dataset_id,
        family_id=bundle.family_id,
        fold=fold,
        method="FULL",
        seed=SEED,
    )
    artifact["condition_id"] = "FULL"
    artifact.to_parquet(directory / "predictions.parquet", index=False)
    metrics = fold_metrics(artifact)
    metrics.update(
        {
            "condition_id": "FULL",
            "variant_description": "Continuous-profile Full QUEST reference",
            "diagnostic_only": False,
            "resources": resources,
            "diagnostics": prediction.diagnostics,
            "protocol_version": PROTOCOL_VERSION,
        }
    )
    atomic_json(directory / "metrics.json", metrics)
    adapter.model_.selection_table_.to_parquet(
        directory / "selection_table.parquet", index=False
    )
    atomic_json(
        directory / "status.json",
        {
            "status": "PASS",
            "run_id": run_id,
            "finished_utc": utc_now(),
            "resources": resources,
            "protocol_version": PROTOCOL_VERSION,
        },
    )


def run_ablation_fold_group(
    dataset: str,
    fold: int,
    *,
    result_name: str = RESULT_NAME,
    seed: int = SEED,
    preflight: bool = False,
    resume: bool = True,
):
    """Run all fifteen ablations for one frozen dataset/fold."""
    if dataset not in DATASETS or fold not in FOLDS:
        raise ValueError("dataset/fold is outside the frozen grid")
    paths = ExperimentPaths.create(EXPERIMENT_ID, result_name).ensure()
    requests = {
        variant: _request(dataset, fold, variant, result_name)
        for variant in ABLATIONS
    }
    if resume and all(
        _complete_run(paths.results / "runs" / request.run_id)
        for request in requests.values()
    ):
        return {"dataset_id": dataset, "fold": fold, "status": "RESUMED"}

    bundle = load_dataset(paths.processed_data, dataset)
    partitions = fold_partitions(bundle, fold)
    test = partitions["TEST"].reset_index(drop=True)
    group_started = utc_now()
    group_clock = time.perf_counter()
    statuses: dict[str, dict[str, Any]] = {}

    try:
        full, full_resources = _fit_adapter(
            "FULL", partitions, bundle, seed=seed, preflight=preflight
        )
        _write_reference(
            paths, dataset, fold, full, test, bundle, full_resources
        )
    except Exception as error:
        trace = traceback.format_exc()
        for variant, request in requests.items():
            directory = paths.results / "runs" / request.run_id
            if resume and _complete_run(directory):
                statuses[variant] = json.loads((directory / "status.json").read_text(encoding="utf-8"))
                continue
            directory.mkdir(parents=True, exist_ok=True)
            status = {
                "status": "FAIL",
                "started_utc": group_started,
                "finished_utc": utc_now(),
                "request": asdict(request),
                "run_id": request.run_id,
                "error_type": type(error).__name__,
                "error": f"shared Full fit failed: {error}",
                "traceback": trace,
                "protocol_version": PROTOCOL_VERSION,
            }
            atomic_json(directory / "status.json", status)
            (paths.logs / f"{request.run_id}.log").write_text(
                trace, encoding="utf-8"
            )
            statuses[variant] = status
        return {
            "dataset_id": dataset,
            "fold": fold,
            "status": "FAIL",
            "statuses": statuses,
        }

    for variant, request in requests.items():
        directory = paths.results / "runs" / request.run_id
        if resume and _complete_run(directory):
            statuses[variant] = json.loads(
                (directory / "status.json").read_text(encoding="utf-8")
            )
            continue
        started = utc_now()
        try:
            if variant in DEDICATED_FITS:
                adapter, resources = _fit_adapter(
                    variant,
                    partitions,
                    bundle,
                    seed=seed,
                    preflight=preflight,
                    shared_mean_model=full.model_,
                )
                source = f"dedicated-{variant}"
            else:
                adapter = _shared_variant(full, variant, partitions, bundle)
                resources = full_resources
                source = "exact-FULL-shared-fit"
            statuses[variant] = _write_prediction_run(
                paths=paths,
                request=request,
                adapter=adapter,
                test=test,
                bundle=bundle,
                resources=resources,
                shared_fit_source=source,
                started=started,
            )
        except Exception as error:
            expected = variant == "A14" and "hard-feasible" in str(error)
            trace = traceback.format_exc()
            status = {
                "status": "FAIL",
                "expected_failure": expected,
                "started_utc": started,
                "finished_utc": utc_now(),
                "request": asdict(request),
                "run_id": request.run_id,
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": trace,
                "protocol_version": PROTOCOL_VERSION,
            }
            directory.mkdir(parents=True, exist_ok=True)
            atomic_json(directory / "status.json", status)
            (paths.logs / f"{request.run_id}.log").write_text(
                trace, encoding="utf-8"
            )
            statuses[variant] = status

    summary = {
        "dataset_id": dataset,
        "family_id": bundle.family_id,
        "fold": fold,
        "status": (
            "COMPLETE"
            if all(
                item.get("status") == "PASS" or item.get("expected_failure")
                for item in statuses.values()
            )
            else "INCOMPLETE"
        ),
        "status_counts": pd.Series(
            [item.get("status") for item in statuses.values()]
        ).value_counts().to_dict(),
        "elapsed_sec": time.perf_counter() - group_clock,
        "generated_utc": utc_now(),
        "backend": os.environ.get("QUEST_BACKEND", "cpu"),
        "protocol_version": PROTOCOL_VERSION,


        "profile_outer_maxfun": 5
        if preflight
        else int(
            os.environ.get(
                "QUEST_ABLATION_PROFILE_OUTER_MAXFUN",
                os.environ.get("QUEST_PROFILE_OUTER_MAXFUN", "12"),
            )
        ),
        "profile_inner_maxfun": 4
        if preflight
        else int(
            os.environ.get(
                "QUEST_ABLATION_PROFILE_INNER_MAXFUN",
                os.environ.get("QUEST_PROFILE_INNER_MAXFUN", "9"),
            )
        ),
    }
    summary_dir = paths.results / "group_summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(
        summary_dir / f"E5_{dataset}_f{fold}_summary.json",
        summary,
    )
    return summary
