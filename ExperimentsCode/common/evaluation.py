"""Frozen fold-level artifact assembly and QUEST metric computation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .contracts import LEVELS, assert_prediction_contract
from .modeling import PredictionBundle, validate_counts


def interval_score(
    y: np.ndarray, lower: np.ndarray, upper: np.ndarray, alpha: float
) -> np.ndarray:
    return (
        upper
        - lower
        + (2 / alpha) * (lower - y) * (y < lower)
        + (2 / alpha) * (y - upper) * (y > upper)
    )


def prediction_artifact(
    *,
    test: pd.DataFrame,
    prediction: PredictionBundle,
    run_id: str,
    dataset_id: str,
    family_id: str,
    fold: int,
    method: str,
    seed: int,
) -> pd.DataFrame:
    values = prediction.to_frame()
    if len(values) != len(test):
        raise AssertionError("prediction/test row count mismatch")
    identity = test[["row_id", "k", "n", "y"]].reset_index(drop=True)
    output = pd.concat([identity, values.reset_index(drop=True)], axis=1)
    output.insert(0, "seed", int(seed))
    output.insert(0, "method", method)
    output.insert(0, "fold", int(fold))
    output.insert(0, "family_id", family_id)
    output.insert(0, "dataset_id", dataset_id)
    output.insert(0, "run_id", run_id)
    assert_prediction_contract(output)
    return output


def fold_metrics(predictions: pd.DataFrame) -> dict[str, Any]:
    assert_prediction_contract(predictions)
    k, n, y = validate_counts(predictions["k"], predictions["n"])
    mean = predictions["mean_pred"].to_numpy(float)
    absolute = np.abs(y - mean)
    metrics: dict[str, Any] = {
        "run_id": str(predictions["run_id"].iloc[0]),
        "dataset_id": str(predictions["dataset_id"].iloc[0]),
        "family_id": str(predictions["family_id"].iloc[0]),
        "fold": int(predictions["fold"].iloc[0]),
        "method": str(predictions["method"].iloc[0]),
        "seed": int(predictions["seed"].iloc[0]),
        "test_rows": int(len(predictions)),
        "MAE": float(np.mean(absolute)),
        "denominator_weighted_MAE": float(np.sum(n * absolute) / np.sum(n)),
        "binomial_CE_per_trial": float(
            -np.sum(k * np.log(np.clip(mean, 1e-12, 1 - 1e-12))
                    + (n - k) * np.log(np.clip(1 - mean, 1e-12, 1 - 1e-12)))
            / np.sum(n)
        ),
    }
    wmlis = 0.0
    for level in LEVELS:
        alpha = 1 - level / 100
        lower = predictions[f"L{level}"].to_numpy(float)
        upper = predictions[f"U{level}"].to_numpy(float)
        covered = (lower <= y) & (y <= upper)
        scores = interval_score(y, lower, upper, alpha)
        metrics[f"coverage_{level}"] = float(np.mean(covered))
        metrics[f"coverage_error_{level}"] = float(abs(np.mean(covered) - level / 100))
        metrics[f"width_{level}"] = float(np.mean(upper - lower))
        metrics[f"IS_{level}"] = float(np.mean(scores))
        wmlis += float(np.mean(scores)) / len(LEVELS)
    metrics["WMLIS"] = wmlis
    return metrics
