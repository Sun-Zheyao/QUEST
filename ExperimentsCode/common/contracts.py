"""Prediction schema and interval-quality assertions shared by all stages."""

from __future__ import annotations

import numpy as np
import pandas as pd


LEVELS = (80, 90, 95)


def rearrange_nested_intervals(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply a conservative nesting projection without changing row identity."""
    output = frame.copy()
    lowers = np.column_stack([output[f"L{level}"].to_numpy(float) for level in LEVELS])
    uppers = np.column_stack([output[f"U{level}"].to_numpy(float) for level in LEVELS])

    lowers[:, 1] = np.minimum(lowers[:, 1], lowers[:, 0])
    lowers[:, 2] = np.minimum(lowers[:, 2], lowers[:, 1])
    uppers[:, 1] = np.maximum(uppers[:, 1], uppers[:, 0])
    uppers[:, 2] = np.maximum(uppers[:, 2], uppers[:, 1])
    for column, level in enumerate(LEVELS):
        output[f"L{level}"] = np.clip(lowers[:, column], 0.0, 1.0)
        output[f"U{level}"] = np.clip(uppers[:, column], 0.0, 1.0)
    return output


def assert_prediction_contract(frame: pd.DataFrame) -> None:
    required = {
        "run_id",
        "dataset_id",
        "family_id",
        "fold",
        "row_id",
        "method",
        "seed",
        "n",
        "k",
        "y",
        "mean_pred",
        *(f"L{level}" for level in LEVELS),
        *(f"U{level}" for level in LEVELS),
    }
    missing = required - set(frame.columns)
    if missing:
        raise AssertionError(f"missing prediction columns: {sorted(missing)}")
    identity = ["run_id", "dataset_id", "fold", "row_id", "method", "seed"]
    if frame.duplicated(identity).any():
        raise AssertionError("duplicated prediction identity")
    if not np.allclose(frame["y"], frame["k"] / frame["n"], rtol=0, atol=1e-12):
        raise AssertionError("prediction artifact y != k/n")
    mean = frame["mean_pred"].to_numpy(float)
    if np.any(~np.isfinite(mean)) or np.any((mean < 0) | (mean > 1)):
        raise AssertionError("invalid mean prediction")
    previous_lower = previous_upper = None
    for level in LEVELS:
        lower = frame[f"L{level}"].to_numpy(float)
        upper = frame[f"U{level}"].to_numpy(float)
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
            raise AssertionError(f"non-finite {level}% interval")
        if np.any(lower < 0) or np.any(upper > 1) or np.any(lower > upper):
            raise AssertionError(f"invalid {level}% interval")
        if previous_lower is not None:
            if np.any(lower > previous_lower) or np.any(upper < previous_upper):
                raise AssertionError("80/90/95 intervals are not nested")
        previous_lower, previous_upper = lower, upper

