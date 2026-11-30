"""Frozen QUEST dataset and split-manifest access with leakage assertions."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .project import sha256_file


NON_FEATURE_COLUMNS = {
    "row_id",
    "k",
    "n",
    "y",
    "group_key",
    "time_key",
    "dataset_id",
    "family_id",
    "fold",
    "partition",
}
MAX_CATEGORICAL_CARDINALITY_RATIO = 0.25


@dataclass(frozen=True)
class DatasetBundle:
    dataset_id: str
    family_id: str
    data: pd.DataFrame
    manifest: pd.DataFrame
    gate: dict
    feature_columns: tuple[str, ...]
    excluded_feature_columns: tuple[str, ...]
    data_path: Path
    manifest_path: Path


def _validate_count_ratio(frame: pd.DataFrame) -> None:
    required = {"row_id", "k", "n", "y", "group_key", "time_key"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing required dataset columns: {sorted(missing)}")
    k = frame["k"].to_numpy()
    n = frame["n"].to_numpy()
    y = frame["y"].to_numpy(float)
    if frame["row_id"].duplicated().any():
        raise AssertionError("row_id is not unique")
    if not np.all(np.isfinite(k)) or not np.all(np.isfinite(n)):
        raise AssertionError("k/n contain non-finite values")
    if not np.allclose(k, np.rint(k)) or not np.allclose(n, np.rint(n)):
        raise AssertionError("QUEST requires integer k/n")
    if np.any(n <= 0) or np.any(k < 0) or np.any(k > n):
        raise AssertionError("invalid count pair")
    if not np.allclose(y, k / n, rtol=0.0, atol=1e-12):
        raise AssertionError("stored y is not exactly reconstructible from k/n")


def load_dataset(processed_root: str | Path, dataset_id: str) -> DatasetBundle:
    dataset_id = dataset_id.upper()
    directory = Path(processed_root) / dataset_id
    data_path = directory / "data.parquet"
    manifest_path = directory / "split_manifest.parquet"
    gate_path = directory / "gate_report.json"
    for path in (data_path, manifest_path, gate_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    data = pd.read_parquet(data_path)
    manifest = pd.read_parquet(manifest_path)
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    if gate.get("status") != "PASS":
        raise AssertionError(f"{dataset_id} gate is not PASS")
    _validate_count_ratio(data)
    if set(manifest["row_id"]) != set(data["row_id"]):
        raise AssertionError(f"{dataset_id} manifest/data row_id mismatch")
    families = manifest["family_id"].dropna().astype(str).unique()
    if len(families) != 1:
        raise AssertionError(f"{dataset_id} does not map to exactly one family")
    expected_rows = len(data) * int(manifest["fold"].nunique())
    if len(manifest) != expected_rows:
        raise AssertionError(f"{dataset_id} manifest is not one record per row/fold")
    candidates = [c for c in data.columns if c not in NON_FEATURE_COLUMNS]
    excluded_feature_columns = tuple(
        c
        for c in candidates
        if not pd.api.types.is_numeric_dtype(data[c])
        and data[c].nunique(dropna=True) / max(len(data), 1)
        > MAX_CATEGORICAL_CARDINALITY_RATIO
    )
    feature_columns = tuple(c for c in candidates if c not in excluded_feature_columns)
    if not feature_columns:
        raise AssertionError(f"{dataset_id} has no usable feature columns")
    return DatasetBundle(
        dataset_id=dataset_id,
        family_id=families[0],
        data=data,
        manifest=manifest,
        gate=gate,
        feature_columns=feature_columns,
        excluded_feature_columns=excluded_feature_columns,
        data_path=data_path,
        manifest_path=manifest_path,
    )


def fold_partitions(bundle: DatasetBundle, fold: int) -> dict[str, pd.DataFrame]:
    manifest = bundle.manifest[bundle.manifest["fold"].eq(int(fold))]
    merged = manifest[["row_id", "partition"]].merge(
        bundle.data, on="row_id", how="left", validate="one_to_one"
    )
    output = {
        name: merged[merged["partition"].eq(name)].drop(columns="partition")
        for name in ("DM", "DE", "DC", "TEST")
    }
    if any(frame.empty for frame in output.values()):
        empty = [name for name, frame in output.items() if frame.empty]
        raise AssertionError(f"empty partitions for fold {fold}: {empty}")
    row_sets = {name: set(frame["row_id"]) for name, frame in output.items()}
    names = list(row_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            overlap = row_sets[left] & row_sets[right]
            if overlap:
                raise AssertionError(f"{left}/{right} row leakage: {len(overlap)}")
    test_groups = set(output["TEST"]["group_key"].astype(str))
    train_groups = set(
        pd.concat([output[x] for x in ("DM", "DE", "DC")])["group_key"].astype(str)
    )
    if bundle.family_id not in {"F06", "F07", "F10"} and test_groups & train_groups:
        raise AssertionError("group leakage between outer train and test")
    return output


def feature_frame(
    frame: pd.DataFrame,
    feature_columns: Iterable[str],
    *,
    generic_denominator_feature: bool,
) -> pd.DataFrame:
    features = frame.loc[:, list(feature_columns)].copy()
    if generic_denominator_feature:
        features["log1p_n"] = np.log1p(frame["n"].to_numpy(float))
    return features


def migration_audit(processed_root: str | Path) -> dict:
    records = []
    for index in range(1, 31):
        dataset_id = f"D{index:02d}"
        bundle = load_dataset(processed_root, dataset_id)
        fold_checks = []
        for fold in sorted(bundle.manifest["fold"].unique()):
            parts = fold_partitions(bundle, int(fold))
            fold_checks.append({name: int(len(value)) for name, value in parts.items()})
        records.append(
            {
                "dataset_id": dataset_id,
                "family_id": bundle.family_id,
                "rows": int(len(bundle.data)),
                "columns": int(len(bundle.data.columns)),
                "features": list(bundle.feature_columns),
                "excluded_identifier_like_features": list(bundle.excluded_feature_columns),
                "data_sha256": sha256_file(bundle.data_path),
                "split_sha256": sha256_file(bundle.manifest_path),
                "gate_status": bundle.gate.get("status"),
                "fold_partitions": fold_checks,
            }
        )
    return {
        "status": "PASS",
        "instances": len(records),
        "families": len({record["family_id"] for record in records}),
        "datasets": records,
    }
