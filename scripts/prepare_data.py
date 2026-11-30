"""Expand the losslessly encoded frozen data and five outer folds."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import zipfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ROW_ID_KEYS = {'D01': ['month', 'reporting_carrier', 'origin', 'destination'], 'D03': ['month', 'reporting_carrier', 'origin', 'destination'], 'D04': ['lei', 'state_code', 'county_code', 'derived_loan_product_type', 'loan_purpose', 'loan_type', 'lien_status', 'occupancy_type', 'construction_method', 'manufactured_home_secured_property_type', 'applicant_age', 'derived_sex', 'derived_race', 'derived_ethnicity'], 'D05': ['lei', 'state_code', 'county_code', 'derived_loan_product_type', 'loan_purpose', 'loan_type', 'lien_status', 'occupancy_type', 'construction_method', 'manufactured_home_secured_property_type', 'applicant_age', 'derived_sex', 'derived_race', 'derived_ethnicity'], 'D06': ['lei', 'state_code', 'county_code', 'derived_loan_product_type', 'loan_purpose', 'loan_type', 'lien_status', 'occupancy_type', 'construction_method', 'manufactured_home_secured_property_type', 'applicant_age', 'derived_sex', 'derived_race', 'derived_ethnicity'], 'D07': ['station_id', 'month'], 'D08': ['station_id', 'month'], 'D09': ['station_id', 'month']}

def prepare(dataset_id):
    source = ROOT / "data" / "frozen" / dataset_id
    required = ("data.parquet", "split.npz", "split.json", "gate_report.json")
    if not all((source / name).is_file() for name in required):
        archive = ROOT / "data" / "frozen.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"Missing frozen data: {archive}")
        source.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            for name in required:
                target = source / name
                if not target.is_file():
                    target.write_bytes(bundle.read(f"frozen/{dataset_id}/{name}"))
    destination = ROOT / "Data" / "processed" / dataset_id
    destination.mkdir(parents=True, exist_ok=True)
    data = pd.read_parquet(source / "data.parquet")
    restore_row_id = "row_id" not in data.columns
    if restore_row_id:
        values = data[ROW_ID_KEYS[dataset_id]].astype("string").fillna("<NA>").agg("|".join, axis=1)
        row_ids = values.map(lambda value: hashlib.sha256(f"{dataset_id}|{value}".encode()).hexdigest()[:24])
        data.insert(0, "row_id", row_ids)
    spec = json.loads((source / "split.json").read_text())
    with np.load(source / "split.npz", allow_pickle=False) as encoded:
        rows = encoded["row_index"] if "row_index" in encoded else np.tile(np.arange(len(data)), 5)
        selected = data.iloc[rows].reset_index(drop=True)
        manifest = pd.DataFrame({
            "dataset_id": dataset_id,
            "family_id": spec["family_id"],
            "fold": encoded["fold"].astype(spec["dtypes"]["fold"]),
            "row_id": selected["row_id"],
            "partition": np.asarray(spec["partition_categories"])[encoded["partition"]],
            "group_key": selected["group_key"],
            "time_key": selected["time_key"],
        })
    manifest = manifest.loc[:, spec["columns"]].astype(spec["dtypes"])
    if restore_row_id:
        data.to_parquet(destination / "data.parquet", index=False, compression="zstd")
    else:
        shutil.copyfile(source / "data.parquet", destination / "data.parquet")
    manifest.to_parquet(destination / "split_manifest.parquet", index=False, compression="zstd")
    shutil.copyfile(source / "gate_report.json", destination / "gate_report.json")
    print(f"{dataset_id}: {len(data)} observations, {len(manifest)} split records")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default=",".join(f"D{i:02d}" for i in range(1, 31)))
    for dataset in parser.parse_args().datasets.split(","):
        dataset = dataset.strip().upper()
        if dataset not in {f"D{i:02d}" for i in range(1, 31)}:
            parser.error("datasets must be D01 through D30")
        prepare(dataset)
