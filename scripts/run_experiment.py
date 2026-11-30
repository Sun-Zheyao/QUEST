"""Run QUEST main cells or complete ablation groups on frozen outer folds."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
SEED = 20260809


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("main", "ablations"))
    parser.add_argument("--datasets", default=",".join(f"D{i:02d}" for i in range(1, 31)))
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--threads-per-job", type=int, default=2)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.datasets = list(dict.fromkeys(x.strip().upper() for x in args.datasets.split(",")))
    try:
        args.folds = list(dict.fromkeys(int(x) for x in args.folds.split(",")))
    except ValueError:
        parser.error("folds must be integers separated by commas")
    if not args.datasets or any(x not in {f"D{i:02d}" for i in range(1, 31)} for x in args.datasets):
        parser.error("datasets must be D01 through D30")
    if not args.folds or any(x not in range(5) for x in args.folds):
        parser.error("folds must be 0 through 4")
    if args.jobs < 1 or args.threads_per_job < 1:
        parser.error("jobs and threads-per-job must be positive")
    return args


def run_main(dataset, fold):
    from ExperimentsCode.common.data import load_dataset, fold_partitions, feature_frame
    from ExperimentsCode.common.evaluation import prediction_artifact, fold_metrics
    from ExperimentsCode.common.modeling import QUESTAdapter, ResourceMonitor
    from ExperimentsCode.common.project import ExperimentPaths, atomic_json, utc_now

    paths = ExperimentPaths.create("main", "main").ensure()
    run_id = f"E4_{dataset}_f{fold}_QUEST_s{SEED}"
    directory = paths.results / "runs" / run_id
    files = ("status.json", "metrics.json", "predictions.parquet", "selection_table.parquet")
    if all((directory / name).is_file() for name in files):
        if json.loads((directory / "status.json").read_text())["status"] == "PASS":
            return {"run_id": run_id, "status": "PASS", "resumed": True}
    bundle = load_dataset(paths.processed_data, dataset)
    parts = fold_partitions(bundle, fold)

    def features(frame):
        return feature_frame(frame, bundle.feature_columns, generic_denominator_feature=True)

    adapter = QUESTAdapter(random_state=SEED)
    started = utc_now()
    with ResourceMonitor() as monitor:
        adapter.fit(*[value for name in ("DM", "DE", "DC") for value in (features(parts[name]), parts[name].k, parts[name].n)])
        prediction = adapter.predict(features(parts["TEST"]), parts["TEST"].n)
    artifact = prediction_artifact(test=parts["TEST"], prediction=prediction,
        run_id=run_id, dataset_id=dataset, family_id=bundle.family_id,
        fold=fold, method="QUEST", seed=SEED)
    metrics = fold_metrics(artifact)
    metrics.update(condition_id="QUEST", diagnostics=prediction.diagnostics, resources=monitor.report())
    directory.mkdir(parents=True, exist_ok=True)
    artifact.to_parquet(directory / "predictions.parquet", index=False)
    adapter.model_.selection_table_.to_parquet(directory / "selection_table.parquet", index=False)
    atomic_json(directory / "metrics.json", metrics)
    status = {"status": "PASS", "run_id": run_id, "started_utc": started,
              "finished_utc": utc_now(), "backend": os.environ["QUEST_BACKEND"],
              "profile_outer_maxfun": 12, "profile_inner_maxfun": 9}
    atomic_json(directory / "status.json", status)
    (paths.logs / f"{run_id}.log").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


def main():
    args = parse_args()
    os.environ.update(QUEST_PROJECT_ROOT=str(ROOT), QUEST_BACKEND=args.backend,
        QUEST_PROFILE_OUTER_MAXFUN="12", QUEST_PROFILE_INNER_MAXFUN="9",
        QUEST_ABLATION_PROFILE_OUTER_MAXFUN="12", QUEST_ABLATION_PROFILE_INNER_MAXFUN="9",
        QUEST_CPU_THREADS_PER_GROUP=str(args.threads_per_job),
        NUMBA_NUM_THREADS=str(args.threads_per_job), OMP_NUM_THREADS=str(args.threads_per_job),
        OPENBLAS_NUM_THREADS=str(args.threads_per_job), MKL_NUM_THREADS=str(args.threads_per_job))
    missing = [x for x in args.datasets if not (ROOT / "Data/processed" / x / "split_manifest.parquet").is_file()]
    if missing:
        raise SystemExit("Prepare data first: python scripts/prepare_data.py --datasets " + ",".join(missing))
    if args.backend == "gpu":
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable. Install a CUDA-enabled PyTorch build or select --backend cpu.")
    if args.worker:
        if len(args.datasets) != 1 or len(args.folds) != 1:
            raise SystemExit("A worker requires exactly one dataset and one fold")
        dataset, fold = args.datasets[0], args.folds[0]
        if args.experiment == "main":
            result = run_main(dataset, fold)
        else:
            from ExperimentsCode.common.full_ablation import run_ablation_fold_group
            result = run_ablation_fold_group(dataset, fold)
        print(json.dumps(result, default=str))
        if result.get("status") not in {"PASS", "COMPLETE", "RESUMED"}:
            raise SystemExit(1)
        return

    logdir = ROOT / "Results" / ("main" if args.experiment == "main" else "E5/_ablation") / "logs"
    logdir.mkdir(parents=True, exist_ok=True)

    def launch(dataset, fold):
        command = [sys.executable, str(Path(__file__).resolve()), args.experiment,
                   "--datasets", dataset, "--folds", str(fold), "--backend", args.backend,
                   "--threads-per-job", str(args.threads_per_job), "--worker"]
        with (logdir / f"{dataset}_f{fold}_console.log").open("w", encoding="utf-8") as log:
            process = subprocess.run(command, cwd=ROOT, env=os.environ.copy(), stdout=log, stderr=subprocess.STDOUT)
        return dataset, fold, process.returncode

    failed = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        pending = [executor.submit(launch, dataset, fold) for dataset in args.datasets for fold in args.folds]
        for future in as_completed(pending):
            dataset, fold, code = future.result()
            print(f"{dataset}/f{fold}: {'complete' if code == 0 else 'failed; see console log'}", flush=True)
            if code != 0:
                failed.append((dataset, fold))
    if failed:
        raise SystemExit(f"{len(failed)} groups failed. Completed groups are retained; rerun the same command to resume.")


if __name__ == "__main__":
    main()
