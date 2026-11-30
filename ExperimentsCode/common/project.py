"""Cross-platform project paths and atomic artifact helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
from typing import Any


ROOT_MARKERS = ("pyproject.toml", "ExperimentsCode", "data")


def _looks_like_root(path: Path) -> bool:
    return all((path / marker).exists() for marker in ROOT_MARKERS)


def find_project_root(start: str | Path | None = None) -> Path:
    """Resolve the QUEST root on Windows, Linux, or an overridden location."""
    override = os.environ.get("QUEST_PROJECT_ROOT")
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    if start is not None:
        origin = Path(start).expanduser().resolve()
        candidates.extend([origin, *origin.parents])
    candidates.append(Path(__file__).resolve().parents[2])
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if _looks_like_root(candidate):
            return candidate
    raise FileNotFoundError(
        "Cannot locate QUEST project root. Set QUEST_PROJECT_ROOT explicitly."
    )


@dataclass(frozen=True)
class ExperimentPaths:
    root: Path
    experiment_id: str
    result_name: str

    @classmethod
    def create(
        cls,
        experiment_id: str,
        result_name: str,
        start: str | Path | None = None,
    ) -> "ExperimentPaths":
        return cls(find_project_root(start), experiment_id, result_name)

    @property
    def data(self) -> Path:
        return self.root / "Data"

    @property
    def processed_data(self) -> Path:
        return self.data / "processed"

    @property
    def results(self) -> Path:
        return self.root / "Results" / self.result_name

    @property
    def artifacts(self) -> Path:
        return self.root / "Artifacts" / self.experiment_id

    @property
    def checkpoints(self) -> Path:
        return self.root / "Checkpoints" / self.experiment_id

    @property
    def logs(self) -> Path:
        return self.results / "logs"

    def ensure(self) -> "ExperimentPaths":
        for path in (self.results, self.artifacts, self.checkpoints, self.logs):
            path.mkdir(parents=True, exist_ok=True)
        return self


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_json_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: str | Path, payload: Any) -> Path:
    """Write JSON with replace semantics so interrupted runs never look complete."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def runtime_identity() -> dict[str, Any]:
    return {
        "timestamp_utc": utc_now(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "cwd": str(Path.cwd()),
    }
