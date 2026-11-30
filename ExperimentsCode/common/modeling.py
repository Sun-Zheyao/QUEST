"""QUEST experiment adapter and shared prediction records."""
from __future__ import annotations
from dataclasses import dataclass
import os
import sys
import threading
import time
from typing import Any
import numpy as np
import pandas as pd
import psutil
from .contracts import LEVELS, rearrange_nested_intervals

def validate_counts(k: Any, n: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k_array = np.asarray(k, dtype=float).reshape(-1)
    n_array = np.asarray(n, dtype=float).reshape(-1)
    if len(k_array) != len(n_array):
        raise ValueError("k/n length mismatch")
    if np.any(~np.isfinite(k_array)) or np.any(~np.isfinite(n_array)):
        raise ValueError("non-finite k/n")
    if np.any(n_array <= 0) or np.any(k_array < 0) or np.any(k_array > n_array):
        raise ValueError("invalid count pair")
    if not np.allclose(k_array, np.rint(k_array)) or not np.allclose(n_array, np.rint(n_array)):
        raise ValueError("QUEST requires integer counts")
    k_int = np.rint(k_array).astype(np.int64)
    n_int = np.rint(n_array).astype(np.int64)
    return k_int, n_int, k_int / n_int


@dataclass
class PredictionBundle:
    mean: np.ndarray
    intervals: dict[int, tuple[np.ndarray, np.ndarray]]
    diagnostics: dict[str, Any]

    def to_frame(self) -> pd.DataFrame:
        frame = pd.DataFrame({"mean_pred": np.clip(self.mean, 0.0, 1.0)})
        for level in LEVELS:
            lower, upper = self.intervals[level]
            frame[f"L{level}"] = np.clip(lower, 0.0, 1.0)
            frame[f"U{level}"] = np.clip(upper, 0.0, 1.0)
        return rearrange_nested_intervals(frame)


class ResourceMonitor:
    """Poll process RSS and CUDA allocation while one adapter runs."""

    def __init__(self, interval_sec: float = 0.10):
        self.interval_sec = interval_sec
        self.process = psutil.Process()
        self.peak_rss = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                rss = self.process.memory_info().rss
                for child in self.process.children(recursive=True):
                    rss += child.memory_info().rss
                self.peak_rss = max(self.peak_rss, rss)
            except (psutil.Error, OSError):
                pass
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "ResourceMonitor":
        self.started = time.perf_counter()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self.wall_sec = time.perf_counter() - self.started
        self.peak_vram = 0
        try:
            import torch

            if torch.cuda.is_available():
                self.peak_vram = int(torch.cuda.max_memory_allocated())
        except Exception:
            pass

    def report(self) -> dict[str, float]:
        return {
            "wall_sec": float(self.wall_sec),
            "peak_ram_mb": self.peak_rss / (1024**2),
            "peak_vram_mb": self.peak_vram / (1024**2),
        }


class QUESTAdapter:
    """Bridge from the canonical QUEST estimator to the experiment contract."""

    def __init__(self, random_state: int = 20260809, preflight: bool = False):
        self.random_state = random_state
        self.preflight = preflight

    @staticmethod
    def _implementation():
        from .project import find_project_root

        source = (
            find_project_root() / "src"
        )
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        from quest.core_e4 import QUEST, QUESTConfig

        return QUEST, QUESTConfig

    def fit(
        self,
        X_DM: pd.DataFrame,
        k_DM: Any,
        n_DM: Any,
        X_DE: pd.DataFrame,
        k_DE: Any,
        n_DE: Any,
        X_DC: pd.DataFrame,
        k_DC: Any,
        n_DC: Any,
    ) -> "QUESTAdapter":
        QUEST, QUESTConfig = self._implementation()
        configuration = QUESTConfig()
        configuration.mean_a_params["random_state"] = self.random_state
        configuration.mean_b_params["random_state"] = self.random_state + 1


        if "QUEST_PROFILE_OUTER_MAXFUN" in os.environ:
            configuration.profile_outer_maxfun = int(
                os.environ["QUEST_PROFILE_OUTER_MAXFUN"]
            )
        if "QUEST_PROFILE_INNER_MAXFUN" in os.environ:
            configuration.profile_inner_maxfun = int(
                os.environ["QUEST_PROFILE_INNER_MAXFUN"]
            )
        configuration.__post_init__()
        if self.preflight:
            configuration.mean_a_params["n_estimators"] = 60
            configuration.mean_b_params["n_estimators"] = 60
            configuration.profile_outer_maxfun = min(
                configuration.profile_outer_maxfun, 5
            )
            configuration.profile_inner_maxfun = min(
                configuration.profile_inner_maxfun, 4
            )
            configuration.evidence_n_knots = 3
            configuration.evidence_maxiter = 40
        evidence_jobs = max(1, int(os.environ.get("QUEST_EVIDENCE_JOBS", "1")))
        quest_backend = os.environ.get("QUEST_BACKEND", "cpu").lower()
        if quest_backend == "gpu":
            from .gpu_main import gpu_quest_class

            estimator_class = gpu_quest_class(sys.modules[QUEST.__module__])
            estimator = estimator_class(configuration)
        elif evidence_jobs > 1:
            from .accelerated_quest import parallel_quest_class

            estimator_class = parallel_quest_class(sys.modules[QUEST.__module__])
            estimator = estimator_class(
                configuration,
                evidence_jobs=evidence_jobs,
                parallel_backend=os.environ.get(
                    "QUEST_EVIDENCE_BACKEND", "process"
                ),
            )
        else:
            estimator = QUEST(configuration)
        self.model_ = estimator.fit_from_splits(
            X_DM,
            k_DM,
            n_DM,
            X_DE,
            k_DE,
            n_DE,
            X_DC,
            k_DC,
            n_DC,
        )
        return self

    def predict(self, X: pd.DataFrame, n: Any) -> PredictionBundle:
        mean = self.model_.predict_mean(X)
        intervals = {}
        for level in LEVELS:
            alpha = {80: 0.20, 90: 0.10, 95: 0.05}[level]
            intervals[level] = self.model_.predict_interval(X, n, alpha=alpha)
        acceleration = getattr(
            self.model_,
            "acceleration_",
            {"backend": "continuous-profile-serial-exact"},
        )
        return PredictionBundle(
            mean,
            intervals,
            {
                "lambda_star": self.model_.lambda_star_,
                "tau_star": self.model_.tau_star_,
                "v_star": self.model_.v_star_,
                "delta_star": self.model_.delta_star_,
                "selection_mode": self.model_.selection_mode_,
                "acceleration": acceleration,
            },
        )
