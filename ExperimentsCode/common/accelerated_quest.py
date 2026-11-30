"""Execution wrapper for the unique continuous-profile QUEST implementation.

The adaptive DIRECT driver discovers lambda values dynamically.  This wrapper
delegates to the core estimator so every execution path uses one statistical
search and selection implementation.
"""

from __future__ import annotations


def parallel_quest_class(core_module):
    """Return a compatibility subclass using the canonical profile driver."""

    class ParallelQUEST(core_module.QUEST):
        def __init__(
            self,
            config=None,
            *,
            evidence_jobs: int = 1,
            parallel_backend: str = "process",
        ):
            super().__init__(config)
            self.evidence_jobs = max(1, int(evidence_jobs))
            if parallel_backend not in {"process", "thread"}:
                raise ValueError("parallel_backend must be 'process' or 'thread'")
            self.parallel_backend = parallel_backend

        def fit_from_splits(self, *args, **kwargs):
            fitted = super().fit_from_splits(*args, **kwargs)
            self.acceleration_.update(
                {
                    "backend": "continuous-profile-canonical-serial",
                    "requested_evidence_jobs": self.evidence_jobs,
                    "requested_parallel_backend": self.parallel_backend,
                    "dynamic_parallel_submission": False,
                }
            )
            return fitted

    return ParallelQUEST
