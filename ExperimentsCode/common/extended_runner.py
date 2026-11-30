"""Identity and configuration of one ablation unit."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ExtendedRunRequest:
    experiment_id: str
    result_name: str
    dataset_id: str
    fold: int
    method: str
    condition_id: str
    parameters: dict[str, Any] | None = None
    seed: int = 20260809
    preflight: bool = False
    generic_denominator_feature: bool = True
    split_ratio: tuple[float, float, float] | None = None

    @property
    def run_id(self) -> str:
        safe = self.condition_id.replace("/", "_").replace(" ", "_")
        return f"{self.experiment_id}_{self.dataset_id}_f{self.fold}_{self.method}_{safe}_s{self.seed}"
