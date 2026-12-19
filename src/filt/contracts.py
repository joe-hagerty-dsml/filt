"""The data contract every repo in the suite speaks.

A ``ScenarioSet`` is an ensemble of equally-likely paths over a common time
index. ``nodal`` emits price scenarios, ``firm`` emits generation scenarios,
and ``arb`` consumes either. Keeping this in one place is what lets the repos
compose without importing each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ScenarioSet:
    """Equally-weighted ensemble of paths.

    Parameters
    ----------
    values:
        Array shaped ``(n_scenarios, n_periods)``.
    index:
        Period labels, length ``n_periods`` (timestamps in UTC by convention).
    unit:
        Physical unit of ``values`` - e.g. ``"USD/MWh"`` or ``"MW"``.
    meta:
        Free-form provenance (model name, ISO, node, vintage).
    """

    values: np.ndarray
    index: np.ndarray
    unit: str
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Coerce rather than demand an ndarray: a list of lists is the obvious
        # thing to pass, and a frozen dataclass cannot normalize it without
        # going around its own __setattr__. Without this the shape checks
        # below fail with AttributeError on `.ndim` instead of saying what
        # was wrong.
        object.__setattr__(self, "values", np.asarray(self.values, dtype=float))
        object.__setattr__(self, "index", np.asarray(self.index))
        if self.values.ndim != 2:
            raise ValueError(
                f"values must be 2-D (n_scenarios, n_periods), got {self.values.shape}"
            )
        if self.values.shape[1] != len(self.index):
            raise ValueError(f"index length {len(self.index)} != n_periods {self.values.shape[1]}")
        if not self.unit:
            raise ValueError("unit is required - downstream optimization depends on it")

    @property
    def n_scenarios(self) -> int:
        return int(self.values.shape[0])

    @property
    def n_periods(self) -> int:
        return int(self.values.shape[1])

    def mean(self) -> np.ndarray:
        return self.values.mean(axis=0)

    def quantile(self, q: float | list[float]) -> np.ndarray:
        return np.quantile(self.values, q, axis=0)

    def deterministic(self) -> np.ndarray:
        """Single path for perfect-foresight / point-forecast workflows."""
        return self.mean() if self.n_scenarios > 1 else self.values[0]

    @classmethod
    def from_path(cls, path: np.ndarray, index: np.ndarray, unit: str, **meta: Any) -> ScenarioSet:
        """Wrap a single deterministic path as a one-scenario set."""
        return cls(np.asarray(path, dtype=float)[None, :], index, unit, meta)
