"""Pipeline configuration: one dataclass, loadable from JSON, hashable."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    model_name: str = "churn-logistic"
    seed: int = 42
    n_samples: int = 2000
    n_features: int = 8
    test_fraction: float = 0.25
    learning_rate: float = 0.1
    epochs: int = 300
    l2: float = 0.001
    # Quality gates: a run that misses these is NOT registered.
    min_accuracy: float = 0.75
    min_auc: float = 0.80
    max_log_loss: float = 0.60

    # model_name becomes an artifact filename, so it must never contain
    # path separators, traversal, or a leading dot/dash.
    _MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

    def __post_init__(self) -> None:
        if (not isinstance(self.model_name, str)
                or len(self.model_name) > 128
                or ".." in self.model_name
                or not self._MODEL_NAME_RE.fullmatch(self.model_name)):
            raise ValueError(
                "model_name must match ^[A-Za-z0-9][A-Za-z0-9._-]*$, "
                "be <=128 chars, and contain no '..'")

        def _int(name: str, lo: int, hi: int) -> None:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                raise ValueError(f"{name} must be an int in [{lo}, {hi}], got {v!r}")

        def _float(name: str, lo: float, hi: float,
                   lo_open: bool = False, hi_open: bool = False) -> None:
            v = getattr(self, name)
            ok = (not isinstance(v, bool) and isinstance(v, (int, float))
                  and math.isfinite(v)
                  and (v > lo if lo_open else v >= lo)
                  and (v < hi if hi_open else v <= hi))
            if not ok:
                raise ValueError(f"{name} out of bounds, got {v!r}")

        _int("seed", 0, 2**31 - 1)
        _int("n_samples", 20, 200_000)
        _int("n_features", 2, 256)
        _int("epochs", 1, 10_000)
        if self.n_samples * self.n_features > 20_000_000:
            raise ValueError("n_samples * n_features exceeds 20,000,000 cell cap")
        _float("test_fraction", 0.0, 0.9, lo_open=True, hi_open=True)
        _float("learning_rate", 0.0, 10.0, lo_open=True)
        _float("l2", 0.0, 10.0)
        _float("min_accuracy", 0.0, 1.0)
        _float("min_auc", 0.0, 1.0)
        _float("max_log_loss", 0.0, 100.0)

    @classmethod
    def from_json(cls, path: str | Path) -> "PipelineConfig":
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError("config JSON must be an object")
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(canonical).hexdigest()[:16]
