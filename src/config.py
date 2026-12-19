"""Pipeline configuration: one dataclass, loadable from JSON, hashable."""
from __future__ import annotations

import hashlib
import json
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

    @classmethod
    def from_json(cls, path: str | Path) -> "PipelineConfig":
        data = json.loads(Path(path).read_text())
        unknown = set(data) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(canonical).hexdigest()[:16]
