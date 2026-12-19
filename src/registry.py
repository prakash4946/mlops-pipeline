"""JSON-file model registry with monotonically increasing versions.

A stand-in for MLflow/Vertex-style registries: each entry records model
name, version, metrics, data/config/model hashes, and artifact path, so any
registered model is traceable to the exact data and config that made it.
"""
from __future__ import annotations

import json
from pathlib import Path


class ModelRegistry:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: list[dict] = (
            json.loads(self.path.read_text()) if self.path.exists() else [])

    def register(self, entry: dict) -> dict:
        same_name = [e for e in self._entries if e["model_name"] == entry["model_name"]]
        entry = {**entry, "version": len(same_name) + 1}
        self._entries.append(entry)
        self.path.write_text(json.dumps(self._entries, indent=2) + "\n")
        return entry

    def list(self, model_name: str | None = None) -> list[dict]:
        return [e for e in self._entries
                if model_name is None or e["model_name"] == model_name]

    def latest(self, model_name: str) -> dict | None:
        entries = self.list(model_name)
        return entries[-1] if entries else None
