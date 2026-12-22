"""Staged pipeline: validate -> features -> train -> evaluate -> register.

Each stage returns a report dict; the register stage only runs if the
quality gates pass. ``run_id`` is a hash of (data, config), so identical
inputs reproduce the identical run identity.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .config import PipelineConfig
from .data import generate_dataset, train_test_split, validate_dataset
from .model import LogisticRegression, accuracy, auc, log_loss
from .registry import ModelRegistry


def build_features(X_train, X_test):
    """Standardise with TRAIN statistics only; add squares of first 2 features
    (the synthetic ground truth has a quadratic term in feature 0)."""
    mean, std = X_train.mean(axis=0), X_train.std(axis=0) + 1e-9

    def transform(X):
        Z = (X - mean) / std
        return np.hstack([Z, Z[:, :2] ** 2])

    return transform(X_train), transform(X_test), mean, std


def check_gates(metrics: dict, config: PipelineConfig) -> dict:
    checks = {
        "accuracy": metrics["accuracy"] >= config.min_accuracy,
        "auc": metrics["auc"] >= config.min_auc,
        "log_loss": metrics["log_loss"] <= config.max_log_loss,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "thresholds": {"min_accuracy": config.min_accuracy,
                           "min_auc": config.min_auc,
                           "max_log_loss": config.max_log_loss}}


def run_pipeline(config: PipelineConfig, artifacts_dir: str | Path = "artifacts") -> dict:
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)
    stages: dict[str, dict] = {}

    # 1. validate
    X, y = generate_dataset(config.n_samples, config.n_features, config.seed)
    stages["validate"] = validate_dataset(X, y, config.n_features)

    # 2. features
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, config.test_fraction, config.seed)
    F_train, F_test, mean, std = build_features(X_train, X_test)
    stages["features"] = {"n_train": int(len(F_train)), "n_test": int(len(F_test)),
                          "n_model_features": int(F_train.shape[1]),
                          "note": "standardised with train stats; + squares of features 0-1"}

    # 3. train
    model = LogisticRegression(config.learning_rate, config.epochs, config.l2)
    model.fit(F_train, y_train)
    stages["train"] = {"epochs": config.epochs,
                       "initial_loss": round(model.loss_history[0], 4),
                       "final_loss": round(model.loss_history[-1], 4),
                       "model_hash": model.hash()}

    # 4. evaluate + quality gates
    proba = model.predict_proba(F_test)
    metrics = {"accuracy": round(accuracy(y_test, (proba >= 0.5).astype(int)), 4),
               "auc": round(auc(y_test, proba), 4),
               "log_loss": round(log_loss(y_test, proba), 4)}
    gates = check_gates(metrics, config)
    stages["evaluate"] = {"metrics": metrics, "quality_gates": gates}

    run_id = hashlib.sha256(
        f"{stages['validate']['data_hash']}:{config.hash()}".encode()
    ).hexdigest()[:16]

    # 5. register (only if gates pass)
    registry_entry = None
    if gates["passed"]:
        registry = ModelRegistry(artifacts / "registry.json")
        version = len(registry.list(config.model_name)) + 1
        artifact_path = (artifacts / f"{config.model_name}_v{version}.npz").resolve()
        # Defense in depth: even if config validation is bypassed, the
        # artifact must stay inside artifacts_dir.
        if artifacts.resolve() not in artifact_path.parents:
            raise ValueError("artifact path escapes artifacts_dir")
        np.savez(artifact_path, weights=model.weights, bias=model.bias,
                 feature_mean=mean, feature_std=std)
        registry_entry = registry.register({
            "model_name": config.model_name, "run_id": run_id,
            "metrics": metrics, "data_hash": stages["validate"]["data_hash"],
            "config_hash": config.hash(), "model_hash": model.hash(),
            "config": config.to_dict(), "artifact": str(artifact_path),
            "data_note": "synthetic dataset (seeded)",
        })
    stages["register"] = {"registered": registry_entry is not None,
                          "entry": registry_entry}

    return {"run_id": run_id, "status": "registered" if registry_entry else "rejected_by_gates",
            "stages": stages, "metrics": metrics}
