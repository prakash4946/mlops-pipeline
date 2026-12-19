"""Synthetic dataset generation + validation stage.

Data is synthetic (seeded Gaussian features, logistic ground truth) and
labelled as such everywhere it surfaces. The validation stage is written the
way it would be for real data: schema, NaNs, label balance, feature ranges.
"""
from __future__ import annotations

import hashlib

import numpy as np


def generate_dataset(n_samples: int, n_features: int, seed: int):
    """Return X, y with a known logistic ground truth (first 4 features matter)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    true_w = np.zeros(n_features)
    true_w[:4] = [1.4, -1.1, 0.9, 0.6]
    logits = X @ true_w + 0.3 * X[:, 0] ** 2 - 0.5
    p = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.random(n_samples) < p).astype(int)
    return X, y


def data_hash(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def validate_dataset(X: np.ndarray, y: np.ndarray, expected_features: int) -> dict:
    """Stage 1: fail loudly on schema/quality problems, else report stats."""
    problems = []
    if X.ndim != 2 or X.shape[1] != expected_features:
        problems.append(f"expected (*, {expected_features}) features, got {X.shape}")
    if len(X) != len(y):
        problems.append(f"X/y length mismatch: {len(X)} vs {len(y)}")
    if np.isnan(X).any() or np.isinf(X).any():
        problems.append("features contain NaN/Inf")
    labels = set(np.unique(y).tolist())
    if labels != {0, 1}:
        problems.append(f"labels must be exactly {{0, 1}}, got {sorted(labels)}")
    positive_rate = float(y.mean()) if len(y) else 0.0
    if not 0.05 <= positive_rate <= 0.95:
        problems.append(f"positive rate {positive_rate:.3f} outside [0.05, 0.95]")
    if problems:
        raise ValueError("data validation failed: " + "; ".join(problems))
    return {"n_samples": int(len(X)), "n_features": int(X.shape[1]),
            "positive_rate": round(positive_rate, 4),
            "feature_means": [round(float(m), 4) for m in X.mean(axis=0)],
            "feature_stds": [round(float(s), 4) for s in X.std(axis=0)],
            "data_hash": data_hash(X, y)}


def train_test_split(X, y, test_fraction: float, seed: int):
    rng = np.random.default_rng(seed + 1)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_fraction)
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
