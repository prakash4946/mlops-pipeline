"""NumPy logistic regression + metrics (the model is deliberately simple;
the pipeline around it is the point of this project)."""
from __future__ import annotations

import hashlib

import numpy as np


class LogisticRegression:
    def __init__(self, learning_rate: float = 0.1, epochs: int = 300, l2: float = 0.001):
        self.lr, self.epochs, self.l2 = learning_rate, epochs, l2
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.loss_history: list[float] = []

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        n, d = X.shape
        self.weights = np.zeros(d)
        self.bias = 0.0
        for _ in range(self.epochs):
            p = self._sigmoid(X @ self.weights + self.bias)
            grad_w = X.T @ (p - y) / n + self.l2 * self.weights
            grad_b = float((p - y).mean())
            self.weights -= self.lr * grad_w
            self.bias -= self.lr * grad_b
            self.loss_history.append(log_loss(y, p))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("model is not fitted")
        return self._sigmoid(X @ self.weights + self.bias)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def hash(self) -> str:
        if self.weights is None:
            raise RuntimeError("model is not fitted")
        h = hashlib.sha256()
        h.update(self.weights.tobytes())
        h.update(repr(self.bias).encode())
        return h.hexdigest()[:16]


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def accuracy(y: np.ndarray, y_hat: np.ndarray) -> float:
    return float((y == y_hat).mean())


def auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney), ties count 0.5."""
    pos, neg = scores[y == 1], scores[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = sum(float((p > neg).sum() + 0.5 * (p == neg).sum()) for p in pos)
    return wins / (len(pos) * len(neg))
