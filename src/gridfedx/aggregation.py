"""Federated aggregation: the global model G^t = sum_i w^i * L^i (paper IV-B).

Random Forests have no gradient vector to average, so aggregation is realised
as a class-aligned weighted soft-voting ensemble of the local forests:
the global probability is sum_i w^i * predict_proba_i, and the aggregated MDI
is sum_i w^i * importances_i. This is the standard federated-RF realisation of
the FedAvg combination rule and preserves the privacy guarantee (only forest
parameters + an 8-bin class histogram leave each node).

Weighting strategies:
  * "fedavg"  -> data-volume weights (n^i)            [baseline]
  * "entropy" -> Shannon-entropy weights (GridFed-X)  [ours]
  * "uniform" -> equal weights                        [Local Only ensemble]
"""
from __future__ import annotations

import numpy as np

from . import features as F
from .entropy import entropy_weights, fedavg_weights
from .model import LocalModel

N_CLASSES = len(F.CLASSES)


def compute_weights(models: list[LocalModel], strategy: str) -> np.ndarray:
    if strategy == "entropy":
        return entropy_weights([m.histogram for m in models])
    if strategy == "fedavg":
        return fedavg_weights([m.n_samples for m in models])
    if strategy == "uniform":
        return np.full(len(models), 1.0 / len(models))
    raise ValueError(f"Unknown aggregation strategy: {strategy!r}")


class GlobalModel:
    """Weighted ensemble over local forests (the aggregated server model)."""

    def __init__(self, models: list[LocalModel], weights: np.ndarray):
        self.models = models
        self.weights = np.asarray(weights, dtype=float)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        agg = np.zeros((X.shape[0], N_CLASSES), dtype=float)
        for w, m in zip(self.weights, self.models):
            agg += w * m.predict_proba(X)
        row = agg.sum(axis=1, keepdims=True)
        row[row == 0] = 1.0
        return agg / row

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def mdi_importance(self) -> np.ndarray:
        """Aggregated MDI = weighted mean of per-node importances (sums to 1)."""
        agg = np.zeros(F.N_FEATURES, dtype=float)
        for w, m in zip(self.weights, self.models):
            agg += w * m.feature_importance()
        total = agg.sum()
        return agg / total if total > 0 else agg


def aggregate(models: list[LocalModel], strategy: str) -> GlobalModel:
    return GlobalModel(models, compute_weights(models, strategy))
