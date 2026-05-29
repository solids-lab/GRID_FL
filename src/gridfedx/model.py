"""Local Random Forest wrapper with class-aligned outputs (paper Section IV-A).

Each DER node trains an independent RF on its local partition. Because a node's
Dirichlet partition may not contain all 8 classes, the wrapper aligns the RF's
``predict_proba`` and ``feature_importances_`` to the global 8-class /
18-feature space so models from different nodes can be aggregated coherently.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from . import features as F
from .entropy import class_histogram

N_CLASSES = len(F.CLASSES)


def make_rf(model_cfg: dict, seed: int | None = None) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=model_cfg.get("n_estimators", 50),
        criterion=model_cfg.get("criterion", "gini"),
        max_depth=model_cfg.get("max_depth", 15),
        min_samples_leaf=model_cfg.get("min_samples_leaf", 2),
        n_jobs=model_cfg.get("n_jobs", -1),
        random_state=model_cfg.get("seed", 42) if seed is None else seed,
    )


class LocalModel:
    """A node's trained RF plus its local class histogram and sample count."""

    def __init__(self, rf: RandomForestClassifier, n_samples: int,
                 histogram: np.ndarray):
        self.rf = rf
        self.n_samples = n_samples
        self.histogram = histogram  # length-8 class distribution p^i

    @classmethod
    def train(cls, X: np.ndarray, y: np.ndarray, model_cfg: dict,
              seed: int | None = None) -> "LocalModel":
        rf = make_rf(model_cfg, seed=seed)
        rf.fit(X, y)
        return cls(rf, len(y), class_histogram(y))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilities aligned to the global 8-class index (unseen -> 0)."""
        proba_local = self.rf.predict_proba(X)
        aligned = np.zeros((X.shape[0], N_CLASSES), dtype=float)
        for col, cls_idx in enumerate(self.rf.classes_):
            aligned[:, int(cls_idx)] = proba_local[:, col]
        return aligned

    def feature_importance(self) -> np.ndarray:
        """MDI importances over the global 18-feature vector (sums to 1)."""
        return np.asarray(self.rf.feature_importances_, dtype=float)
