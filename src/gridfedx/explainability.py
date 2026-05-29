"""MDI-based explainability layer (paper Section IV-C).

Computes Mean Decrease in Impurity feature importance from the aggregated forest
parameters only -- no raw node data is accessed, preserving the federated
privacy guarantee. Returns a normalised, ranked global feature-importance vector.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import features as F
from .aggregation import GlobalModel


@dataclass
class FeatureImportance:
    feature: str
    importance: float


def global_feature_importance(model: GlobalModel) -> list[FeatureImportance]:
    """Ranked (descending) MDI importance for all 18 SG-DERSet features."""
    mdi = model.mdi_importance()
    ranked = sorted(
        (FeatureImportance(F.FEATURES[i], float(mdi[i])) for i in range(F.N_FEATURES)),
        key=lambda fi: fi.importance,
        reverse=True,
    )
    return ranked


def top_k(model: GlobalModel, k: int = 10) -> list[FeatureImportance]:
    return global_feature_importance(model)[:k]
