"""Macro-averaged detection metrics (paper Section V)."""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, classification_report,
)

from . import features as F


@dataclass
class Metrics:
    accuracy: float
    macro_f1: float
    macro_precision: float
    macro_recall: float

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Metrics:
    return Metrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        macro_precision=float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        macro_recall=float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    )


def per_class_report(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    labels = list(range(len(F.CLASSES)))
    return classification_report(
        y_true, y_pred, labels=labels, target_names=F.CLASSES, zero_division=0, digits=4,
    )
