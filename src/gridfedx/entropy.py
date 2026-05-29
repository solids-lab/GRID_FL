"""Shannon-entropy node weighting (paper Section IV-B).

The entropy-weighted aggregation upweights nodes whose local data covers a
broader mix of attack classes, counteracting the dominance of data-rich but
class-homogeneous nodes that degrades FedAvg under Dirichlet non-IID splits.
"""
from __future__ import annotations

import numpy as np

from . import features as F

N_CLASSES = len(F.CLASSES)


def class_histogram(y: np.ndarray) -> np.ndarray:
    """Empirical class distribution p^i over the C=8 SG-DERSet classes."""
    counts = np.bincount(y, minlength=N_CLASSES).astype(float)
    total = counts.sum()
    return counts / total if total > 0 else counts


def shannon_entropy(p: np.ndarray) -> float:
    """H(p) = -sum p log2 p, ignoring zero-probability classes."""
    nz = p[p > 0]
    return float(-np.sum(nz * np.log2(nz)))


def entropy_weights(histograms: list[np.ndarray]) -> np.ndarray:
    """Normalised entropy weights w^i = H(p^i) / sum_j H(p^j)."""
    h = np.array([shannon_entropy(p) for p in histograms], dtype=float)
    total = h.sum()
    if total <= 0:                      # degenerate: fall back to uniform
        return np.full(len(histograms), 1.0 / len(histograms))
    return h / total


def fedavg_weights(sample_counts: list[int]) -> np.ndarray:
    """Standard FedAvg weights w^i = n^i / sum_j n^j (data-volume weighting)."""
    n = np.array(sample_counts, dtype=float)
    total = n.sum()
    if total <= 0:
        return np.full(len(sample_counts), 1.0 / len(sample_counts))
    return n / total
