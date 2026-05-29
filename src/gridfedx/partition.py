"""Dirichlet non-IID partitioning across federated DER nodes (paper III-A / IV).

Each class's samples are split across nodes by a Dirichlet(beta) draw, so a
smaller beta yields more skewed (non-IID) per-node class mixes. beta = 0.5
reproduces the statistical heterogeneity used in the paper.
"""
from __future__ import annotations

import numpy as np


def dirichlet_partition(y: np.ndarray, n_nodes: int, beta: float,
                        seed: int = 42) -> list[np.ndarray]:
    """Return a list of index arrays, one per node, via Dirichlet(beta) split."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    node_indices: list[list[int]] = [[] for _ in range(n_nodes)]

    for c in classes:
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.repeat(beta, n_nodes))
        # Convert proportions to integer split points.
        cut_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for node, chunk in enumerate(np.split(idx_c, cut_points)):
            node_indices[node].extend(chunk.tolist())

    parts = []
    for node in range(n_nodes):
        arr = np.array(node_indices[node], dtype=int)
        rng.shuffle(arr)
        parts.append(arr)
    return parts
