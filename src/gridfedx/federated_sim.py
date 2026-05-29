"""Single-process federated simulation (paper Section IV-D protocol).

Runs R rounds. Each round: (optionally drop ~node_dropout of nodes), every
available node trains its local RF on its full partition, the server recomputes
weights (entropy or FedAvg), aggregates into a global model, runs the MDI layer,
and the global macro-F1 is recorded on the held-out test set to trace
convergence (Fig 3). Returns per-round history and the final global model.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .aggregation import aggregate, GlobalModel
from .dataset import SGDERSet
from .metrics import Metrics, evaluate
from .model import LocalModel


@dataclass
class RoundRecord:
    round: int
    metrics: Metrics
    weights: list[float]
    available_nodes: list[int]


@dataclass
class FederatedResult:
    strategy: str
    history: list[RoundRecord] = field(default_factory=list)
    final_model: GlobalModel | None = None

    @property
    def f1_curve(self) -> list[float]:
        return [r.metrics.macro_f1 for r in self.history]

    @property
    def final_metrics(self) -> Metrics:
        return self.history[-1].metrics


def _available_nodes(n_nodes: int, dropout: float, rng: np.random.Generator,
                     full: bool) -> list[int]:
    if full or dropout <= 0:
        return list(range(n_nodes))
    mask = rng.random(n_nodes) >= dropout
    avail = [i for i in range(n_nodes) if mask[i]]
    return avail or list(range(n_nodes))  # never drop everyone


def run_federated(ds: SGDERSet, partitions: list[np.ndarray], strategy: str,
                  model_cfg: dict, fed_cfg: dict) -> FederatedResult:
    n_nodes = len(partitions)
    rounds = fed_cfg.get("rounds", 20)
    dropout = fed_cfg.get("node_dropout", 0.0)
    base_seed = fed_cfg.get("seed", 42)
    rng = np.random.default_rng(base_seed)

    result = FederatedResult(strategy=strategy)
    last_full_model: GlobalModel | None = None

    for t in range(rounds):
        is_last = t == rounds - 1
        avail = _available_nodes(n_nodes, dropout, rng, full=is_last)
        models = []
        for node in avail:
            idx = partitions[node]
            seed = base_seed + t * 100 + node
            models.append(LocalModel.train(ds.X_train[idx], ds.y_train[idx],
                                            model_cfg, seed=seed))
        global_model = aggregate(models, strategy)
        y_pred = global_model.predict(ds.X_test)
        result.history.append(RoundRecord(
            round=t + 1,
            metrics=evaluate(ds.y_test, y_pred),
            weights=[float(w) for w in global_model.weights],
            available_nodes=avail,
        ))
        last_full_model = global_model

    result.final_model = last_full_model
    return result
