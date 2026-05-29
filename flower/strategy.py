"""Entropy-weighted federated aggregation strategy for Flower (paper IV-B/C).

Collects each client's serialised forest + class histogram from the fit metrics,
computes Shannon-entropy weights, builds the class-aligned weighted ensemble
(GridFed-X) or data-volume ensemble (FedAvg baseline), runs the MDI layer, and
broadcasts the pickled global model to clients through the evaluate config.
"""
from __future__ import annotations

import os
import pickle
import sys

from flwr.common import FitRes, EvaluateIns, Parameters, ndarrays_to_parameters
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common import payload_to_local_model
from gridfedx.aggregation import GlobalModel, compute_weights
from gridfedx.explainability import top_k

_EMPTY = ndarrays_to_parameters([])


class EntropyWeightedStrategy(FedAvg):
    """strategy in {"entropy" (GridFed-X), "fedavg", "uniform"}."""

    def __init__(self, strategy: str = "entropy", results_dir: str = "results", **kw):
        super().__init__(**kw)
        self.strategy = strategy
        self.results_dir = results_dir
        self.global_blob: bytes | None = None
        self.f1_curve: list[float] = []

    def configure_fit(self, server_round, parameters, client_manager):
        instructions = super().configure_fit(server_round, parameters, client_manager)
        for _, fit_ins in instructions:
            fit_ins.config["round"] = server_round
        return instructions

    def aggregate_fit(self, server_round, results, failures):
        models = []
        for _, fit_res in results:
            payload = fit_res.metrics.get("payload")
            if payload:
                models.append(payload_to_local_model(payload))
        if not models:
            return _EMPTY, {}

        weights = compute_weights(models, self.strategy)
        global_model = GlobalModel(models, weights)
        self.global_blob = pickle.dumps(global_model)

        # MDI explainability on the aggregated forest (no raw data accessed).
        ranking = top_k(global_model, k=10)
        mdi = {fi.feature: round(fi.importance, 4) for fi in ranking}
        print(f"[server] round {server_round} | nodes={len(models)} "
              f"| top MDI={list(mdi.items())[:3]}", flush=True)
        return _EMPTY, {"top_mdi_feature": ranking[0].feature}

    def configure_evaluate(self, server_round, parameters, client_manager):
        instructions = super().configure_evaluate(server_round, parameters, client_manager)
        if self.global_blob is not None:
            for _, eval_ins in instructions:
                eval_ins.config["global_model"] = self.global_blob
        return instructions

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        f1s = [r.metrics.get("macro_f1") for _, r in results if "macro_f1" in r.metrics]
        if f1s:
            avg_f1 = sum(f1s) / len(f1s)
            self.f1_curve.append(avg_f1)
            print(f"[server] round {server_round} | mean client macro-F1={avg_f1:.4f}",
                  flush=True)
        return loss, metrics
