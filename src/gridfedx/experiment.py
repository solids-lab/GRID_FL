"""End-to-end experiment runner: reproduces Table III, Fig 3, and Fig 4.

Compares the four paper configurations on SG-DERSet:
  1. Centralized RF   -- upper bound, full training data at one server.
  2. Local Only       -- uniform ensemble of 10 independent node models.
  3. FedAvg           -- data-volume-weighted federated aggregation.
  4. GridFed-X (ours) -- entropy-weighted aggregation + MDI explainability.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .config import Config
from .dataset import SGDERSet, class_distribution
from .partition import dirichlet_partition
from .entropy import shannon_entropy, class_histogram
from .model import LocalModel
from .aggregation import GlobalModel, aggregate
from .federated_sim import run_federated, FederatedResult
from .explainability import top_k, global_feature_importance
from .metrics import Metrics, evaluate, per_class_report
from . import features as F


def _centralized(ds: SGDERSet, model_cfg: dict) -> tuple[Metrics, np.ndarray]:
    m = LocalModel.train(ds.X_train, ds.y_train, model_cfg)
    y_pred = m.rf.predict(ds.X_test)
    return evaluate(ds.y_test, y_pred), y_pred


def _local_only(ds: SGDERSet, partitions, model_cfg: dict) -> tuple[Metrics, np.ndarray]:
    models = [LocalModel.train(ds.X_train[idx], ds.y_train[idx], model_cfg)
              for idx in partitions]
    gm = GlobalModel(models, np.full(len(models), 1.0 / len(models)))
    y_pred = gm.predict(ds.X_test)
    return evaluate(ds.y_test, y_pred), y_pred


def partition_summary(ds: SGDERSet, partitions) -> list[dict]:
    rows = []
    for i, idx in enumerate(partitions):
        y = ds.y_train[idx]
        rows.append({
            "node": i,
            "samples": int(len(idx)),
            "entropy": round(shannon_entropy(class_histogram(y)), 4),
        })
    return rows


def run_all(cfg: Config, ds: SGDERSet) -> dict:
    model_cfg = cfg.model
    fed_cfg = cfg.federated
    partitions = dirichlet_partition(
        ds.y_train, fed_cfg["n_nodes"], fed_cfg["dirichlet_beta"], fed_cfg.get("seed", 42))

    # --- Table III configurations ---
    cen_metrics, _ = _centralized(ds, model_cfg)
    loc_metrics, _ = _local_only(ds, partitions, model_cfg)
    fedavg: FederatedResult = run_federated(ds, partitions, "fedavg", model_cfg, fed_cfg)
    gridfedx: FederatedResult = run_federated(ds, partitions, "entropy", model_cfg, fed_cfg)

    table3 = {
        "Centralized RF": cen_metrics.as_dict(),
        "Local Only": loc_metrics.as_dict(),
        "FedAvg": fedavg.final_metrics.as_dict(),
        "GridFed-X (Ours)": gridfedx.final_metrics.as_dict(),
    }

    # --- Fig 3 convergence curves ---
    convergence = {
        "FedAvg": fedavg.f1_curve,
        "GridFed-X": gridfedx.f1_curve,
    }

    # --- Fig 4 MDI ranking from the GridFed-X round-20 aggregated forest ---
    mdi_topk = [{"feature": fi.feature, "importance": fi.importance}
                for fi in top_k(gridfedx.final_model, cfg.explainability.get("top_k", 10))]
    mdi_full = [{"feature": fi.feature, "importance": fi.importance}
                for fi in global_feature_importance(gridfedx.final_model)]

    # --- per-class report for GridFed-X (final round) ---
    gx_pred = gridfedx.final_model.predict(ds.X_test)

    return {
        "table3": table3,
        "convergence": convergence,
        "mdi_topk": mdi_topk,
        "mdi_full": mdi_full,
        "partition_summary": partition_summary(ds, partitions),
        "class_distribution": {
            "train": class_distribution(ds.y_train),
            "test": class_distribution(ds.y_test),
        },
        "per_class_report_gridfedx": per_class_report(ds.y_test, gx_pred),
        "n_train": ds.n_train,
        "n_test": ds.n_test,
    }


def save_results(results: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    serializable = {k: v for k, v in results.items() if k != "per_class_report_gridfedx"}
    with open(os.path.join(out_dir, "results.json"), "w") as fh:
        json.dump(serializable, fh, indent=2)
    with open(os.path.join(out_dir, "classification_report_gridfedx.txt"), "w") as fh:
        fh.write(results["per_class_report_gridfedx"])
