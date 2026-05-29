#!/usr/bin/env python3
"""Extended GridFed-X analysis: many extra figures, tables, and ablations.

Goes beyond Table III / Fig 3 / Fig 4 (produced by 02_run_experiment.py) to
surface as much evidence as possible about the framework on the real SG-DERSet:

  Fig 5  per-method confusion matrices (Centralized / FedAvg / GridFed-X)
  Fig 6  per-class F1 across all four configurations
  Fig 7  per-class recall: GridFed-X vs FedAvg (the headline mechanism)
  Fig 8  Dirichlet non-IID node x class sample heatmap
  Fig 9  entropy weights vs FedAvg weights per node
  Fig 10 full 18-feature MDI ranking
  Fig 11 multi-metric convergence (acc/F1/precision/recall over rounds)
  Fig 12 non-IID severity (beta) sweep -- GridFed-X vs FedAvg
  Fig 13 node-dropout robustness sweep
  Fig 14 RF-size ablation (n_estimators)
  Fig 15 SG-DERSet class distribution (train/test)

Plus markdown tables for per-class, beta, dropout, and RF-size sweeps, and an
extended_results.json with all the numbers.

Usage:
    python scripts/04_extended_analysis.py [--config config_real.yaml]
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gridfedx.config import load_config
from gridfedx.dataset import build_dataset, load_saved_dataset, save_dataset, class_distribution
from gridfedx.model import LocalModel
from gridfedx.partition import dirichlet_partition
from gridfedx.federated_sim import run_federated
from gridfedx import extended_analysis as ext


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_dir = cfg.output["data_dir"]
    results_dir = cfg.output["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    npz = os.path.join(data_dir, "sg_derset.npz")
    if os.path.exists(npz):
        print(f"[ext] Loading cached SG-DERSet from {data_dir}/")
        ds = load_saved_dataset(data_dir)
    else:
        print("[ext] Building SG-DERSet...")
        ds = build_dataset(cfg)
        save_dataset(ds, data_dir)

    model_cfg = cfg.model
    fed_cfg = cfg.federated
    n_nodes = fed_cfg["n_nodes"]
    beta = fed_cfg["dirichlet_beta"]
    seed = fed_cfg.get("seed", 42)
    rounds = fed_cfg.get("rounds", 20)

    t0 = time.time()
    print(f"[ext] {n_nodes} nodes, beta={beta}, {rounds} rounds; "
          f"train={ds.n_train}, test={ds.n_test}")

    # --- base models -------------------------------------------------------- #
    print("[ext] Partitioning + training node models...")
    partitions = dirichlet_partition(ds.y_train, n_nodes, beta, seed)
    node_models = ext.train_nodes(ds, partitions, model_cfg)

    print("[ext] Training centralized RF...")
    centralized = LocalModel.train(ds.X_train, ds.y_train, model_cfg)

    globals_ = ext.build_globals(node_models)

    preds = {
        "Centralized RF": centralized.rf.predict(ds.X_test),
        "Local Only": globals_["Local Only"].predict(ds.X_test),
        "FedAvg": globals_["FedAvg"].predict(ds.X_test),
        "GridFed-X": globals_["GridFed-X"].predict(ds.X_test),
    }

    out = {}

    def fig(name):
        return os.path.join(results_dir, name)

    # --- static figures ----------------------------------------------------- #
    print("[ext] Fig 5  confusion matrices")
    ext.fig_confusion(ds, preds, fig("fig5_confusion.png"))

    print("[ext] Fig 6  per-class F1")
    ext.fig_perclass_f1(ds, preds, fig("fig6_perclass_f1.png"))

    print("[ext] Fig 7  per-class recall GridFed-X vs FedAvg")
    ext.fig_perclass_recall(ds, preds, fig("fig7_perclass_recall.png"))

    print("[ext] Fig 8  Dirichlet node x class heatmap")
    ext.fig_node_heatmap(ds, partitions, fig("fig8_node_heatmap.png"))

    print("[ext] Fig 9  node aggregation weights")
    out["node_weights"] = ext.fig_node_weights(node_models, fig("fig9_node_weights.png"))

    print("[ext] Fig 10 full 18-feature MDI")
    out["mdi_full"] = ext.fig_mdi_full(globals_["GridFed-X"], fig("fig10_mdi_full.png"))

    print("[ext] Fig 15 class distribution")
    ext.fig_class_distribution(ds, fig("fig15_class_distribution.png"))

    # --- convergence (two full federated runs) ------------------------------ #
    print(f"[ext] Fig 11 convergence: running {rounds}-round FedAvg + GridFed-X...")
    fa_res = run_federated(ds, partitions, "fedavg", model_cfg, fed_cfg)
    gx_res = run_federated(ds, partitions, "entropy", model_cfg, fed_cfg)
    ext.fig_metric_convergence(fa_res, gx_res, fig("fig11_convergence_metrics.png"))
    out["convergence"] = {
        "fedavg": [{"round": r.round, "accuracy": r.metrics.accuracy,
                    "macro_f1": r.metrics.macro_f1,
                    "macro_precision": r.metrics.macro_precision,
                    "macro_recall": r.metrics.macro_recall} for r in fa_res.history],
        "gridfedx": [{"round": r.round, "accuracy": r.metrics.accuracy,
                      "macro_f1": r.metrics.macro_f1,
                      "macro_precision": r.metrics.macro_precision,
                      "macro_recall": r.metrics.macro_recall} for r in gx_res.history],
    }

    # --- sweeps ------------------------------------------------------------- #
    betas = [0.05, 0.1, 0.3, 0.5, 1.0, 5.0]
    print(f"[ext] Fig 12 beta sweep {betas}...")
    beta_rows = ext.sweep_beta(ds, model_cfg, n_nodes, seed, betas)
    ext.fig_beta_sweep(beta_rows, fig("fig12_beta_sweep.png"))
    out["beta_sweep"] = beta_rows

    drop_rates = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8]
    print(f"[ext] Fig 13 dropout sweep {drop_rates}...")
    drop_rows = ext.sweep_dropout(ds, node_models, drop_rates, trials=10, seed=seed)
    ext.fig_dropout(drop_rows, fig("fig13_dropout.png"))
    out["dropout_sweep"] = drop_rows

    rf_sizes = [10, 25, 50, 100, 200]
    print(f"[ext] Fig 14 RF-size ablation {rf_sizes}...")
    rf_rows = ext.sweep_rf_size(ds, partitions, model_cfg, rf_sizes)
    ext.fig_rf_size(rf_rows, fig("fig14_rf_size.png"))
    out["rf_size_sweep"] = rf_rows

    # --- tables ------------------------------------------------------------- #
    print("[ext] Writing markdown tables...")
    tables = {
        "perclass_gridfedx_vs_fedavg": ext.table_perclass(ds, preds),
        "beta_sweep": ext.table_beta(beta_rows),
        "dropout_sweep": ext.table_dropout(drop_rows),
        "rf_size_sweep": ext.table_rf_size(rf_rows),
    }
    md = ["# GridFed-X extended analysis (real SG-DERSet)\n"]
    md.append("## Per-class: GridFed-X vs FedAvg\n")
    md.append(tables["perclass_gridfedx_vs_fedavg"] + "\n")
    md.append("## Non-IID severity sweep (Dirichlet β)\n")
    md.append(tables["beta_sweep"] + "\n")
    md.append("## Node-dropout robustness\n")
    md.append(tables["dropout_sweep"] + "\n")
    md.append("## RF-size ablation\n")
    md.append(tables["rf_size_sweep"] + "\n")
    with open(fig("extended_tables.md"), "w") as fh:
        fh.write("\n".join(md))

    out["tables"] = tables
    out["class_distribution"] = {
        "train": class_distribution(ds.y_train),
        "test": class_distribution(ds.y_test),
    }
    with open(fig("extended_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)

    dt = time.time() - t0
    print(f"\n[ext] Done in {dt/60:.1f} min. Figures + tables -> {results_dir}/")
    print("[ext] Wrote: fig5..fig15, extended_tables.md, extended_results.json")
    print("\n" + tables["beta_sweep"])
    print("\n" + tables["dropout_sweep"])
    print("\n" + tables["rf_size_sweep"])


if __name__ == "__main__":
    main()
