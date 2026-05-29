#!/usr/bin/env python3
"""Run the GridFed-X experiment (Table III + Fig 3 + Fig 4) and save results.

Builds the dataset if it has not been built yet, runs the four configurations,
and writes results.json, table3.md, classification report, and the two figures
to the results/ directory.

Usage:
    python scripts/02_run_experiment.py [--config config.yaml]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gridfedx.config import load_config
from gridfedx.dataset import build_dataset, load_saved_dataset, save_dataset
from gridfedx.experiment import run_all, save_results
from gridfedx import plots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    data_dir = cfg.output["data_dir"]
    results_dir = cfg.output["results_dir"]

    npz = os.path.join(data_dir, "sg_derset.npz")
    if os.path.exists(npz):
        print(f"[GridFed-X] Loading cached SG-DERSet from {data_dir}/")
        ds = load_saved_dataset(data_dir)
    else:
        print("[GridFed-X] Building SG-DERSet...")
        ds = build_dataset(cfg)
        save_dataset(ds, data_dir)

    print(f"[GridFed-X] Running experiments "
          f"({cfg.federated['n_nodes']} nodes, beta={cfg.federated['dirichlet_beta']}, "
          f"{cfg.federated['rounds']} rounds, dropout={cfg.federated['node_dropout']})...")
    results = run_all(cfg, ds)
    save_results(results, results_dir)

    plots.plot_convergence(results["convergence"], os.path.join(results_dir, "fig3_convergence.png"))
    plots.plot_mdi(results["mdi_topk"], os.path.join(results_dir, "fig4_mdi.png"))
    table_md = plots.save_table3(results["table3"], results_dir)

    print("\n=== TABLE III: Detection Performance Comparison on SG-DERSet ===")
    print(table_md)
    print("\n=== Top-10 MDI features (GridFed-X round-20 aggregated forest) ===")
    for d in results["mdi_topk"]:
        print(f"  {d['feature']:<22} {d['importance']:.4f}")
    print("\n=== Per-class report (GridFed-X) ===")
    print(results["per_class_report_gridfedx"])
    print(f"[GridFed-X] Results + figures saved to {results_dir}/")


if __name__ == "__main__":
    main()
