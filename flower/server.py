"""GridFed-X Flower aggregation server.

Runs the entropy-weighted federated strategy for R rounds over the gRPC overlay,
expecting ``min_clients`` DER clients. Configurable via env vars:
  GRIDFEDX_STRATEGY = entropy | fedavg | uniform   (default: entropy)
  NUM_ROUNDS, MIN_CLIENTS, SERVER_ADDRESS, GRIDFEDX_CONFIG
"""
from __future__ import annotations

import os
import sys

import flwr as fl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from strategy import EntropyWeightedStrategy
from gridfedx.config import load_config


def main():
    config_path = os.environ.get("GRIDFEDX_CONFIG")
    cfg = load_config(config_path)
    rounds = int(os.environ.get("NUM_ROUNDS", cfg.federated.get("rounds", 20)))
    min_clients = int(os.environ.get("MIN_CLIENTS", cfg.federated.get("n_nodes", 10)))
    address = os.environ.get("SERVER_ADDRESS", "0.0.0.0:8080")
    strategy_name = os.environ.get("GRIDFEDX_STRATEGY", "entropy")
    # Node-dropout tolerance: accept a fraction of clients each round.
    frac = max(0.1, 1.0 - cfg.federated.get("node_dropout", 0.0))

    strategy = EntropyWeightedStrategy(
        strategy=strategy_name,
        results_dir=cfg.output.get("results_dir", "results"),
        fraction_fit=frac,
        fraction_evaluate=frac,
        min_fit_clients=max(1, int(min_clients * frac)),
        min_evaluate_clients=max(1, int(min_clients * frac)),
        min_available_clients=max(1, int(min_clients * frac)),
    )
    print(f"[server] strategy={strategy_name} rounds={rounds} "
          f"min_clients={min_clients} addr={address}", flush=True)
    fl.server.start_server(
        server_address=address,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )


if __name__ == "__main__":
    main()
