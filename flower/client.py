"""GridFed-X Flower client: one DER node.

Each round it retrains a local Random Forest on its private SG-DERSet shard and
returns the serialised forest + local class histogram (via Flower's metrics
channel, which permits raw ``bytes``). It never transmits raw flow records.
The aggregated global model is received back through the evaluate config.
Server address and node id come from env vars (set by docker-compose).
"""
from __future__ import annotations

import os
import sys

import flwr as fl
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from common import load_node_data, local_model_payload
from gridfedx.model import LocalModel
from gridfedx.metrics import evaluate
import pickle

_DUMMY = [np.zeros(1, dtype=np.float32)]  # Flower requires a parameter list.


class DERClient(fl.client.NumPyClient):
    def __init__(self, node_id: int, config_path: str | None):
        self.node_id = node_id
        self.cfg, self.ds, self.idx = load_node_data(config_path, node_id)

    def get_parameters(self, config):
        return _DUMMY

    def fit(self, parameters, config):
        rnd = int(config.get("round", 0))
        seed = self.cfg.model.get("seed", 42) + rnd * 100 + self.node_id
        X, y = self.ds.X_train[self.idx], self.ds.y_train[self.idx]
        model = LocalModel.train(X, y, self.cfg.model, seed=seed)
        # The forest payload travels in metrics (bytes is a valid Flower Scalar).
        metrics = {"node_id": self.node_id, "payload": local_model_payload(model)}
        return _DUMMY, int(model.n_samples), metrics

    def evaluate(self, parameters, config):
        blob = config.get("global_model")
        if not blob:
            return 1.0, len(self.ds.y_test), {}
        gm = pickle.loads(blob)
        y_pred = gm.predict(self.ds.X_test)
        m = evaluate(self.ds.y_test, y_pred)
        return float(1.0 - m.accuracy), len(self.ds.y_test), {
            "accuracy": m.accuracy, "macro_f1": m.macro_f1}


def main():
    node_id = int(os.environ.get("NODE_ID", "0"))
    server = os.environ.get("SERVER_ADDRESS", "127.0.0.1:8080")
    config_path = os.environ.get("GRIDFEDX_CONFIG")
    print(f"[client] node {node_id} -> {server}", flush=True)
    fl.client.start_client(server_address=server,
                           client=DERClient(node_id, config_path).to_client())


if __name__ == "__main__":
    main()
