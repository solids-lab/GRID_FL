"""Shared helpers for the Flower-based GridFed-X testbed.

Random Forests are not parameter-vector models, so we transmit pickled forest
structures (split thresholds, feature indices, leaf distributions) plus an
8-bin class histogram -- exactly the data the paper says leaves each node.
Raw flow records never leave the client.
"""
from __future__ import annotations

import os
import pickle
import sys

import numpy as np
from flwr.common import Parameters

# Make the gridfedx package importable inside the container / repo.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gridfedx.config import load_config
from gridfedx.dataset import build_dataset, load_saved_dataset
from gridfedx.partition import dirichlet_partition
from gridfedx.model import LocalModel
from gridfedx.aggregation import GlobalModel
from gridfedx import features as F

TENSOR_TYPE = "pickle/gridfedx"


def model_to_parameters(obj) -> Parameters:
    return Parameters(tensors=[pickle.dumps(obj)], tensor_type=TENSOR_TYPE)


def parameters_to_obj(params: Parameters):
    if not params.tensors:
        return None
    return pickle.loads(params.tensors[0])


def local_model_payload(model: LocalModel) -> bytes:
    return pickle.dumps({
        "rf": model.rf,
        "n_samples": model.n_samples,
        "histogram": model.histogram,
    })


def payload_to_local_model(data: bytes) -> LocalModel:
    d = pickle.loads(data)
    return LocalModel(d["rf"], d["n_samples"], d["histogram"])


def load_node_data(config_path: str | None, node_id: int):
    """Deterministically reconstruct node `node_id`'s train shard + global test set."""
    cfg = load_config(config_path)
    data_dir = cfg.output["data_dir"]
    npz = os.path.join(data_dir, "sg_derset.npz")
    ds = load_saved_dataset(data_dir) if os.path.exists(npz) else build_dataset(cfg)
    parts = dirichlet_partition(
        ds.y_train, cfg.federated["n_nodes"], cfg.federated["dirichlet_beta"],
        cfg.federated.get("seed", 42))
    idx = parts[node_id]
    return cfg, ds, idx
