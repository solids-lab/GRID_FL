"""SG-DERSet assembly: build the 8-class corpus, encode, split, and persist.

Combines the Stage-1 benign corpus (synthetic generator or TON_IoT loader) with
the Stage-2 attack-injection augmentation, shuffles at the flow level, encodes
categorical fields with the stable codes, and produces a stratified train/test
split saved under ``data/sg_derset``.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import features as F
from .config import Config
from . import synthetic_generator as syn
from . import attack_injection as inj
from .ton_iot_loader import load_ton_iot


@dataclass
class SGDERSet:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list
    class_names: list

    @property
    def n_train(self) -> int:
        return len(self.y_train)

    @property
    def n_test(self) -> int:
        return len(self.y_test)


def encode_frame(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Encode a SG-DERSet frame into (X float matrix, y int vector)."""
    X = np.zeros((len(df), F.N_FEATURES), dtype=float)
    for j, f in enumerate(F.NUMERIC_FEATURES):
        X[:, j] = pd.to_numeric(df[f], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    base = len(F.NUMERIC_FEATURES)
    for k, f in enumerate(F.CATEGORICAL_FEATURES):
        X[:, base + k] = df[f].map(lambda v, _f=f: F.encode_categorical(_f, v)).to_numpy(dtype=float)
    y = df["label"].map(F.CLASS_TO_IDX).to_numpy(dtype=int)
    return X, y


def build_corpus(cfg: Config) -> pd.DataFrame:
    """Build the full labeled SG-DERSet corpus (pre-split) per config."""
    rng = np.random.default_rng(cfg.dataset.get("seed", 42))
    counts = cfg.scaled_class_counts
    source = cfg.dataset.get("source", "synthetic")

    if source == "ton_iot":
        csv_path = cfg.dataset["ton_iot_csv"]
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"TON_IoT CSV not found at '{csv_path}'. Download the TON_IoT Network "
                "dataset and set dataset.ton_iot_csv, or use source: synthetic."
            )
        corpus = load_ton_iot(csv_path, cfg.dataset.get("ton_iot_filter", "tcp_udp"))
    elif source == "synthetic":
        benign = syn.generate_benign(counts["Benign"], rng)
        attacks = inj.inject_attacks(counts, rng)
        corpus = pd.concat([benign, attacks], ignore_index=True)
    else:
        raise ValueError(f"Unknown dataset.source: {source!r}")

    if cfg.dataset.get("shuffle", True):
        corpus = corpus.sample(frac=1.0, random_state=cfg.dataset.get("seed", 42))
        corpus = corpus.reset_index(drop=True)
    return corpus


def build_dataset(cfg: Config) -> SGDERSet:
    corpus = build_corpus(cfg)
    X, y = encode_frame(corpus)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y,
        test_size=cfg.dataset.get("test_size", 0.2),
        stratify=y,
        random_state=cfg.dataset.get("seed", 42),
    )
    return SGDERSet(X_tr, y_tr, X_te, y_te, list(F.FEATURES), list(F.CLASSES))


def class_distribution(y: np.ndarray) -> dict:
    counts = np.bincount(y, minlength=len(F.CLASSES))
    return {F.CLASSES[i]: int(counts[i]) for i in range(len(F.CLASSES))}


def save_dataset(ds: SGDERSet, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(out_dir, "sg_derset.npz"),
        X_train=ds.X_train, y_train=ds.y_train,
        X_test=ds.X_test, y_test=ds.y_test,
    )
    meta = {
        "feature_names": ds.feature_names,
        "class_names": ds.class_names,
        "n_train": ds.n_train,
        "n_test": ds.n_test,
        "train_class_distribution": class_distribution(ds.y_train),
        "test_class_distribution": class_distribution(ds.y_test),
        "attack_ttp": F.ATTACK_TTP,
    }
    with open(os.path.join(out_dir, "sg_derset_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


def load_saved_dataset(out_dir: str) -> SGDERSet:
    data = np.load(os.path.join(out_dir, "sg_derset.npz"))
    return SGDERSet(
        data["X_train"], data["y_train"], data["X_test"], data["y_test"],
        list(F.FEATURES), list(F.CLASSES),
    )
