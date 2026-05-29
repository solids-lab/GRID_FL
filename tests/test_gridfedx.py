"""Core invariant tests for GridFed-X. Run: python -m pytest tests/ (or python tests/test_gridfedx.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from gridfedx import features as F
from gridfedx.config import load_config
from gridfedx.dataset import build_dataset, encode_frame
from gridfedx.synthetic_generator import generate_benign
from gridfedx.attack_injection import inject_attacks
from gridfedx.partition import dirichlet_partition
from gridfedx.entropy import shannon_entropy, entropy_weights, class_histogram
from gridfedx.model import LocalModel
from gridfedx.aggregation import aggregate


def _cfg():
    cfg = load_config()
    cfg.dataset["size_multiplier"] = 0.3   # small + fast for tests
    return cfg


def test_schema_has_18_features_and_8_classes():
    assert F.N_FEATURES == 18
    assert len(F.CLASSES) == 8
    assert set(F.ATTACK_TTP) == set(F.CLASSES)


def test_synthetic_corpus_covers_all_classes():
    rng = np.random.default_rng(0)
    counts = {c: 200 for c in F.CLASSES}
    benign = generate_benign(counts["Benign"], rng)
    attacks = inject_attacks(counts, rng)
    labels = set(benign["label"]) | set(attacks["label"])
    assert labels == set(F.CLASSES)


def test_encode_shapes_and_label_range():
    rng = np.random.default_rng(1)
    df = generate_benign(50, rng)
    X, y = encode_frame(df)
    assert X.shape == (50, F.N_FEATURES)
    assert set(np.unique(y)).issubset(set(range(8)))


def test_shannon_entropy_bounds():
    uniform = np.full(8, 1 / 8)
    assert abs(shannon_entropy(uniform) - 3.0) < 1e-9      # log2(8) = 3
    one_hot = np.zeros(8); one_hot[0] = 1.0
    assert shannon_entropy(one_hot) == 0.0


def test_entropy_weights_sum_to_one_and_favor_diverse_nodes():
    diverse = np.full(8, 1 / 8)
    homog = np.array([0.9, 0.1, 0, 0, 0, 0, 0, 0])
    w = entropy_weights([diverse, homog])
    assert abs(w.sum() - 1.0) < 1e-9
    assert w[0] > w[1]                                      # diverse upweighted


def test_dirichlet_partition_covers_all_indices_disjointly():
    cfg = _cfg()
    ds = build_dataset(cfg)
    parts = dirichlet_partition(ds.y_train, 10, 0.5, 42)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(ds.y_train)
    assert len(np.unique(allidx)) == len(ds.y_train)       # disjoint partition


def test_global_proba_is_aligned_and_normalised():
    cfg = _cfg()
    ds = build_dataset(cfg)
    parts = dirichlet_partition(ds.y_train, 5, 0.5, 42)
    models = [LocalModel.train(ds.X_train[idx], ds.y_train[idx], cfg.model) for idx in parts]
    gm = aggregate(models, "entropy")
    proba = gm.predict_proba(ds.X_test[:100])
    assert proba.shape == (100, 8)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_mdi_normalised():
    cfg = _cfg()
    ds = build_dataset(cfg)
    parts = dirichlet_partition(ds.y_train, 5, 0.5, 42)
    models = [LocalModel.train(ds.X_train[idx], ds.y_train[idx], cfg.model) for idx in parts]
    gm = aggregate(models, "entropy")
    mdi = gm.mdi_importance()
    assert mdi.shape == (18,)
    assert abs(mdi.sum() - 1.0) < 1e-6


def test_gridfedx_beats_fedavg_recall():
    """The paper's central claim: entropy weighting improves macro recall vs FedAvg."""
    cfg = _cfg()
    ds = build_dataset(cfg)
    parts = dirichlet_partition(ds.y_train, 10, 0.3, 42)   # stronger non-IID
    models = [LocalModel.train(ds.X_train[idx], ds.y_train[idx], cfg.model) for idx in parts]
    from gridfedx.metrics import evaluate
    gx = aggregate(models, "entropy"); fa = aggregate(models, "fedavg")
    rec_gx = evaluate(ds.y_test, gx.predict(ds.X_test)).macro_recall
    rec_fa = evaluate(ds.y_test, fa.predict(ds.X_test)).macro_recall
    assert rec_gx >= rec_fa - 1e-6


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn(); print(f"PASS {fn.__name__}")
    print(f"\nAll {len(fns)} tests passed.")
