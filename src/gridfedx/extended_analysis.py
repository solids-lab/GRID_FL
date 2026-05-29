"""Extended GridFed-X analysis: extra figures, tables, and ablations.

Goes beyond the paper's Table III / Fig 3 / Fig 4 to surface as much evidence as
possible about the framework's behaviour on the real SG-DERSet corpus:

  Fig 5   per-method confusion matrices (Centralized / FedAvg / GridFed-X)
  Fig 6   per-class F1 across the four configurations
  Fig 7   per-class recall: GridFed-X vs FedAvg (the headline mechanism)
  Fig 8   Dirichlet non-IID node x class sample heatmap
  Fig 9   entropy weights vs FedAvg weights per node
  Fig 10  full 18-feature MDI ranking
  Fig 11  multi-metric convergence (acc/F1/precision/recall over rounds)
  Fig 12  non-IID severity sweep (beta) -- GridFed-X vs FedAvg
  Fig 13  node-dropout robustness sweep
  Fig 14  RF-size ablation (n_estimators)
  Fig 15  SG-DERSet class distribution (train/test)

Tables: per-class GridFed-X vs FedAvg, beta sweep, dropout sweep, RF-size sweep.
"""
from __future__ import annotations

import json
import os
from copy import deepcopy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from . import features as F
from .aggregation import GlobalModel, aggregate, compute_weights
from .dataset import SGDERSet, class_distribution
from .entropy import class_histogram, entropy_weights, fedavg_weights, shannon_entropy
from .explainability import global_feature_importance
from .federated_sim import run_federated
from .metrics import evaluate
from .model import LocalModel
from .partition import dirichlet_partition

CLASSES = F.CLASSES
_BLUE, _RED, _GREEN, _ORANGE = "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e"


# --------------------------------------------------------------------------- #
# training helpers
# --------------------------------------------------------------------------- #
def train_nodes(ds: SGDERSet, partitions, model_cfg) -> list[LocalModel]:
    return [LocalModel.train(ds.X_train[idx], ds.y_train[idx], model_cfg)
            for idx in partitions]


def build_globals(models) -> dict[str, GlobalModel]:
    return {
        "Local Only": aggregate(models, "uniform"),
        "FedAvg": aggregate(models, "fedavg"),
        "GridFed-X": aggregate(models, "entropy"),
    }


def _perclass(y_true, y_pred) -> dict:
    p, r, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(CLASSES))), zero_division=0)
    return {"precision": p, "recall": r, "f1": f1, "support": sup}


# --------------------------------------------------------------------------- #
# Fig 5: confusion matrices
# --------------------------------------------------------------------------- #
def fig_confusion(ds, preds: dict, out_path: str):
    names = ["Centralized RF", "FedAvg", "GridFed-X"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    for ax, name in zip(axes, names):
        cm = confusion_matrix(ds.y_test, preds[name],
                              labels=list(range(len(CLASSES))), normalize="true")
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(f"{name}\n(row-normalised: recall on diagonal)", fontsize=11)
        ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
        ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(CLASSES, fontsize=8)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                v = cm[i, j]
                if v > 0.005:
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            color="white" if v > 0.5 else "black", fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.suptitle("Confusion matrices on real SG-DERSet test set", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150); plt.close()


# --------------------------------------------------------------------------- #
# Fig 6 / Fig 7: per-class comparisons
# --------------------------------------------------------------------------- #
def fig_perclass_f1(ds, preds: dict, out_path: str):
    methods = ["Centralized RF", "Local Only", "FedAvg", "GridFed-X"]
    colors = ["#7f7f7f", _GREEN, _RED, _BLUE]
    f1s = {m: _perclass(ds.y_test, preds[m])["f1"] for m in methods}
    x = np.arange(len(CLASSES)); w = 0.2
    plt.figure(figsize=(13, 5.5))
    for k, m in enumerate(methods):
        plt.bar(x + (k - 1.5) * w, f1s[m], w, label=m, color=colors[k])
    plt.xticks(x, CLASSES, rotation=30, ha="right")
    plt.ylabel("F1-score"); plt.ylim(0, 1.05)
    plt.title("Per-class F1-score across configurations (real SG-DERSet)")
    plt.legend(ncol=4); plt.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


def fig_perclass_recall(ds, preds: dict, out_path: str):
    rec_fa = _perclass(ds.y_test, preds["FedAvg"])["recall"]
    rec_gx = _perclass(ds.y_test, preds["GridFed-X"])["recall"]
    x = np.arange(len(CLASSES)); w = 0.38
    plt.figure(figsize=(12, 5.5))
    plt.bar(x - w / 2, rec_fa, w, label="FedAvg", color=_RED)
    plt.bar(x + w / 2, rec_gx, w, label="GridFed-X", color=_BLUE)
    for i in range(len(CLASSES)):
        d = rec_gx[i] - rec_fa[i]
        if abs(d) > 0.002:
            plt.text(x[i], max(rec_fa[i], rec_gx[i]) + 0.01, f"{d:+.2f}",
                     ha="center", fontsize=8,
                     color=_GREEN if d > 0 else _RED)
    plt.xticks(x, CLASSES, rotation=30, ha="right")
    plt.ylabel("Recall"); plt.ylim(0, 1.08)
    plt.title("Per-class recall: GridFed-X vs FedAvg (annotated = GridFed-X − FedAvg)")
    plt.legend(); plt.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


# --------------------------------------------------------------------------- #
# Fig 8 / Fig 9: non-IID partition + node weights
# --------------------------------------------------------------------------- #
def fig_node_heatmap(ds, partitions, out_path: str):
    n_nodes = len(partitions)
    mat = np.zeros((n_nodes, len(CLASSES)))
    for i, idx in enumerate(partitions):
        counts = np.bincount(ds.y_train[idx], minlength=len(CLASSES))
        mat[i] = counts
    plt.figure(figsize=(11, 6))
    im = plt.imshow(mat, aspect="auto", cmap="viridis")
    plt.colorbar(im, label="samples")
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    plt.yticks(range(n_nodes), [f"node {i}" for i in range(n_nodes)])
    plt.title("Dirichlet non-IID partition (beta=0.5): class samples per DER node")
    for i in range(n_nodes):
        for j in range(len(CLASSES)):
            if mat[i, j] > 0:
                plt.text(j, i, int(mat[i, j]), ha="center", va="center",
                         color="white" if mat[i, j] < mat.max() * 0.6 else "black",
                         fontsize=7)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


def fig_node_weights(models, out_path: str):
    n = len(models)
    histos = [m.histogram for m in models]
    counts = [m.n_samples for m in models]
    entropies = np.array([shannon_entropy(h) for h in histos])
    w_ent = entropy_weights(histos)
    w_fa = fedavg_weights(counts)
    x = np.arange(n); w = 0.38
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    ax1.bar(x - w / 2, w_fa, w, label="FedAvg weight (∝ samples)", color=_RED)
    ax1.bar(x + w / 2, w_ent, w, label="GridFed-X weight (∝ entropy)", color=_BLUE)
    ax1.set_xticks(x); ax1.set_xticklabels([f"n{i}" for i in range(n)])
    ax1.set_ylabel("aggregation weight"); ax1.legend()
    ax1.set_title("Per-node aggregation weight: FedAvg vs GridFed-X")
    ax1.grid(axis="y", alpha=0.3)
    ax2.scatter(counts, entropies, c=w_ent, cmap="viridis", s=90, edgecolor="k")
    for i in range(n):
        ax2.annotate(f"n{i}", (counts[i], entropies[i]), fontsize=8,
                     xytext=(4, 4), textcoords="offset points")
    ax2.set_xlabel("node sample count"); ax2.set_ylabel("Shannon entropy H(p)")
    ax2.set_title("Node class-diversity (entropy) vs data volume")
    ax2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
    return {"entropies": entropies.tolist(), "sample_counts": counts,
            "entropy_weights": w_ent.tolist(), "fedavg_weights": w_fa.tolist()}


# --------------------------------------------------------------------------- #
# Fig 10: full MDI
# --------------------------------------------------------------------------- #
def fig_mdi_full(global_model, out_path: str):
    ranking = global_feature_importance(global_model)
    feats = [r.feature for r in ranking][::-1]
    vals = [r.importance for r in ranking][::-1]
    plt.figure(figsize=(9, 7))
    plt.barh(feats, vals, color=_BLUE)
    for i, v in enumerate(vals):
        plt.text(v + max(vals) * 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    plt.xlabel("MDI importance (normalised)")
    plt.title("Full 18-feature MDI ranking (GridFed-X aggregated forest)")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()
    return [{"feature": r.feature, "importance": r.importance} for r in ranking]


# --------------------------------------------------------------------------- #
# Fig 11: multi-metric convergence
# --------------------------------------------------------------------------- #
def fig_metric_convergence(fedavg_res, gridfedx_res, out_path: str):
    metrics = [("accuracy", "Accuracy"), ("macro_f1", "Macro F1"),
               ("macro_precision", "Macro Precision"), ("macro_recall", "Macro Recall")]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (attr, title) in zip(axes.ravel(), metrics):
        fa = [getattr(r.metrics, attr) for r in fedavg_res.history]
        gx = [getattr(r.metrics, attr) for r in gridfedx_res.history]
        rounds = range(1, len(fa) + 1)
        ax.plot(rounds, fa, "--s", color=_RED, ms=4, label="FedAvg")
        ax.plot(rounds, gx, "-o", color=_BLUE, ms=4, label="GridFed-X")
        ax.set_title(title); ax.set_xlabel("round"); ax.grid(alpha=0.3); ax.legend()
    plt.suptitle("Federated convergence across all metrics (real SG-DERSet)", fontsize=13)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


# --------------------------------------------------------------------------- #
# Fig 12: beta (non-IID severity) sweep
# --------------------------------------------------------------------------- #
def sweep_beta(ds, model_cfg, n_nodes, seed, betas):
    rows = []
    for beta in betas:
        parts = dirichlet_partition(ds.y_train, n_nodes, beta, seed)
        models = train_nodes(ds, parts, model_cfg)
        out = {"beta": beta}
        for strat, name in [("fedavg", "FedAvg"), ("entropy", "GridFed-X")]:
            gm = aggregate(models, strat)
            m = evaluate(ds.y_test, gm.predict(ds.X_test))
            out[name] = {"macro_f1": m.macro_f1, "macro_recall": m.macro_recall}
        rows.append(out)
    return rows


def fig_beta_sweep(rows, out_path: str):
    betas = [r["beta"] for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, key, title in [(a1, "macro_f1", "Macro F1"), (a2, "macro_recall", "Macro Recall")]:
        ax.plot(betas, [r["FedAvg"][key] for r in rows], "--s", color=_RED, label="FedAvg")
        ax.plot(betas, [r["GridFed-X"][key] for r in rows], "-o", color=_BLUE, label="GridFed-X")
        ax.set_xscale("log"); ax.set_xlabel("Dirichlet β (smaller = more non-IID)")
        ax.set_ylabel(title); ax.set_title(f"{title} vs non-IID severity")
        ax.grid(alpha=0.3); ax.legend()
    plt.suptitle("Effect of non-IID severity on aggregation (real SG-DERSet)", fontsize=12)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


# --------------------------------------------------------------------------- #
# Fig 13: dropout robustness
# --------------------------------------------------------------------------- #
def sweep_dropout(ds, models, rates, trials=10, seed=42):
    rng = np.random.default_rng(seed)
    n = len(models)
    rows = []
    for rate in rates:
        agg = {"FedAvg": [], "GridFed-X": []}
        for _ in range(trials):
            if rate <= 0:
                keep = list(range(n))
            else:
                mask = rng.random(n) >= rate
                keep = [i for i in range(n) if mask[i]] or list(range(n))
            sub = [models[i] for i in keep]
            for strat, name in [("fedavg", "FedAvg"), ("entropy", "GridFed-X")]:
                gm = aggregate(sub, strat)
                agg[name].append(evaluate(ds.y_test, gm.predict(ds.X_test)).macro_f1)
        rows.append({"rate": rate,
                     "FedAvg": float(np.mean(agg["FedAvg"])),
                     "FedAvg_std": float(np.std(agg["FedAvg"])),
                     "GridFed-X": float(np.mean(agg["GridFed-X"])),
                     "GridFed-X_std": float(np.std(agg["GridFed-X"]))})
    return rows


def fig_dropout(rows, out_path: str):
    rates = [r["rate"] * 100 for r in rows]
    plt.figure(figsize=(8.5, 5.2))
    plt.errorbar(rates, [r["FedAvg"] for r in rows], yerr=[r["FedAvg_std"] for r in rows],
                 fmt="--s", color=_RED, capsize=4, label="FedAvg")
    plt.errorbar(rates, [r["GridFed-X"] for r in rows], yerr=[r["GridFed-X_std"] for r in rows],
                 fmt="-o", color=_BLUE, capsize=4, label="GridFed-X")
    plt.xlabel("node dropout (%)"); plt.ylabel("Macro F1 (mean ± std over trials)")
    plt.title("Robustness to node dropout (real SG-DERSet)")
    plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


# --------------------------------------------------------------------------- #
# Fig 14: RF-size ablation
# --------------------------------------------------------------------------- #
def sweep_rf_size(ds, partitions, model_cfg, sizes):
    rows = []
    for n_est in sizes:
        mc = deepcopy(model_cfg); mc["n_estimators"] = n_est
        models = train_nodes(ds, partitions, mc)
        gx = aggregate(models, "entropy")
        cen = LocalModel.train(ds.X_train, ds.y_train, mc)
        rows.append({
            "n_estimators": n_est,
            "GridFed-X_f1": evaluate(ds.y_test, gx.predict(ds.X_test)).macro_f1,
            "Centralized_f1": evaluate(ds.y_test, cen.rf.predict(ds.X_test)).macro_f1,
        })
    return rows


def fig_rf_size(rows, out_path: str):
    sizes = [r["n_estimators"] for r in rows]
    plt.figure(figsize=(8.5, 5.2))
    plt.plot(sizes, [r["GridFed-X_f1"] for r in rows], "-o", color=_BLUE, label="GridFed-X")
    plt.plot(sizes, [r["Centralized_f1"] for r in rows], "--^", color="#7f7f7f", label="Centralized RF")
    plt.xlabel("RF n_estimators (trees per node)"); plt.ylabel("Macro F1")
    plt.title("Effect of forest size on detection (real SG-DERSet)")
    plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


# --------------------------------------------------------------------------- #
# Fig 15: class distribution
# --------------------------------------------------------------------------- #
def fig_class_distribution(ds, out_path: str):
    tr = class_distribution(ds.y_train); te = class_distribution(ds.y_test)
    x = np.arange(len(CLASSES)); w = 0.4
    plt.figure(figsize=(11, 5.2))
    plt.bar(x - w / 2, [tr[c] for c in CLASSES], w, label="train", color=_BLUE)
    plt.bar(x + w / 2, [te[c] for c in CLASSES], w, label="test", color=_ORANGE)
    plt.yscale("log")
    plt.xticks(x, [f"{c}\n{F.ATTACK_TTP[c]}" for c in CLASSES], fontsize=8)
    plt.ylabel("flows (log scale)")
    plt.title("SG-DERSet class distribution (real TON_IoT-derived corpus)")
    plt.legend(); plt.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close()


# --------------------------------------------------------------------------- #
# tables
# --------------------------------------------------------------------------- #
def table_perclass(ds, preds) -> str:
    fa = _perclass(ds.y_test, preds["FedAvg"])
    gx = _perclass(ds.y_test, preds["GridFed-X"])
    lines = ["| Class | TTP | Support | FedAvg P | FedAvg R | FedAvg F1 | GridFed-X P | GridFed-X R | GridFed-X F1 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(CLASSES):
        lines.append(
            f"| {c} | {F.ATTACK_TTP[c]} | {int(gx['support'][i])} "
            f"| {fa['precision'][i]:.3f} | {fa['recall'][i]:.3f} | {fa['f1'][i]:.3f} "
            f"| {gx['precision'][i]:.3f} | {gx['recall'][i]:.3f} | {gx['f1'][i]:.3f} |")
    return "\n".join(lines)


def table_beta(rows) -> str:
    lines = ["| β | FedAvg F1 | GridFed-X F1 | FedAvg Recall | GridFed-X Recall |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['beta']} | {r['FedAvg']['macro_f1']:.4f} | {r['GridFed-X']['macro_f1']:.4f} "
                     f"| {r['FedAvg']['macro_recall']:.4f} | {r['GridFed-X']['macro_recall']:.4f} |")
    return "\n".join(lines)


def table_dropout(rows) -> str:
    lines = ["| Dropout % | FedAvg F1 | GridFed-X F1 |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {int(r['rate']*100)} | {r['FedAvg']:.4f} ± {r['FedAvg_std']:.4f} "
                     f"| {r['GridFed-X']:.4f} ± {r['GridFed-X_std']:.4f} |")
    return "\n".join(lines)


def table_rf_size(rows) -> str:
    lines = ["| n_estimators | GridFed-X F1 | Centralized F1 |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['n_estimators']} | {r['GridFed-X_f1']:.4f} | {r['Centralized_f1']:.4f} |")
    return "\n".join(lines)
