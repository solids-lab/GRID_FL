"""Figure and table rendering for GridFed-X results."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_convergence(convergence: dict, out_path: str) -> None:
    """Fig 3: macro-F1 convergence over federated rounds."""
    plt.figure(figsize=(7, 4.5))
    styles = {"GridFed-X": ("#1f77b4", "-", "o"), "FedAvg": ("#d62728", "--", "s")}
    for name, curve in convergence.items():
        color, ls, marker = styles.get(name, ("#555", "-", "."))
        rounds = list(range(1, len(curve) + 1))
        plt.plot(rounds, curve, color=color, linestyle=ls, marker=marker,
                 markersize=4, linewidth=2, label=name)
    plt.xlabel("Federated round")
    plt.ylabel("Macro F1-score")
    plt.title("Macro F1-score convergence over federated rounds")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_mdi(mdi_topk: list[dict], out_path: str) -> None:
    """Fig 4: top-k MDI feature importance from the aggregated forest."""
    feats = [d["feature"] for d in mdi_topk][::-1]
    vals = [d["importance"] for d in mdi_topk][::-1]
    plt.figure(figsize=(7, 5))
    plt.barh(feats, vals, color="#1f77b4")
    plt.xlabel("MDI importance (normalised)")
    plt.title("Top-%d MDI feature importance (GridFed-X round-20 model)" % len(feats))
    for i, v in enumerate(vals):
        plt.text(v + max(vals) * 0.01, i, f"{v:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def format_table3_markdown(table3: dict) -> str:
    lines = [
        "| Method | Acc (%) | Macro F1 | Precision | Recall |",
        "|---|---|---|---|---|",
    ]
    for method, m in table3.items():
        lines.append(
            f"| {method} | {m['accuracy'] * 100:.2f} | {m['macro_f1']:.4f} "
            f"| {m['macro_precision']:.4f} | {m['macro_recall']:.4f} |"
        )
    return "\n".join(lines)


def save_table3(table3: dict, out_dir: str) -> str:
    md = format_table3_markdown(table3)
    with open(os.path.join(out_dir, "table3.md"), "w") as fh:
        fh.write(md + "\n")
    return md
