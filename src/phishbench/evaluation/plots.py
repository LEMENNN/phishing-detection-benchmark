"""Graphiques communs : matrice de confusion et importance des features."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"legitimate": "#4C78A8", "phishing": "#E45756"}


def confusion_matrix_plot(metrics: dict[str, float], title: str, path: Path) -> Path:
    """Matrice de confusion à partir des compteurs tp/fp/fn/tn."""
    matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(matrix, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{matrix[i][j]:,}".replace(",", " "),
                ha="center",
                va="center",
                color="white" if matrix[i][j] > max(map(max, matrix)) / 2 else "black",
            )
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["légitime", "phishing"],
        yticklabels=["légitime", "phishing"],
        xlabel="prédit",
        ylabel="réel",
        title=title,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def importance_plot(weights: pd.Series, title: str, xlabel: str, path: Path) -> Path:
    """Barres horizontales : poids positifs (phishing) en rouge, négatifs en bleu."""
    weights = weights.sort_values()
    fig, ax = plt.subplots(figsize=(7, max(4, 0.25 * len(weights))))
    colors = [COLORS["phishing"] if v > 0 else COLORS["legitimate"] for v in weights]
    ax.barh(weights.index, weights.to_numpy(), color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title=title, xlabel=xlabel)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def learning_curves_plot(log_history: list[dict], title: str, path: Path) -> Path:
    """Perte d'entraînement et de validation, et F1 de validation, au fil des époques."""
    train = [(h["epoch"], h["loss"]) for h in log_history if "loss" in h]
    evals = [
        (h["epoch"], h["eval_loss"], h.get("eval_f1")) for h in log_history if "eval_loss" in h
    ]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    if train:
        ax.plot(*zip(*train, strict=True), color="#9C9C9C", lw=1, label="perte train")
    if evals:
        epochs, losses, f1s = zip(*evals, strict=True)
        ax.plot(epochs, losses, "o-", color=COLORS["legitimate"], label="perte validation")
        ax2 = ax.twinx()
        ax2.plot(epochs, f1s, "s--", color=COLORS["phishing"], label="F1 validation")
        ax2.set_ylabel("F1 validation")
        ax2.legend(loc="center right")
    ax.set(xlabel="époque", ylabel="perte", title=title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
