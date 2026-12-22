"""Rapport final : tableaux (`reports/results.md`) et graphiques à partir des prédictions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from phishbench.config import PROJECT_ROOT
from phishbench.evaluation.cost import cost_per_1000
from phishbench.evaluation.final import load_predictions
from phishbench.evaluation.metrics import classification_metrics

RESULTS_PATH = PROJECT_ROOT / "reports" / "results.md"
FIGURES = PROJECT_ROOT / "reports" / "figures"

LABELS = {
    "logreg": "TF-IDF + régression logistique",
    "xgboost": "XGBoost",
    "distilbert-truncate": "DistilBERT (début de l'email)",
    "distilbert-chunk": "DistilBERT (email découpé)",
    "qwen3-4b-strict-zeroshot": "qwen3 4B zero-shot",
    "qwen3-4b-broad-fewshot": "qwen3 4B few-shot",
}
COLORS = {
    "logreg": "#4C78A8",
    "xgboost": "#72B7B2",
    "distilbert-truncate": "#E45756",
    "distilbert-chunk": "#FF9DA6",
    "qwen3-4b-strict-zeroshot": "#B279A2",
    "qwen3-4b-broad-fewshot": "#9D755D",
}


def label(name: str) -> str:
    return LABELS.get(name, name)


def metrics_for(set_name: str) -> dict[str, dict[str, Any]]:
    """Métriques de chaque modèle sur un ensemble, au seuil figé du modèle."""
    out = {}
    for name, (preds, meta) in load_predictions(set_name).items():
        m = classification_metrics(preds["label"], preds["score"], meta["threshold"])
        fp_rate = m["fp"] / max(m["fp"] + m["tn"], 1)
        out[name] = {**m, "fp_rate": fp_rate, "n": len(preds), **meta}
    return out


def _num(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def _cost(meta: dict[str, Any]) -> str:
    euros = cost_per_1000(meta["latency_ms_median"], meta["hardware"])
    text = np.format_float_positional(euros, precision=2, unique=False, fractional=False)
    return f"{text.replace('.', ',')} €"


def _latency(meta: dict[str, Any]) -> str:
    ms = meta["latency_ms_median"]
    value = f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.1f} ms"
    return f"{value.replace('.', ',')} ({meta['hardware'].upper()})"


def _order(names: list[str]) -> list[str]:
    known = [n for n in LABELS if n in names]
    return known + sorted(set(names) - set(known))


def main_table(set_name: str, title: str) -> str:
    rows = metrics_for(set_name)
    lines = [
        f"### {title}\n",
        "| Modèle | F1 | Précision | Rappel | ROC-AUC | PR-AUC | Latence / email "
        "| Coût / 1 000 emails |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in _order(list(rows)):
        r = rows[name]
        lines.append(
            f"| {label(name)} | {_num(r['f1'])} | {_num(r['precision'])} | {_num(r['recall'])} "
            f"| {_num(r['roc_auc'])} | {_num(r['pr_auc'])} | {_latency(r)} | {_cost(r)} |"
        )
    n = next(iter(rows.values()))["n"] if rows else 0
    return "\n".join(lines) + f"\n\n{n} emails.\n"


def generalization_table() -> str:
    """F1 sur le test et sur CEAS-08, rappel et fausses alertes sur Nazario_5."""
    sets = {
        "test": ("test", "test500"),
        "ceas": ("ceas08", "ceas08_500"),
        "nazario": ("nazario5", "nazario5_500"),
    }
    # Les modèles entraînés sont évalués sur les ensembles complets ; le LLM sur 500 emails.
    results = {
        key: {**metrics_for(sample), **metrics_for(full)} for key, (full, sample) in sets.items()
    }
    names = _order(list(results["test"]))
    lines = [
        "| Modèle | F1 test | F1 CEAS-08 | Écart | Rappel phishing réel (Nazario) "
        "| Fausses alertes (Nazario) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in names:
        t = results["test"].get(name)
        c = results["ceas"].get(name)
        z = results["nazario"].get(name)
        if not (t and c and z):
            continue
        gap = c["f1"] - t["f1"]
        lines.append(
            f"| {label(name)} | {_num(t['f1'])} | {_num(c['f1'])} | {_num(gap, 3)} "
            f"| {_num(z['recall'])} | {z['fp_rate']:.1%} |".replace(".", ",")
        )
    return "\n".join(lines) + "\n"


def pr_curves(set_name: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name, (preds, meta) in sorted(load_predictions(set_name).items()):
        precision, recall, _ = precision_recall_curve(preds["label"], preds["score"])
        ax.plot(recall, precision, color=COLORS.get(name), label=label(name), lw=1.5)
        point = classification_metrics(preds["label"], preds["score"], meta["threshold"])
        ax.plot(point["recall"], point["precision"], "o", color=COLORS.get(name))
    ax.set(
        xlabel="rappel (phishing détectés)",
        ylabel="précision (alertes justifiées)",
        title=f"Courbes précision-rappel ({set_name}) ; point = seuil retenu",
        xlim=(0.5, 1.01),
        ylim=(0.5, 1.01),
    )
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def f1_vs_latency(set_name: str, path: Path) -> Path:
    rows = metrics_for(set_name)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in rows.items():
        ax.scatter(r["latency_ms_median"], r["f1"], s=80, color=COLORS.get(name), zorder=3)
        ax.annotate(
            label(name),
            (r["latency_ms_median"], r["f1"]),
            textcoords="offset points",
            xytext=(6, -4),
            fontsize=8,
        )
    ax.set(
        xscale="log",
        xlabel="latence médiane par email (ms, échelle log)",
        ylabel="F1",
        title=f"F1 contre latence ({set_name}, mêmes emails pour tous les modèles)",
    )
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def generalization_plot(path: Path) -> Path:
    data = {
        "Test (même corpus)": {**metrics_for("test500"), **metrics_for("test")},
        "CEAS-08 (autre corpus)": {**metrics_for("ceas08_500"), **metrics_for("ceas08")},
        "Nazario (rappel, vrai phishing)": {
            **metrics_for("nazario5_500"),
            **metrics_for("nazario5"),
        },
    }
    names = _order(list(data["Test (même corpus)"]))
    x = np.arange(len(data))
    width = 0.8 / max(len(names), 1)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, name in enumerate(names):
        values = [
            data[k].get(name, {}).get("recall" if "Nazario" in k else "f1", np.nan) for k in data
        ]
        ax.bar(
            x + i * width - 0.4 + width / 2,
            values,
            width,
            color=COLORS.get(name),
            label=label(name),
        )
    ax.set_xticks(x, list(data))
    ax.set(ylim=(0, 1.05), ylabel="F1 (rappel pour Nazario)", title="Généralisation")
    ax.legend(fontsize=7, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_report() -> Path:
    """Écrit `reports/results.md` et les figures du rapport final."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    pr_curves("test500", FIGURES / "pr_curves_test500.png")
    f1_vs_latency("test500", FIGURES / "f1_vs_latency_test500.png")
    generalization_plot(FIGURES / "generalization.png")
    text = "\n".join(
        [
            "# Résultats finaux\n",
            "Généré par `phishbench report`. Seuils figés sur la validation (0,5 pour le LLM). "
            "Test gelé évalué une seule fois. Latences mesurées sur la même machine "
            "(portable, RTX 3050 Laptop 4 Go) ; coût : énergie consommée, hypothèses dans "
            "`configs/cost.yaml`.\n",
            main_table("test", "Test gelé complet (modèles entraînés)"),
            main_table("test500", "Test : 500 emails communs (tous les modèles)"),
            "### Généralisation (corpus jamais vus, modèles inchangés)\n",
            "Modèles entraînés : corpus complets (CEAS-08 : 2 000 emails ; Nazario_5 : "
            "2 645). LLM : 500 emails stratifiés de chaque corpus.\n",
            generalization_table(),
        ]
    )
    RESULTS_PATH.write_text(text, encoding="utf-8")
    return RESULTS_PATH
