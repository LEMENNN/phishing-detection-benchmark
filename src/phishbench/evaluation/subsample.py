"""Sous-échantillon commun de la validation, pour comparer les 5 modèles à coût raisonnable.

Le LLM est trop lent pour classer toute la validation : tous les modèles sont donc comparés sur
les mêmes 500 emails. Les prédictions par email sont versionnées dans
`reports/predictions/val500/`, avec un fichier JSON de métadonnées par modèle.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from phishbench.config import PROJECT_ROOT, load_config, resolve_path
from phishbench.data.split import load_split
from phishbench.evaluation.cost import cost_per_1000
from phishbench.evaluation.metrics import classification_metrics

logger = logging.getLogger(__name__)

PREDICTIONS_DIR = PROJECT_ROOT / "reports" / "predictions" / "val500"
TABLE_PATH = PROJECT_ROOT / "reports" / "val500_results.md"


def subsample_path(data_config: dict[str, Any]) -> Path:
    return resolve_path(data_config["paths"]["splits_dir"]) / "val_subsample_500.txt"


def load_subsample(data_config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Les 500 emails communs (stratifiés, graine fixe), créés au premier appel puis relus."""
    data_config = data_config or load_config("data")
    llm_config = load_config("llm")["subsample"]
    val = load_split(data_config, llm_config["split"])
    path = subsample_path(data_config)
    if not path.exists():
        sample, _ = train_test_split(
            val,
            train_size=llm_config["size"],
            stratify=val["label"],
            random_state=data_config["seed"],
        )
        path.write_text("\n".join(sorted(sample["email_id"])) + "\n", encoding="utf-8")
        logger.info("Sous-échantillon créé : %s", path)
    ids = path.read_text(encoding="utf-8").split()
    return val.set_index("email_id").loc[ids].reset_index()


def save_predictions(
    name: str,
    email_ids: list[str],
    labels: np.ndarray,
    scores: np.ndarray,
    meta: dict[str, Any],
    extra: dict[str, list[Any]] | None = None,
    directory: Path = PREDICTIONS_DIR,
) -> Path:
    """Écrit les prédictions d'un modèle (`<nom>.csv`) et ses métadonnées (`<nom>.json`).

    `meta` doit contenir `threshold`, `latency_ms_median` et `hardware` (`cpu` ou `gpu`).
    """
    directory.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"email_id": email_ids, "label": labels, "score": scores, **(extra or {})})
    frame.to_csv(directory / f"{name}.csv", index=False)
    path = directory / f"{name}.json"
    path.write_text(json.dumps({"model": name, **meta}, indent=2, default=str) + "\n")
    return path


def _fmt_cost(euros: float) -> str:
    """Deux chiffres significatifs, sans notation scientifique : 0.0056 €, 0.0000083 €."""
    return f"{np.format_float_positional(euros, precision=2, unique=False, fractional=False)} €"


def write_comparison_table(path: Path = TABLE_PATH) -> Path:
    """Tableau des modèles sur le sous-échantillon commun de la validation."""
    rows = []
    for meta_path in sorted(PREDICTIONS_DIR.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        preds = pd.read_csv(meta_path.with_suffix(".csv"))
        m = classification_metrics(preds["label"], preds["score"], meta["threshold"])
        invalid = meta.get("invalid_rate")
        cost = cost_per_1000(meta["latency_ms_median"], meta["hardware"])
        rows.append(
            f"| {meta['model']} | {m['f1']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['roc_auc']:.4f} | {meta['threshold']:.3f} | "
            f"{meta['latency_ms_median']:.1f} ms ({meta['hardware'].upper()}) | "
            f"{_fmt_cost(cost)} | {'-' if invalid is None else f'{invalid:.1%}'} |"
        )
    header = (
        "# Comparaison sur un sous-échantillon de la validation\n\n"
        "Les 500 mêmes emails pour tous les modèles (`data/splits/val_subsample_500.txt`, "
        "stratifié, graine fixe). Seuil : celui choisi sur la validation complète pour les "
        "modèles entraînés, 0,5 pour le LLM. Coût : énergie consommée pour 1 000 emails "
        "classés un par un, hypothèses dans `configs/cost.yaml`. Le test reste gelé jusqu'à "
        "la phase 5.\n\n"
        "| Modèle | F1 | Précision | Rappel | ROC-AUC | Seuil | Latence / email "
        "| Coût / 1 000 emails | Réponses invalides |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    return path
