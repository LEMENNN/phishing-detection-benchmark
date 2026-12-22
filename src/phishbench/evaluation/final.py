"""Évaluation finale (phase 5) : test gelé, puis généralisation sur des corpus jamais vus.

Tous les choix sont figés avant d'ouvrir le test : modèles, hyperparamètres, seuils (choisis
sur la validation, lus dans `reports/runs/`) et variantes du LLM (les meilleures sur les
500 emails de validation). Le test n'est évalué qu'une fois.

Ensembles d'évaluation :
- `test` : le test gelé complet ; `test500` : 500 emails stratifiés du test, pour le LLM ;
- `ceas08`, `nazario5` : corpus externes complets ; `ceas08_500`, `nazario5_500` : pour le LLM.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from phishbench.config import PROJECT_ROOT, load_config, resolve_path
from phishbench.data import external
from phishbench.data.split import load_split
from phishbench.evaluation.metrics import median_latency_ms
from phishbench.evaluation.subsample import save_predictions
from phishbench.models.train_classical import MODELS_DIR, RUNS_DIR

logger = logging.getLogger(__name__)

PREDICTIONS_ROOT = PROJECT_ROOT / "reports" / "predictions"
TRAINED_MODELS = ("logreg", "xgboost", "distilbert-truncate", "distilbert-chunk")
SETS = ("test", "test500", "ceas08", "ceas08_500", "nazario5", "nazario5_500")


def _stratified_ids(df: pd.DataFrame, size: int, seed: int) -> list[str]:
    if size >= len(df):
        return sorted(df["email_id"])
    sample, _ = train_test_split(df, train_size=size, stratify=df["label"], random_state=seed)
    return sorted(sample["email_id"])


def load_set(name: str) -> pd.DataFrame:
    """Emails d'un ensemble d'évaluation (`email_id`, `text`, `label`)."""
    if name not in SETS:
        raise ValueError(f"Ensemble inconnu : {name}. Choix : {SETS}")
    data_config = load_config("data")
    base, _, suffix = name.partition("_")
    df = load_split(data_config, "test") if name.startswith("test") else external.load(base)
    if name == "test500" or suffix == "500":
        size = load_config("external")["llm_sample"]
        path = resolve_path(data_config["paths"]["splits_dir"]) / f"{name}_ids.txt"
        if not path.exists():
            path.write_text(
                "\n".join(_stratified_ids(df, size, data_config["seed"])) + "\n", encoding="utf-8"
            )
        ids = path.read_text(encoding="utf-8").split()
        df = df.set_index("email_id").loc[ids].reset_index()
    return df.reset_index(drop=True)


def _load_trained(name: str) -> tuple[Any, str]:
    if name.startswith("distilbert"):
        from phishbench.models.transformer import TransformerClassifier

        model = TransformerClassifier.load(MODELS_DIR / name / "model")
        return model, ("gpu" if model.device.type == "cuda" else "cpu")
    return joblib.load(MODELS_DIR / name / "model.joblib"), "cpu"


def evaluate_trained(set_name: str, models: tuple[str, ...] = TRAINED_MODELS) -> None:
    """Score un ensemble avec les modèles entraînés, au seuil choisi sur la validation."""
    df = load_set(set_name)
    texts = df["text"].tolist()
    for name in models:
        if not (MODELS_DIR / name).exists():
            logger.warning("%s absent de models/ : ignoré", name)
            continue
        run = json.loads((RUNS_DIR / f"{name}.json").read_text())
        model, hardware = _load_trained(name)
        scores = model.predict_proba(texts)[:, 1]
        latency = median_latency_ms(model.predict_proba, texts)
        save_predictions(
            name,
            df["email_id"].tolist(),
            df["label"].to_numpy(),
            scores,
            {"threshold": run["threshold"], "latency_ms_median": latency, "hardware": hardware},
            directory=PREDICTIONS_ROOT / set_name,
        )
        logger.info("%s / %s : %d emails, latence %.2f ms", set_name, name, len(texts), latency)


def evaluate_llm(set_name: str, definition: str, mode: str) -> None:
    """Classe un ensemble de 500 emails avec une variante figée de qwen3."""
    from phishbench.models.run_llm import build_classifier, run_name

    if not set_name.endswith("500"):
        raise ValueError("Le LLM n'est évalué que sur les ensembles de 500 emails.")
    config = load_config("llm")
    classifier, example_ids = build_classifier(
        config, definition, mode, seed=load_config("data")["seed"]
    )
    df = load_set(set_name)
    predictions = []
    for i, text in enumerate(df["text"], start=1):
        predictions.append(classifier.predict_one(text))
        if i % 50 == 0:
            logger.info("%s / %s : %d/%d", set_name, definition + "-" + mode, i, len(df))
    seconds = np.array([p.seconds for p in predictions])
    save_predictions(
        run_name(config, definition, mode),
        df["email_id"].tolist(),
        df["label"].to_numpy(),
        np.array([p.score for p in predictions]),
        {
            "threshold": 0.5,
            "latency_ms_median": float(np.median(seconds) * 1000),
            "hardware": "gpu",
            "invalid_rate": float(np.mean([not p.valid for p in predictions])),
            "few_shot_ids": example_ids,
        },
        extra={"llm_label": [p.label for p in predictions], "raw": [p.raw for p in predictions]},
        directory=PREDICTIONS_ROOT / set_name,
    )


def load_predictions(set_name: str) -> dict[str, tuple[pd.DataFrame, dict[str, Any]]]:
    """Prédictions et métadonnées de chaque modèle évalué sur un ensemble."""
    directory = PREDICTIONS_ROOT / set_name
    out = {}
    for meta_path in sorted(directory.glob("*.json")):
        out[meta_path.stem] = (
            pd.read_csv(meta_path.with_suffix(".csv")),
            json.loads(meta_path.read_text()),
        )
    return out


def final_variants() -> list[tuple[str, str]]:
    """Variantes du LLM retenues pour la phase 5 (choisies sur la validation)."""
    return [tuple(v.split()) for v in load_config("llm")["final_variants"]]
