"""Prédictions des modèles déjà entraînés sur le sous-échantillon commun de la validation."""

from __future__ import annotations

import json
import logging
from typing import Any

import joblib

from phishbench.evaluation.metrics import median_latency_ms
from phishbench.evaluation.subsample import load_subsample, save_predictions
from phishbench.models.train_classical import MODELS_DIR, RUNS_DIR

logger = logging.getLogger(__name__)


def predict(name: str) -> dict[str, Any]:
    """Score les 500 emails communs avec un modèle entraîné (`logreg`, `distilbert-truncate`…).

    Le seuil est celui choisi sur la validation complète (`reports/runs/<nom>.json`).
    """
    sample = load_subsample()
    texts = sample["text"].tolist()
    run = json.loads((RUNS_DIR / f"{name}.json").read_text())

    if name.startswith("distilbert"):
        from phishbench.models.transformer import TransformerClassifier

        model = TransformerClassifier.load(MODELS_DIR / name / "model")
        hardware = "gpu" if model.device.type == "cuda" else "cpu"
    else:
        model = joblib.load(MODELS_DIR / name / "model.joblib")
        hardware = "cpu"

    scores = model.predict_proba(texts)[:, 1]
    latency = median_latency_ms(model.predict_proba, texts)
    meta = {"threshold": run["threshold"], "latency_ms_median": latency, "hardware": hardware}
    save_predictions(name, sample["email_id"].tolist(), sample["label"].to_numpy(), scores, meta)
    logger.info("%s : %d prédictions, latence %.2f ms (%s)", name, len(texts), latency, hardware)
    return meta
