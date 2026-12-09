"""Métriques de classification, choix du seuil et mesure de latence."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(
    y_true: Sequence[int], scores: Sequence[float], threshold: float = 0.5
) -> dict[str, float]:
    """F1, précision et rappel sur la classe phishing (1), ROC-AUC et PR-AUC."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def best_f1_threshold(y_true: Sequence[int], scores: Sequence[float]) -> float:
    """Seuil qui maximise le F1. À appeler sur la validation, jamais sur le test."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    # precision/recall ont un élément de plus que thresholds (point final sans seuil)
    return float(thresholds[int(np.argmax(f1[:-1]))])


def median_latency_ms(
    predict: Callable[[list[str]], Any], texts: Sequence[str], n: int = 200, seed: int = 0
) -> float:
    """Latence médiane d'une prédiction email par email (batch de 1), en millisecondes."""
    rng = np.random.default_rng(seed)
    sample = [texts[i] for i in rng.choice(len(texts), size=min(n, len(texts)), replace=False)]
    predict(sample[:5])  # échauffement
    timings = []
    for text in sample:
        start = time.perf_counter()
        predict([text])
        timings.append(time.perf_counter() - start)
    return float(np.median(timings) * 1000)
