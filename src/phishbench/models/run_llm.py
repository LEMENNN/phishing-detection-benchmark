"""Évaluation du LLM (zero-shot ou few-shot) sur le sous-échantillon commun, suivie dans MLflow."""

from __future__ import annotations

import logging
from typing import Any

import mlflow
import numpy as np

from phishbench.config import load_config
from phishbench.data.split import load_split
from phishbench.evaluation.metrics import classification_metrics
from phishbench.evaluation.subsample import PREDICTIONS_DIR, load_subsample, save_predictions
from phishbench.models.llm import ChatClient, LLMClassifier, select_examples
from phishbench.models.train_classical import EXPERIMENT, TRACKING_URI, _flatten

logger = logging.getLogger(__name__)

MODES = ("zero", "few")


def run_name(config: dict[str, Any], definition: str, mode: str) -> str:
    model = config["model"].replace(":", "-").replace("/", "-")
    return f"{model}-{definition}-{mode}shot"


def build_classifier(
    config: dict[str, Any],
    definition: str,
    mode: str,
    client: ChatClient | None = None,
    seed: int = 42,
) -> tuple[LLMClassifier, list[str]]:
    """Classifieur pour une définition (`strict`, `broad`) et un mode (`zero`, `few`)."""
    if definition not in config["definitions"]:
        raise ValueError(f"Définition inconnue : {definition}")
    if mode not in MODES:
        raise ValueError(f"Mode inconnu : {mode}. Choix : {MODES}")
    if client is None:
        import ollama

        client = ollama.Client(host=config["host"])

    examples, example_ids = [], []
    if mode == "few":
        fs = config["few_shot"]
        train = load_split(load_config("data"), "train")
        chosen = select_examples(
            train["text"].tolist(),
            train["label"].tolist(),
            train["email_id"].tolist(),
            fs["n_per_class"],
            fs["min_words"],
            fs["max_words"],
            seed,
        )
        examples = [(text[: fs["max_chars"]], label) for text, label, _ in chosen]
        example_ids = [email_id for _, _, email_id in chosen]

    classifier = LLMClassifier(
        client=client,
        model=config["model"],
        definition=config["definitions"][definition],
        options=dict(config["options"]),
        think=config["think"],
        max_chars=config["max_email_chars"],
        retries=config["retries"],
        examples=examples,
    )
    return classifier, example_ids


def run(
    definition: str,
    mode: str,
    limit: int | None = None,
    client: ChatClient | None = None,
    hardware: str = "gpu",
) -> dict[str, Any]:
    """Classe les 500 emails communs et enregistre prédictions, métriques et run MLflow.

    `limit` ne traite que les N premiers emails (test rapide) : les résultats vont alors dans
    l'expérience MLflow `smoke` et ne sont pas versionnés.
    """
    config = load_config("llm")
    seed = load_config("data")["seed"]
    classifier, example_ids = build_classifier(config, definition, mode, client, seed)
    sample = load_subsample()
    if limit:
        sample = sample.groupby("label").head(max(1, limit // 2))
    name = run_name(config, definition, mode)
    texts, labels = sample["text"].tolist(), sample["label"].to_numpy()

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("smoke" if limit else EXPERIMENT)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"model_family": "llm", "model": name})
        mlflow.log_params(
            {
                "llm.model": config["model"],
                "llm.definition": definition,
                "llm.mode": mode,
                "llm.few_shot_ids": ",".join(example_ids),
                **{f"llm.options.{k}": v for k, v in _flatten(config["options"]).items()},
                "llm.max_email_chars": config["max_email_chars"],
                "n_emails": len(texts),
            }
        )
        predictions = []
        for i, text in enumerate(texts, start=1):
            predictions.append(classifier.predict_one(text))
            if i % 50 == 0 or i == len(texts):
                logger.info("%s : %d/%d emails", name, i, len(texts))

        scores = np.array([p.score for p in predictions])
        seconds = np.array([p.seconds for p in predictions])
        metrics = classification_metrics(labels, scores, 0.5)
        summary = {
            **{f"val500_{k}": v for k, v in metrics.items()},
            "latency_ms_median": float(np.median(seconds) * 1000),
            "latency_ms_p95": float(np.percentile(seconds, 95) * 1000),
            "total_minutes": float(seconds.sum() / 60),
            "invalid_rate": float(np.mean([not p.valid for p in predictions])),
            "retry_rate": float(np.mean([p.attempts > 1 for p in predictions])),
            "prompt_tokens_median": float(np.median([p.prompt_tokens for p in predictions])),
        }
        mlflow.log_metrics(summary)
        logger.info(
            "%s : F1 %.4f, rappel %.4f, précision %.4f, latence médiane %.0f ms, invalides %.1f %%",
            name,
            metrics["f1"],
            metrics["recall"],
            metrics["precision"],
            summary["latency_ms_median"],
            100 * summary["invalid_rate"],
        )
        if limit:
            return summary

        path = save_predictions(
            name,
            sample["email_id"].tolist(),
            labels,
            scores,
            {
                "threshold": 0.5,
                "hardware": hardware,
                "definition": definition,
                "mode": mode,
                "few_shot_ids": example_ids,
                "llm": config["model"],
                **summary,
            },
            extra={
                "llm_label": [p.label for p in predictions],
                "valid": [p.valid for p in predictions],
                "seconds": seconds.round(4).tolist(),
                "raw": [p.raw for p in predictions],
            },
        )
        mlflow.log_artifact(str(path))
        mlflow.log_artifact(str(PREDICTIONS_DIR / f"{name}.csv"))
    return summary
