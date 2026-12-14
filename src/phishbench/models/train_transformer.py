"""Entraînement de DistilBERT : fine-tuning, évaluation sur la validation, suivi MLflow."""

from __future__ import annotations

import json
import logging
import os
import shutil
from typing import Any

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split

from phishbench.config import PROJECT_ROOT, load_config
from phishbench.data.split import load_split
from phishbench.evaluation.metrics import validation_report
from phishbench.evaluation.plots import confusion_matrix_plot, learning_curves_plot
from phishbench.models.train_classical import (
    EXPERIMENT,
    MODELS_DIR,
    TRACKING_URI,
    _flatten,
    save_run_summary,
)

logger = logging.getLogger(__name__)

REPORT_FIGURES = PROJECT_ROOT / "reports" / "figures"
SMOKE = {"train": 256, "val": 128, "max_steps": 8, "logging_steps": 1}


def _sample(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Sous-échantillon stratifié (test rapide de bout en bout)."""
    sample, _ = train_test_split(df, train_size=n, stratify=df["label"], random_state=seed)
    return sample


def train(strategy: str | None = None, smoke: bool = False) -> dict[str, Any]:
    """Fine-tune DistilBERT avec la stratégie `truncate` ou `chunk`, puis l'évalue.

    `smoke=True` entraîne quelques étapes sur un petit échantillon, pour vérifier la chaîne
    complète sur CPU ; les sorties vont dans `models/_smoke/` et l'expérience MLflow `smoke`.
    """
    from phishbench.models.transformer import train_and_save

    data_config = load_config("data")
    config = load_config("distilbert")
    if strategy:
        config["strategy"] = strategy
    seed = data_config["seed"]
    name = f"distilbert-{config['strategy']}"

    train_df, val_df = load_split(data_config, "train"), load_split(data_config, "val")
    max_steps, logging_steps = -1, 25
    out_dir = MODELS_DIR / name
    experiment = EXPERIMENT
    if smoke:
        train_df = _sample(train_df, SMOKE["train"], seed)
        val_df = _sample(val_df, SMOKE["val"], seed)
        max_steps, logging_steps = SMOKE["max_steps"], SMOKE["logging_steps"]
        out_dir = MODELS_DIR / "_smoke" / name
        experiment = "smoke"
    x_train, y_train = train_df["text"].tolist(), train_df["label"].to_numpy()
    x_val, y_val = val_df["text"].tolist(), val_df["label"].to_numpy()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Le callback MLflow de transformers écrit dans le run actif (courbes d'apprentissage).
    os.environ["MLFLOW_TRACKING_URI"] = TRACKING_URI
    os.environ["MLFLOW_EXPERIMENT_NAME"] = experiment
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(experiment)

    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"model_family": "transformer", "model": name, "smoke": str(smoke)})
        mlflow.log_params({f"phishbench.{k}": v for k, v in _flatten(config).items()})

        classifier, info = train_and_save(
            config, x_train, y_train, x_val, y_val, out_dir, seed, max_steps, logging_steps
        )
        val_scores = classifier.predict_proba(x_val)[:, 1]
        metrics = {
            **validation_report(y_val, val_scores, classifier.predict_proba, x_val),
            "train_seconds": info["train_seconds"],
            "train_sequences": info["train_sequences"],
            "epochs_run": info["epochs_run"],
            "gpu_peak_memory_gb": info["gpu_peak_memory_gb"],
        }
        mlflow.log_metrics(metrics)

        figures = out_dir / "figures"
        figures.mkdir(exist_ok=True)
        val_metrics = {
            k.removeprefix("val_"): v for k, v in metrics.items() if k.startswith("val_")
        }
        mlflow.log_artifact(
            str(
                confusion_matrix_plot(
                    val_metrics,
                    f"{name} - validation (seuil {metrics['val_threshold']:.2f})",
                    figures / "confusion_matrix_val.png",
                )
            )
        )
        mlflow.log_artifact(
            str(
                learning_curves_plot(
                    info["log_history"], f"{name} : apprentissage", figures / "learning_curves.png"
                )
            )
        )
        summary = {
            "model": name,
            "best_params": {"strategy": config["strategy"], "max_length": config["max_length"]},
            "threshold": metrics["val_threshold"],
            "device": info["device"],
            **metrics,
            "mlflow_run_id": mlflow.active_run().info.run_id,
        }
        if not smoke:  # figures versionnées pour le README
            shutil.copy(
                figures / "learning_curves.png", REPORT_FIGURES / f"{name}_learning_curves.png"
            )
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        if not smoke:
            save_run_summary(summary)
        (out_dir / "log_history.json").write_text(json.dumps(info["log_history"], indent=2))
        mlflow.log_artifact(str(out_dir / "summary.json"))
        logger.info(
            "%s : F1 val %.4f (seuil %.3f), rappel %.4f, latence %.1f ms, entraînement %.0f s (%s)",
            name,
            metrics["val_f1"],
            metrics["val_threshold"],
            metrics["val_recall"],
            metrics["latency_ms_median"],
            info["train_seconds"],
            info["device"],
        )
    return summary
