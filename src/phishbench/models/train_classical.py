"""Entraînement des baselines classiques : validation croisée, seuil, explicabilité, MLflow."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from phishbench.config import PROJECT_ROOT, load_config
from phishbench.data.split import load_split
from phishbench.evaluation.metrics import validation_report
from phishbench.evaluation.plots import confusion_matrix_plot, importance_plot
from phishbench.models.classical import build, feature_names

logger = logging.getLogger(__name__)

MODELS_DIR = PROJECT_ROOT / "models"
# Résumés versionnés dans Git : le tableau reste complet même quand les modèles sont
# entraînés sur des machines différentes (baselines sur CPU, DistilBERT sur GPU).
RUNS_DIR = PROJECT_ROOT / "reports" / "runs"
TRACKING_URI = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"
EXPERIMENT = "phishing-detection"


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(_flatten(value, f"{name}."))
        else:
            out[name] = value
    return out


def explain(name: str, pipeline: Pipeline, texts: list[str], top_k: int = 20) -> pd.Series:
    """Poids des features : coefficients (logreg) ou SHAP moyen signé (XGBoost).

    Pour XGBoost, les valeurs SHAP viennent de TreeSHAP natif (`pred_contribs=True`) : exactes,
    et utilisables directement sur la matrice TF-IDF creuse. On garde les `top_k` features
    de plus grande importance moyenne |SHAP|, avec le signe de leur effet moyen quand elles
    sont présentes.
    """
    names = feature_names(pipeline)
    model = pipeline.named_steps["model"]
    if name == "logreg":
        coefs = pd.Series(model.coef_.ravel(), index=names).sort_values()
        return pd.concat([coefs.head(top_k), coefs.tail(top_k)])

    matrix = pipeline[:-1].transform(texts)
    contribs = model.get_booster().predict(xgb.DMatrix(matrix), pred_contribs=True)[:, :-1]
    mean_abs = np.abs(contribs).mean(axis=0)
    present = matrix.toarray() != 0 if hasattr(matrix, "toarray") else matrix != 0
    with np.errstate(invalid="ignore"):
        signed = np.where(present.any(axis=0), (contribs * present).sum(0) / present.sum(0), 0)
    top = np.argsort(mean_abs)[::-1][: 2 * top_k]
    return pd.Series(np.sign(signed[top]) * mean_abs[top], index=names[top])


def train(name: str, data_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Entraîne un modèle classique, le sauvegarde et enregistre le run dans MLflow."""
    data_config = data_config or load_config("data")
    config = load_config(name)
    seed = data_config["seed"]
    train_df, val_df = load_split(data_config, "train"), load_split(data_config, "val")
    x_train, y_train = train_df["text"].tolist(), train_df["label"].to_numpy()
    x_val, y_val = val_df["text"].tolist(), val_df["label"].to_numpy()

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    out_dir = MODELS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"model_family": "classical", "model": name})
        mlflow.log_params(_flatten({k: v for k, v in config.items() if k != "cv"}))

        cv = config["cv"]
        search = GridSearchCV(
            build(name, config, y_train, seed),
            param_grid=cv["grid"],
            scoring=["f1", "recall", "precision", "roc_auc"],
            refit=cv.get("scoring", "f1"),
            cv=StratifiedKFold(n_splits=cv["folds"], shuffle=True, random_state=seed),
            n_jobs=1 if name == "xgboost" else -1,
            verbose=1,
        )
        start = time.perf_counter()
        search.fit(x_train, y_train)
        search_seconds = time.perf_counter() - start

        best = search.best_index_
        results = search.cv_results_
        cv_metrics = {
            f"cv_{m}_{stat}": float(results[f"{stat}_test_{m}"][best])
            for m in ("f1", "recall", "precision", "roc_auc")
            for stat in ("mean", "std")
        }
        pd.DataFrame(results).to_csv(out_dir / "cv_results.csv", index=False)
        mlflow.log_params({f"best.{k}": v for k, v in search.best_params_.items()})
        mlflow.log_metrics(cv_metrics)
        logger.info(
            "%s : meilleurs paramètres %s, F1 CV %.4f ± %.4f",
            name,
            search.best_params_,
            cv_metrics["cv_f1_mean"],
            cv_metrics["cv_f1_std"],
        )

        pipeline: Pipeline = search.best_estimator_
        refit_seconds = float(search.refit_time_)
        val_scores = pipeline.predict_proba(x_val)[:, 1]
        metrics = {
            **validation_report(y_val, val_scores, pipeline.predict_proba, x_val),
            "train_seconds": refit_seconds,
            "search_seconds": search_seconds,
        }
        threshold = metrics["val_threshold"]
        val_metrics = {
            k.removeprefix("val_"): v for k, v in metrics.items() if k.startswith("val_")
        }
        latency = metrics["latency_ms_median"]
        mlflow.log_metrics(metrics)

        figures = out_dir / "figures"
        figures.mkdir(exist_ok=True)
        mlflow.log_artifact(
            str(
                confusion_matrix_plot(
                    val_metrics,
                    f"{name} - validation (seuil {threshold:.2f})",
                    figures / "confusion_matrix_val.png",
                )
            )
        )
        weights = explain(name, pipeline, x_val)
        weights.rename("weight").to_csv(out_dir / "top_features.csv")
        xlabel = "coefficient" if name == "logreg" else "importance SHAP moyenne (signe = effet)"
        mlflow.log_artifact(
            str(
                importance_plot(
                    weights,
                    f"{name} : features les plus influentes",
                    xlabel,
                    figures / "top_features.png",
                )
            )
        )
        mlflow.log_artifact(str(out_dir / "top_features.csv"))
        mlflow.log_artifact(str(out_dir / "cv_results.csv"))

        joblib.dump(pipeline, out_dir / "model.joblib")
        summary = {
            "model": name,
            "best_params": search.best_params_,
            "threshold": threshold,
            **cv_metrics,
            **metrics,
            "mlflow_run_id": mlflow.active_run().info.run_id,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
        save_run_summary(summary)
        mlflow.log_artifact(str(out_dir / "summary.json"))
        # cloudpickle : le format skops par défaut met plusieurs minutes sur un vocabulaire
        # TF-IDF de 100 000 entrées. Dépendances explicites pour éviter leur inférence.
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="cloudpickle",
            pip_requirements=[
                f"scikit-learn=={sklearn.__version__}",
                f"xgboost=={xgb.__version__}",
                "phishbench",
            ],
        )
        logger.info(
            "%s : F1 val %.4f (seuil %.3f), rappel %.4f, latence %.2f ms",
            name,
            val_metrics["f1"],
            threshold,
            val_metrics["recall"],
            latency,
        )
    return summary


def save_run_summary(summary: dict[str, Any]) -> Path:
    """Écrit le résumé d'un run dans `reports/runs/<modèle>.json` (versionné)."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{summary['model']}.json"
    path.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    return path


def _cv(summary: dict[str, Any]) -> str:
    if "cv_f1_mean" not in summary:
        return "-"
    return f"{summary['cv_f1_mean']:.4f} ± {summary['cv_f1_std']:.4f}"


def write_validation_table(path: Path = PROJECT_ROOT / "reports" / "validation_results.md") -> Path:
    """Tableau des résultats sur la validation, à partir des résumés de `reports/runs/`."""
    rows = []
    for summary_path in sorted(RUNS_DIR.glob("*.json")):
        s = json.loads(summary_path.read_text())
        rows.append(
            f"| {s['model']} | {s['val_f1']:.4f} | {s['val_precision']:.4f} | "
            f"{s['val_recall']:.4f} | {s['val_roc_auc']:.4f} | {s['val_pr_auc']:.4f} | "
            f"{_cv(s)} | {s['threshold']:.3f} | "
            f"{s['latency_ms_median']:.2f} ms | {s['train_seconds']:.0f} s |"
        )
    header = (
        "# Résultats sur la validation\n\n"
        "Généré par `make train`. Le seuil de décision est choisi sur la validation "
        "(F1 maximal) : ces scores sont donc légèrement optimistes. Les chiffres de référence "
        "seront ceux du test gelé (phase 5).\n\n"
        "| Modèle | F1 | Précision | Rappel | ROC-AUC | PR-AUC | F1 CV (train, 5 plis) "
        "| Seuil | Latence / email | Entraînement |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    return path
