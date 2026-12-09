"""Baselines de ML classique : TF-IDF + régression logistique, et XGBoost."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from phishbench.features.handcrafted import FEATURE_NAMES, extract_frame


class HandcraftedFeatures(BaseEstimator, TransformerMixin):
    """Transformer scikit-learn autour de `features.handcrafted`."""

    def fit(self, X: Any, y: Any = None) -> HandcraftedFeatures:  # noqa: N803
        return self

    def transform(self, X: Any) -> np.ndarray:  # noqa: N803
        return extract_frame(list(X)).to_numpy()

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array([f"feat__{name}" for name in FEATURE_NAMES], dtype=object)


def _tfidf(params: dict[str, Any]) -> TfidfVectorizer:
    params = {**params, "ngram_range": tuple(params.get("ngram_range", (1, 1)))}
    return TfidfVectorizer(lowercase=True, dtype=np.float32, **params)


def build_logreg(config: dict[str, Any], seed: int = 42) -> Pipeline:
    """TF-IDF (mots + bigrammes) puis régression logistique pondérée."""
    return Pipeline(
        [
            ("tfidf", _tfidf(config["tfidf"])),
            ("model", LogisticRegression(random_state=seed, **config["model"])),
        ]
    )


def build_xgboost(config: dict[str, Any], y_train: Any, seed: int = 42) -> Pipeline:
    """TF-IDF + features construites, puis XGBoost."""
    model_params = dict(config["model"])
    if model_params.get("scale_pos_weight") == "auto":
        y = np.asarray(y_train)
        model_params["scale_pos_weight"] = float((y == 0).sum() / max((y == 1).sum(), 1))

    transformers: list[tuple[str, Any, Any]] = [("tfidf", _tfidf(config["tfidf"]), "text")]
    if config.get("use_handcrafted_features", True):
        transformers.append(("feat", HandcraftedFeatures(), "text"))
    features = ColumnTransformer(
        transformers, sparse_threshold=1.0, verbose_feature_names_out=False
    )
    return Pipeline(
        [
            ("to_frame", FunctionTransformer(_to_frame)),
            ("features", features),
            ("model", XGBClassifier(random_state=seed, n_jobs=-1, **model_params)),
        ]
    )


def _to_frame(texts: Any) -> pd.DataFrame:
    return pd.DataFrame({"text": list(texts)})


def build(name: str, config: dict[str, Any], y_train: Any, seed: int = 42) -> Pipeline:
    """Construit le pipeline d'un modèle classique à partir de sa config."""
    if name == "logreg":
        return build_logreg(config, seed)
    if name == "xgboost":
        return build_xgboost(config, y_train, seed)
    raise ValueError(f"Modèle classique inconnu : {name}")


def feature_names(pipeline: Pipeline) -> np.ndarray:
    """Noms des colonnes vues par le modèle final du pipeline."""
    step = "features" if "features" in pipeline.named_steps else "tfidf"
    return pipeline.named_steps[step].get_feature_names_out()
