import numpy as np
import pytest

from phishbench.config import load_config
from phishbench.models.classical import build, feature_names

PHISH = ["verify your account now http://bad.com", "click here to claim your free prize $ 100"]
LEGIT = ["meeting notes attached for tomorrow", "thanks for the draft, see comments below"]
TEXTS = (PHISH + LEGIT) * 10
LABELS = np.array(([1] * len(PHISH) + [0] * len(LEGIT)) * 10)


def small_config(name: str) -> dict:
    config = load_config(name)
    config["tfidf"] = {**config["tfidf"], "min_df": 1, "max_df": 1.0}
    if name == "xgboost":
        config["model"] = {**config["model"], "n_estimators": 10, "max_depth": 2}
    return config


@pytest.mark.parametrize("name", ["logreg", "xgboost"])
def test_pipeline_fits_and_predicts_probabilities(name: str) -> None:
    pipeline = build(name, small_config(name), LABELS).fit(TEXTS, LABELS)
    proba = pipeline.predict_proba(["claim your free prize now", "see the attached notes"])
    assert proba.shape == (2, 2)
    assert np.allclose(proba.sum(axis=1), 1)
    assert proba[0, 1] > proba[1, 1]


def test_xgboost_uses_text_and_handcrafted_features() -> None:
    pipeline = build("xgboost", small_config("xgboost"), LABELS).fit(TEXTS, LABELS)
    names = list(feature_names(pipeline))
    assert "feat__n_links" in names
    assert "verify" in names


def test_scale_pos_weight_auto() -> None:
    pipeline = build("xgboost", small_config("xgboost"), np.array([0, 0, 0, 1]))
    assert pipeline.named_steps["model"].get_params()["scale_pos_weight"] == pytest.approx(3.0)


def test_unknown_model_raises() -> None:
    with pytest.raises(ValueError):
        build("svm", {}, LABELS)
