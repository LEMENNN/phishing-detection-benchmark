import pytest

from phishbench.evaluation.metrics import (
    best_f1_threshold,
    classification_metrics,
    median_latency_ms,
)


def test_perfect_predictions() -> None:
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["f1"] == m["precision"] == m["recall"] == m["roc_auc"] == 1.0
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 0, 0, 2)


def test_threshold_changes_predictions() -> None:
    y, scores = [0, 1, 1], [0.4, 0.45, 0.9]
    assert classification_metrics(y, scores, 0.5)["recall"] == pytest.approx(0.5)
    assert classification_metrics(y, scores, 0.42)["recall"] == 1.0


def test_best_f1_threshold_separates_classes() -> None:
    y, scores = [0, 0, 0, 1, 1], [0.1, 0.2, 0.3, 0.35, 0.9]
    threshold = best_f1_threshold(y, scores)
    assert 0.3 < threshold <= 0.35
    assert classification_metrics(y, scores, threshold)["f1"] == 1.0


def test_median_latency_is_positive() -> None:
    latency = median_latency_ms(lambda texts: [len(t) for t in texts], ["a", "bb", "ccc"], n=3)
    assert latency >= 0
