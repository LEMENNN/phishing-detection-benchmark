from pathlib import Path

import numpy as np
import pytest

from phishbench.evaluation import final, report
from phishbench.evaluation.subsample import save_predictions


@pytest.fixture
def predictions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(final, "PREDICTIONS_ROOT", tmp_path)
    rng = np.random.default_rng(0)
    labels = np.array([0] * 60 + [1] * 40)
    good = np.clip(labels * 0.8 + rng.normal(0.1, 0.1, 100), 0, 1)
    noisy = np.clip(labels * 0.4 + rng.uniform(0, 0.6, 100), 0, 1)
    ids = [f"id{i}" for i in range(100)]
    for set_name in final.SETS:
        meta_cpu = {"threshold": 0.5, "latency_ms_median": 1.0, "hardware": "cpu"}
        meta_gpu = {"threshold": 0.5, "latency_ms_median": 1200.0, "hardware": "gpu"}
        if not set_name.endswith("500"):
            save_predictions("logreg", ids, labels, good, meta_cpu, directory=tmp_path / set_name)
        else:
            save_predictions(
                "qwen3-4b-strict-zeroshot",
                ids,
                labels,
                noisy,
                meta_gpu,
                directory=tmp_path / set_name,
            )
            if set_name == "test500":
                save_predictions(
                    "logreg", ids, labels, good, meta_cpu, directory=tmp_path / set_name
                )
    return tmp_path


def test_metrics_include_false_alarm_rate(predictions: Path) -> None:
    rows = report.metrics_for("test")
    assert set(rows) == {"logreg"}
    r = rows["logreg"]
    assert r["fp_rate"] == pytest.approx(r["fp"] / (r["fp"] + r["tn"]))
    assert r["n"] == 100


def test_main_table_lists_models_in_fixed_order(predictions: Path) -> None:
    table = report.main_table("test500", "Titre")
    lines = [
        line
        for line in table.splitlines()
        if line.startswith("| ") and "Modèle" not in line and "---" not in line
    ]
    assert lines[0].startswith("| TF-IDF + régression logistique")
    assert lines[1].startswith("| qwen3 4B zero-shot")
    assert "1,2 s (GPU)" in table
    assert "100 emails." in table


def test_generalization_table_combines_full_and_sampled_sets(predictions: Path) -> None:
    table = report.generalization_table()
    assert "TF-IDF + régression logistique" in table
    assert "qwen3 4B zero-shot" in table


def test_write_report_creates_figures(
    predictions: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    monkeypatch.setattr(report, "FIGURES", out)
    monkeypatch.setattr(report, "RESULTS_PATH", out / "results.md")
    path = report.write_report()
    assert path.read_text(encoding="utf-8").startswith("# Résultats finaux")
    for figure in ("pr_curves_test500.png", "f1_vs_latency_test500.png", "generalization.png"):
        assert (out / figure).stat().st_size > 0


def test_unknown_set_raises() -> None:
    with pytest.raises(ValueError):
        final.load_set("train")
