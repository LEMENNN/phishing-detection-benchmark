from pathlib import Path

import pandas as pd

from phishbench.data.external import load_raw, remove_seen

BASE = " ".join(f"word{i}" for i in range(200))


def test_remove_seen_drops_exact_and_near_copies() -> None:
    reference = [BASE, "a completely different email about lunch"]
    candidates = pd.DataFrame(
        {
            "text": [
                BASE.upper() + "!!",  # même texte normalisé
                BASE.replace("word100", "changed"),  # quasi-copie
                " ".join(f"other{i}" for i in range(200)),  # nouvel email
            ],
            "label": [1, 1, 0],
        }
    )
    kept, n_seen = remove_seen(candidates, reference)
    assert n_seen == 2
    assert kept["text"].str.startswith("other0").all()


def test_load_raw_joins_subject_and_body_and_drops_subjects(tmp_path: Path) -> None:
    csv = tmp_path / "corpus.csv"
    pd.DataFrame(
        {
            "subject": ["Verify your account", "FOLDER DATA", None],
            "body": ["Click here", "internal", "Lunch at noon?"],
            "label": [1, 1, 0],
        }
    ).to_csv(csv, index=False)
    df = load_raw(csv, drop_subjects=["FOLDER DATA"])
    assert df["text"].tolist() == ["Verify your account\nClick here", "Lunch at noon?"]
    assert df["label"].tolist() == [1, 0]
