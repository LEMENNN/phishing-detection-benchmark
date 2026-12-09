from pathlib import Path

import pandas as pd
import pytest

from phishbench.config import load_config, resolve_path
from phishbench.data.clean import clean
from phishbench.data.split import SPLITS, read_split_ids, split

CONFIG = load_config("data")
SPLITS_DIR = resolve_path(CONFIG["paths"]["splits_dir"])


@pytest.fixture
def emails() -> pd.DataFrame:
    rows = [(f"email {i} " + "x" * (i % 7), int(i % 3 == 0)) for i in range(1000)]
    df, _ = clean(pd.DataFrame(rows, columns=["text", "label"]))
    return df


def test_split_has_no_overlap_and_covers_everything(emails: pd.DataFrame) -> None:
    parts = split(emails, 0.7, 0.15, 0.15, seed=42)
    ids = [set(parts[name]["email_id"]) for name in SPLITS]
    assert all(a.isdisjoint(b) for i, a in enumerate(ids) for b in ids[i + 1 :])
    assert set().union(*ids) == set(emails["email_id"])


def test_split_is_stratified(emails: pd.DataFrame) -> None:
    parts = split(emails, 0.7, 0.15, 0.15, seed=42)
    rate = emails["label"].mean()
    for part in parts.values():
        assert part["label"].mean() == pytest.approx(rate, abs=0.02)


def test_split_is_deterministic_and_order_independent(emails: pd.DataFrame) -> None:
    a = split(emails, 0.7, 0.15, 0.15, seed=42)
    b = split(emails.sample(frac=1, random_state=0), 0.7, 0.15, 0.15, seed=42)
    for name in SPLITS:
        assert sorted(a[name]["email_id"]) == sorted(b[name]["email_id"])


def test_split_rejects_bad_ratios(emails: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        split(emails, 0.7, 0.2, 0.2, seed=42)


# --- Vérifications sur les index versionnés dans Git (le test set gelé) ---


def _committed_ids() -> dict[str, list[str]]:
    return {name: read_split_ids(SPLITS_DIR, name) for name in SPLITS}


def test_committed_splits_exist() -> None:
    for name in SPLITS:
        assert (SPLITS_DIR / f"{name}.txt").is_file()


def test_committed_splits_do_not_overlap() -> None:
    ids = _committed_ids()
    for name, values in ids.items():
        assert len(values) == len(set(values)), f"doublon dans {name}"
    assert set(ids["train"]).isdisjoint(ids["val"])
    assert set(ids["train"]).isdisjoint(ids["test"])
    assert set(ids["val"]).isdisjoint(ids["test"])


def test_committed_split_proportions() -> None:
    ids = _committed_ids()
    total = sum(len(v) for v in ids.values())
    for name in SPLITS:
        assert len(ids[name]) / total == pytest.approx(CONFIG["split"][name], abs=0.005)


PROCESSED = resolve_path(CONFIG["paths"]["processed_file"])


@pytest.mark.skipif(not Path(PROCESSED).exists(), reason="lancer `make data` d'abord")
def test_committed_splits_match_processed_data() -> None:
    df = pd.read_parquet(PROCESSED)
    ids = _committed_ids()
    assert set().union(*map(set, ids.values())) == set(df["email_id"])
