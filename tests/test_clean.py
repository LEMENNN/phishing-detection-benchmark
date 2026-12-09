import pandas as pd

from phishbench.data.clean import (
    clean,
    email_id,
    is_malformed,
    normalize_text,
    similar_clusters,
)


def make_df(rows: list[tuple[str | None, int]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["text", "label"])


def test_normalize_text_collapses_case_punctuation_and_spaces() -> None:
    assert normalize_text("  Click HERE!!\n\nNow ") == "click here now"
    assert normalize_text("Click here, now.") == normalize_text("click   here now")


def test_email_id_is_stable() -> None:
    assert email_id("hello world") == email_id("hello world")
    assert len(email_id("hello world")) == 16


def test_removes_empty_texts() -> None:
    df, report = clean(make_df([(None, 0), ("   ", 1), ("", 0), ("real email", 1)]))
    assert list(df["text"]) == ["real email"]
    assert report.n_empty == 3


def test_detects_embedded_csv_records() -> None:
    assert is_malformed('0,"Subject: hello world')
    assert is_malformed('first email\n12,"Subject: second email')
    assert not is_malformed("we paid 1,000 dollars")


def test_removes_malformed_rows() -> None:
    df, report = clean(make_df([('0,"Subject: a\n1,"Subject: b', 0), ("ok", 1)]))
    assert list(df["text"]) == ["ok"]
    assert report.n_malformed == 1


def test_removes_exact_and_near_duplicates() -> None:
    df, report = clean(
        make_df([("Win money now", 1), ("Win money now", 1), ("win  MONEY now!", 1), ("hi", 0)])
    )
    assert len(df) == 2
    assert report.n_exact_duplicates == 1
    assert report.n_normalized_duplicates == 1


BASE = " ".join(f"word{i}" for i in range(200))


def test_similar_clusters_groups_near_identical_texts() -> None:
    edited = BASE.replace("word100", "changed")
    unrelated = " ".join(f"other{i}" for i in range(200))
    assert similar_clusters([BASE, edited, unrelated]) == [0, 0, 2]


def test_removes_similar_duplicates() -> None:
    edited = BASE.replace("word100", "changed")
    df, report = clean(make_df([(BASE, 1), (edited, 1), ("short and different", 0)]))
    assert len(df) == 2
    assert report.n_similar_duplicates == 1


def test_drops_texts_with_conflicting_labels() -> None:
    df, report = clean(make_df([("same text", 1), ("Same text.", 0), ("other", 0)]))
    assert list(df["text"]) == ["other"]
    assert report.n_conflicting_labels == 2


def test_report_counts_add_up() -> None:
    rows = [
        ("a b", 1),
        ("a b", 1),
        ("A, b", 1),
        ("c", 0),
        ("C", 1),
        (None, 0),
        ("d", 0),
        ('0,"x', 0),
    ]
    df, r = clean(make_df(rows))
    removed = (
        r.n_empty
        + r.n_malformed
        + r.n_exact_duplicates
        + r.n_normalized_duplicates
        + r.n_similar_duplicates
        + r.n_conflicting_labels
    )
    assert r.n_raw == removed + r.n_clean == len(rows)
    assert r.n_clean == len(df) == r.n_phishing + r.n_legitimate


def test_output_ids_are_unique_and_sorted() -> None:
    df, _ = clean(make_df([(f"email number {i}", i % 2) for i in range(50)]))
    assert df["email_id"].is_unique
    assert df["email_id"].is_monotonic_increasing
