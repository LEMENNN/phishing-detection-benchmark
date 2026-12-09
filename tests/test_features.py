import pytest

from phishbench.features.handcrafted import FEATURE_NAMES, extract, extract_frame


def features(text: str) -> dict[str, float]:
    return dict(zip(FEATURE_NAMES, extract(text), strict=True))


def test_counts_links_and_distinct_domains() -> None:
    f = features("see http://a.com/x and https://b.org and www.a.com again")
    assert f["n_links"] == 3
    assert f["n_domains"] == 2


def test_handles_tokenized_urls() -> None:
    f = features("click http : / / www . paypa1 . com / login")
    assert f["n_links"] == 1
    assert f["n_domains"] == 1


def test_urgency_money_and_exclamations() -> None:
    f = features("URGENT! Verify your account now!! Win $ 500 or 1,000 dollars")
    assert f["urgency_words"] >= 3
    assert f["money_amounts"] == 2
    assert f["exclamation_marks"] == 3


def test_uppercase_ratio_and_empty_text() -> None:
    assert features("ABcd")["uppercase_ratio"] == pytest.approx(0.5)
    assert features("")["uppercase_ratio"] == 0.0
    assert features("")["n_words"] == 0


def test_extract_frame_shape() -> None:
    frame = extract_frame(["a", "b http://x.com"])
    assert list(frame.columns) == FEATURE_NAMES
    assert frame.shape == (2, len(FEATURE_NAMES))
    assert extract_frame([]).shape == (0, len(FEATURE_NAMES))
