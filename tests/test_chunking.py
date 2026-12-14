import numpy as np
import pytest

from phishbench.models.chunking import aggregate_chunk_scores


def test_max_aggregation_flags_email_if_any_chunk_is_suspicious() -> None:
    scores = aggregate_chunk_scores([0, 0, 0, 1], [0.1, 0.9, 0.2, 0.3], n_emails=2)
    assert np.allclose(scores, [0.9, 0.3])


def test_mean_aggregation() -> None:
    scores = aggregate_chunk_scores([0, 0, 1], [0.2, 0.4, 0.5], n_emails=2, how="mean")
    assert np.allclose(scores, [0.3, 0.5])


def test_single_chunk_per_email_is_identity() -> None:
    raw = [0.1, 0.7, 0.4]
    assert np.allclose(aggregate_chunk_scores([0, 1, 2], raw, n_emails=3), raw)


def test_rejects_emails_without_chunks_and_unknown_aggregation() -> None:
    with pytest.raises(ValueError):
        aggregate_chunk_scores([0, 0], [0.1, 0.2], n_emails=2)
    with pytest.raises(ValueError):
        aggregate_chunk_scores([0], [0.1], n_emails=1, how="median")
    with pytest.raises(ValueError):
        aggregate_chunk_scores([0, 1], [0.1], n_emails=2)
