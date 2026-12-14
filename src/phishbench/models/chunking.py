"""Agrégation des scores par morceau (chunk) en un score par email. Sans dépendance à torch."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

AGGREGATIONS = ("max", "mean")


def aggregate_chunk_scores(
    email_index: Sequence[int], chunk_scores: Sequence[float], n_emails: int, how: str = "max"
) -> np.ndarray:
    """Score de chaque email à partir des scores de ses morceaux.

    `email_index[i]` est l'email auquel appartient le morceau `i`. Avec `max`, un email est
    suspect dès qu'un de ses morceaux l'est (un lien piégé en fin d'email suffit).
    """
    if how not in AGGREGATIONS:
        raise ValueError(f"Agrégation inconnue : {how}. Choix : {AGGREGATIONS}")
    index = np.asarray(email_index, dtype=np.int64)
    scores = np.asarray(chunk_scores, dtype=np.float64)
    if index.shape != scores.shape:
        raise ValueError("email_index et chunk_scores doivent avoir la même longueur.")
    counts = np.bincount(index, minlength=n_emails)
    if (counts == 0).any():
        raise ValueError("Chaque email doit avoir au moins un morceau.")
    if how == "max":
        out = np.full(n_emails, -np.inf)
        np.maximum.at(out, index, scores)
        return out
    return np.bincount(index, weights=scores, minlength=n_emails) / counts
