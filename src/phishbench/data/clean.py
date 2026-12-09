"""Nettoyage : emails vides, doublons exacts, quasi-doublons et étiquettes contradictoires.

Les doublons entre train et test gonflent les scores : ils sont retirés ici, avant tout découpage.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from datasketch import MinHash, MinHashLSH

from phishbench.config import resolve_path

logger = logging.getLogger(__name__)

_NON_ALNUM = re.compile(r"[^0-9a-z]+")
# Ligne de CSV collée dans une cellule (`0,"Subject: ...`) : un seul « email » qui en contient
# des milliers d'autres, dont certains finiraient dans le test.
_EMBEDDED_CSV_RECORD = re.compile(r"(?:^|\n)\d+,\"")


def normalize_text(text: str) -> str:
    """Forme canonique d'un email : minuscules, ponctuation et espaces écrasés.

    Deux emails de même forme canonique sont considérés comme des quasi-doublons.
    """
    return _NON_ALNUM.sub(" ", text.lower()).strip()


def email_id(normalized: str) -> str:
    """Identifiant stable d'un email, dérivé de son contenu normalisé."""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _minhash(text: str, shingle_size: int, num_perm: int) -> MinHash:
    words = text.split()
    n = max(1, len(words) - shingle_size + 1)
    shingles = {" ".join(words[i : i + shingle_size]) for i in range(n)}
    signature = MinHash(num_perm=num_perm, seed=1)
    signature.update_batch([s.encode("utf-8") for s in shingles])
    return signature


def similar_clusters(
    texts: list[str], threshold: float = 0.8, shingle_size: int = 5, num_perm: int = 128
) -> list[int]:
    """Regroupe les textes quasi identiques (MinHash + LSH, similarité de Jaccard).

    Renvoie, pour chaque texte, l'indice du premier texte de son groupe. Les groupes sont
    transitifs (union-find) : si A ressemble à B et B à C, les trois sont regroupés.
    """
    parent = list(range(len(texts)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for i, text in enumerate(texts):
        signature = _minhash(text, shingle_size, num_perm)
        for j in lsh.query(signature):
            a, b = find(i), find(j)
            parent[max(a, b)] = min(a, b)
        lsh.insert(i, signature)
    return [find(i) for i in range(len(texts))]


@dataclass
class CleaningReport:
    """Nombre de lignes retirées à chaque étape (`n_raw` = somme des retraits + `n_clean`)."""

    n_raw: int
    n_empty: int
    n_malformed: int
    n_exact_duplicates: int
    n_normalized_duplicates: int
    n_similar_duplicates: int
    n_conflicting_labels: int
    n_clean: int
    n_phishing: int
    n_legitimate: int


def load_raw(path: Path, text_column: str, label_column: str, positive_label: str) -> pd.DataFrame:
    """Lit le CSV brut et renvoie un DataFrame `text`, `label` (1 = phishing)."""
    raw = pd.read_csv(path)
    labels = raw[label_column]
    if positive_label not in set(labels):
        raise ValueError(f"Étiquette positive {positive_label!r} absente de {path}")
    return pd.DataFrame(
        {
            "text": raw[text_column],
            "label": (labels == positive_label).astype(int),
            "label_missing": labels.isna(),
        }
    )


def is_malformed(text: str) -> bool:
    """Vrai si le texte contient des enregistrements CSV imbriqués (erreur d'export du dataset)."""
    return _EMBEDDED_CSV_RECORD.search(text) is not None


def clean(
    df: pd.DataFrame,
    similarity_threshold: float = 0.8,
    shingle_size: int = 5,
    num_perm: int = 128,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Retire vides, lignes mal formées, doublons, quasi-doublons et étiquettes contradictoires.

    `df` doit contenir les colonnes `text` et `label`. Renvoie un DataFrame
    `email_id`, `text`, `label` trié par `email_id`, et le rapport de nettoyage.
    """
    n_raw = len(df)
    df = df[df["text"].notna() & df["text"].astype(str).str.strip().ne("")]
    if "label_missing" in df:
        df = df[~df["label_missing"]].drop(columns="label_missing")
    n_empty = n_raw - len(df)

    malformed = df["text"].map(is_malformed)
    n_malformed = int(malformed.sum())
    df = df[~malformed]

    before = len(df)
    df = df.drop_duplicates(subset=["text", "label"])
    n_exact = before - len(df)

    df = df.assign(normalized=df["text"].map(normalize_text))
    df = df[df["normalized"].ne("")]

    # Même texte normalisé avec deux étiquettes différentes : impossible de savoir
    # laquelle est juste, on retire tout le groupe.
    labels_per_text = df.groupby("normalized")["label"].transform("nunique")
    conflicting = labels_per_text > 1
    n_conflicting = int(conflicting.sum())
    df = df[~conflicting]

    before = len(df)
    df = df.drop_duplicates(subset="normalized")
    n_normalized = before - len(df)

    # Ordre fixe avant MinHash : le représentant gardé dans chaque groupe est déterministe.
    df = df.assign(email_id=df["normalized"].map(email_id)).sort_values("email_id")
    clusters = similar_clusters(
        df["normalized"].tolist(), similarity_threshold, shingle_size, num_perm
    )
    keep = [cluster == i for i, cluster in enumerate(clusters)]
    n_similar = len(df) - sum(keep)
    df = df[keep].loc[:, ["email_id", "text", "label"]].reset_index(drop=True)
    report = CleaningReport(
        n_raw=n_raw,
        n_empty=n_empty,
        n_malformed=n_malformed,
        n_exact_duplicates=n_exact,
        n_normalized_duplicates=n_normalized,
        n_similar_duplicates=n_similar,
        n_conflicting_labels=n_conflicting,
        n_clean=len(df),
        n_phishing=int(df["label"].sum()),
        n_legitimate=int((df["label"] == 0).sum()),
    )
    return df, report


def run(config: dict[str, Any]) -> pd.DataFrame:
    """Nettoie le CSV brut et écrit `emails.parquet` et le rapport de nettoyage."""
    dataset, paths = config["dataset"], config["paths"]
    raw = load_raw(
        resolve_path(paths["raw_file"]),
        dataset["text_column"],
        dataset["label_column"],
        dataset["positive_label"],
    )
    df, report = clean(raw, **config.get("dedup", {}))

    out = resolve_path(paths["processed_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    resolve_path(paths["cleaning_report"]).write_text(
        json.dumps(asdict(report), indent=2) + "\n", encoding="utf-8"
    )
    for key, value in asdict(report).items():
        logger.info("%-22s %6d", key, value)
    return df
