"""Corpus de généralisation : téléchargement, nettoyage et retrait des emails déjà vus.

Un corpus externe n'est un vrai test de généralisation que s'il ne contient aucun email du
dataset principal. Les emails identiques ou quasi identiques (même normalisation et même
MinHash que la déduplication de la phase 1) à un email du dataset principal, toutes parties
confondues, sont donc retirés avant l'évaluation.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from datasketch import MinHashLSH
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

from phishbench.config import load_config, resolve_path
from phishbench.data.clean import _minhash, clean, normalize_text

logger = logging.getLogger(__name__)


def download(name: str, config: dict[str, Any]) -> Path:
    """Télécharge le CSV d'un corpus à la révision figée du miroir."""
    spec = config["datasets"][name]
    target = resolve_path(config["raw_dir"]) / spec["file"]
    if not target.exists():
        cached = hf_hub_download(
            config["repo_id"], spec["file"], repo_type="dataset", revision=config["revision"]
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
    return target


def load_raw(path: Path, drop_subjects: list[str] | None = None) -> pd.DataFrame:
    """Lit un CSV du corpus : texte = objet + corps, comme les emails du dataset principal."""
    raw = pd.read_csv(path)
    if drop_subjects:
        raw = raw[~raw["subject"].fillna("").str.strip().isin(drop_subjects)]
    text = (raw["subject"].fillna("") + "\n" + raw["body"].fillna("")).str.strip()
    return pd.DataFrame({"text": text, "label": raw["label"].astype(int)})


def remove_seen(
    df: pd.DataFrame,
    reference_texts: list[str],
    threshold: float = 0.8,
    shingle_size: int = 5,
    num_perm: int = 128,
) -> tuple[pd.DataFrame, int]:
    """Retire les emails identiques ou quasi identiques à un email de référence."""
    reference_norm = [normalize_text(t) for t in reference_texts]
    exact = set(reference_norm)
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    for i, text in enumerate(reference_norm):
        lsh.insert(str(i), _minhash(text, shingle_size, num_perm))

    keep = []
    for text in df["text"]:
        norm = normalize_text(text)
        seen = norm in exact or bool(lsh.query(_minhash(norm, shingle_size, num_perm)))
        keep.append(not seen)
    return df[keep].reset_index(drop=True), len(df) - sum(keep)


def prepare(name: str, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Prépare un corpus externe et écrit `data/processed/external/<nom>.parquet`.

    Étapes : nettoyage identique à la phase 1, retrait des emails déjà vus, puis
    sous-échantillon stratifié éventuel (graine fixe).
    """
    config = config or load_config("external")
    data_config = load_config("data")
    dedup = data_config.get("dedup", {})
    spec = config["datasets"][name]

    raw = load_raw(download(name, config), spec.get("drop_subjects"))
    cleaned, report = clean(raw, **dedup)
    reference = pd.read_parquet(resolve_path(data_config["paths"]["processed_file"]))
    unseen, n_seen = remove_seen(
        cleaned,
        reference["text"].tolist(),
        dedup.get("similarity_threshold", 0.8),
        dedup.get("shingle_size", 5),
        dedup.get("num_perm", 128),
    )

    sample = spec.get("sample")
    if sample and sample < len(unseen):
        unseen, _ = train_test_split(
            unseen, train_size=sample, stratify=unseen["label"], random_state=data_config["seed"]
        )
    unseen = unseen.sort_values("email_id").reset_index(drop=True)

    summary = {
        "dataset": name,
        "file": spec["file"],
        "n_raw": report.n_raw,
        "n_after_cleaning": report.n_clean,
        "n_seen_in_main_dataset": n_seen,
        "n_final": len(unseen),
        "n_phishing": int(unseen["label"].sum()),
        "n_legitimate": int((unseen["label"] == 0).sum()),
    }
    out = resolve_path(config["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    unseen.to_parquet(out / f"{name}.parquet", index=False)
    splits = resolve_path(data_config["paths"]["splits_dir"])
    (splits / f"external_{name}.txt").write_text("\n".join(unseen["email_id"]) + "\n")
    (splits / f"external_{name}_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("%s : %s", name, summary)
    return unseen


def load(name: str, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Corpus externe préparé (le prépare au premier appel)."""
    config = config or load_config("external")
    path = resolve_path(config["processed_dir"]) / f"{name}.parquet"
    return pd.read_parquet(path) if path.exists() else prepare(name, config)
