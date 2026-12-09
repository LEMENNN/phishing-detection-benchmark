"""Découpage stratifié train / validation / test, à graine fixe.

Les fichiers d'index (`data/splits/*.txt`, un `email_id` par ligne) sont versionnés dans Git :
le test set est gelé une fois pour toutes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from phishbench.config import resolve_path

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def split(
    df: pd.DataFrame, train: float, val: float, test: float, seed: int
) -> dict[str, pd.DataFrame]:
    """Découpe `df` en trois parties stratifiées sur `label`."""
    if abs(train + val + test - 1.0) > 1e-9:
        raise ValueError("Les proportions train/val/test doivent sommer à 1.")
    df = df.sort_values("email_id").reset_index(drop=True)
    train_df, rest = train_test_split(df, train_size=train, stratify=df["label"], random_state=seed)
    val_df, test_df = train_test_split(
        rest, train_size=val / (val + test), stratify=rest["label"], random_state=seed
    )
    return {"train": train_df, "val": val_df, "test": test_df}


def save_splits(splits: dict[str, pd.DataFrame], splits_dir: Path) -> None:
    """Écrit un fichier d'index trié par partie."""
    splits_dir.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        ids = sorted(part["email_id"])
        (splits_dir / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        logger.info(
            "%-5s %6d emails, %.1f %% phishing", name, len(part), 100 * part["label"].mean()
        )


def read_split_ids(splits_dir: Path, name: str) -> list[str]:
    """Lit les `email_id` d'une partie."""
    return (splits_dir / f"{name}.txt").read_text(encoding="utf-8").split()


def load_split(config: dict[str, Any], name: str) -> pd.DataFrame:
    """Renvoie les emails d'une partie (`train`, `val` ou `test`)."""
    if name not in SPLITS:
        raise ValueError(f"Partie inconnue : {name}. Choix : {SPLITS}")
    paths = config["paths"]
    df = pd.read_parquet(resolve_path(paths["processed_file"]))
    ids = read_split_ids(resolve_path(paths["splits_dir"]), name)
    return df.set_index("email_id").loc[ids].reset_index()


def run(config: dict[str, Any], df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Découpe les données nettoyées et sauvegarde les index."""
    ratios = config["split"]
    splits = split(df, ratios["train"], ratios["val"], ratios["test"], config["seed"])
    save_splits(splits, resolve_path(config["paths"]["splits_dir"]))
    return splits
