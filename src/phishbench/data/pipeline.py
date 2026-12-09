"""Pipeline de données complet : téléchargement, nettoyage, découpage."""

from __future__ import annotations

from typing import Any

from phishbench.data import clean, download, split


def run(config: dict[str, Any], force_download: bool = False) -> None:
    """Recrée `data/processed/` et `data/splits/` à partir des données brutes."""
    download.download(config, force=force_download)
    df = clean.run(config)
    split.run(config, df)
