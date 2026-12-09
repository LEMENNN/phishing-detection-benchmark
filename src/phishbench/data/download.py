"""Téléchargement du dataset brut depuis le Hugging Face Hub, à une révision figée."""

from __future__ import annotations

import hashlib
import logging
import shutil
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from phishbench.config import resolve_path

logger = logging.getLogger(__name__)


def sha256sum(path: Path) -> str:
    """Empreinte SHA-256 d'un fichier, pour vérifier que les données n'ont pas changé."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(config: dict[str, Any], force: bool = False) -> Path:
    """Télécharge le CSV brut dans `data/raw/` et renvoie son chemin."""
    dataset = config["dataset"]
    target = resolve_path(config["paths"]["raw_file"])
    if target.exists() and not force:
        logger.info("Données brutes déjà présentes : %s", target)
        return target

    cached = hf_hub_download(
        repo_id=dataset["repo_id"],
        filename=dataset["filename"],
        revision=dataset["revision"],
        repo_type="dataset",
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, target)
    logger.info("Téléchargé %s (sha256 %s)", target, sha256sum(target)[:12])
    return target
