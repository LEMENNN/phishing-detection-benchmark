"""Chargement des configurations YAML et chemins du projet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def load_config(name: str, configs_dir: Path = CONFIGS_DIR) -> dict[str, Any]:
    """Charge `configs/<name>.yaml` et renvoie son contenu sous forme de dictionnaire."""
    path = configs_dir / f"{name}.yaml"
    if not path.is_file():
        available = sorted(p.stem for p in configs_dir.glob("*.yaml"))
        raise FileNotFoundError(f"Config introuvable : {path}. Disponibles : {available}")
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{path} doit contenir un dictionnaire YAML.")
    return config


def resolve_path(path: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Rend absolu un chemin de config, relatif à la racine du projet."""
    path = Path(path)
    return path if path.is_absolute() else root / path
