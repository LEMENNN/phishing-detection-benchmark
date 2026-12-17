"""Coût d'inférence local estimé à partir de la latence et de la puissance consommée."""

from __future__ import annotations

from typing import Any

from phishbench.config import load_config


def energy_cost_per_1000(latency_ms: float, power_watts: float, price_eur_per_kwh: float) -> float:
    """Coût en euros de l'énergie consommée pour classer 1 000 emails un par un."""
    hours = latency_ms * 1000 / 1000 / 3600  # 1 000 emails x latence (s), en heures
    return hours * power_watts / 1000 * price_eur_per_kwh


def cost_per_1000(latency_ms: float, hardware: str, config: dict[str, Any] | None = None) -> float:
    """Coût pour 1 000 emails selon le matériel (`cpu` ou `gpu`) décrit dans `configs/cost.yaml`."""
    config = config or load_config("cost")
    return energy_cost_per_1000(
        latency_ms, config["power_watts"][hardware], config["price_eur_per_kwh"]
    )
