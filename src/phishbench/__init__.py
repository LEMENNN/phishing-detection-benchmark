"""phishbench : benchmark de détection de phishing (ML classique, fine-tuning, LLM)."""

import os

__version__ = "0.1.0"

# MLflow 3 envoie par défaut une télémétrie d'usage : inutile pour un projet local.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
