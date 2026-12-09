"""Point d'entrée en ligne de commande : `phishbench data | train | evaluate | predict`."""

from __future__ import annotations

import typer

from phishbench import __version__

app = typer.Typer(help="Benchmark de détection de phishing.", no_args_is_help=True)


def _not_implemented(phase: str) -> None:
    typer.secho(f"Pas encore implémenté (prévu en {phase}).", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(code=1)


@app.command()
def version() -> None:
    """Affiche la version du package."""
    typer.echo(__version__)


@app.command()
def data() -> None:
    """Télécharge, nettoie et découpe le dataset."""
    _not_implemented("phase 1")


@app.command()
def train(model: str = typer.Option("all", help="logreg, xgboost, distilbert ou all")) -> None:
    """Entraîne un modèle (ou tous) et enregistre le run dans MLflow."""
    _not_implemented("phases 2 et 3")


@app.command()
def evaluate() -> None:
    """Évalue les modèles et génère `reports/results.md`."""
    _not_implemented("phase 5")


@app.command()
def predict(text: str) -> None:
    """Prédit si un email est du phishing."""
    _not_implemented("phase 6")


if __name__ == "__main__":
    app()
