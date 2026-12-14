"""Point d'entrée en ligne de commande : `phishbench data | train | evaluate | predict`."""

from __future__ import annotations

import logging

import typer

from phishbench import __version__
from phishbench.config import load_config

app = typer.Typer(help="Benchmark de détection de phishing.", no_args_is_help=True)


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Logs détaillés.")) -> None:
    """Benchmark de détection de phishing."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _not_implemented(phase: str) -> None:
    typer.secho(f"Pas encore implémenté (prévu en {phase}).", fg=typer.colors.YELLOW, err=True)
    raise typer.Exit(code=1)


@app.command()
def version() -> None:
    """Affiche la version du package."""
    typer.echo(__version__)


@app.command()
def data(
    force_download: bool = typer.Option(False, help="Retélécharge les données brutes."),
) -> None:
    """Télécharge, nettoie et découpe le dataset."""
    from phishbench.data import pipeline

    pipeline.run(load_config("data"), force_download=force_download)


@app.command()
def train(
    model: str = typer.Option(
        "all", help="logreg, xgboost, distilbert ou all (modèles classiques)"
    ),
    strategy: str = typer.Option(
        None, help="DistilBERT : truncate ou chunk (défaut : configs/distilbert.yaml)"
    ),
    smoke: bool = typer.Option(
        False, help="DistilBERT : quelques étapes sur un petit échantillon (test sur CPU)."
    ),
) -> None:
    """Entraîne un modèle et enregistre le run dans MLflow.

    `all` entraîne les modèles classiques ; DistilBERT, qui demande un GPU, se lance à part.
    """
    classical = ["logreg", "xgboost"]
    if model not in [*classical, "distilbert", "all"]:
        raise typer.BadParameter(f"modèle inconnu : {model}")

    from phishbench.models import train_classical

    if model == "distilbert":
        from phishbench.models import train_transformer

        train_transformer.train(strategy, smoke=smoke)
        if smoke:
            return
    else:
        for name in classical if model == "all" else [model]:
            train_classical.train(name)
    typer.echo(f"Tableau écrit dans {train_classical.write_validation_table()}")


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
