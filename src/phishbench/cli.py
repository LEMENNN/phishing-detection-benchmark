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
def llm(
    definition: str = typer.Option("strict", help="strict (phishing au sens strict) ou broad"),
    mode: str = typer.Option("zero", help="zero (zero-shot) ou few (4 exemples)"),
    limit: int = typer.Option(None, help="Ne traite que N emails (test rapide, non versionné)."),
) -> None:
    """Classe les 500 emails communs de la validation avec qwen3 via Ollama."""
    from phishbench.evaluation.subsample import write_comparison_table
    from phishbench.models import run_llm

    run_llm.run(definition, mode, limit=limit)
    if not limit:
        typer.echo(f"Tableau écrit dans {write_comparison_table()}")


@app.command()
def compare(
    model: list[str] = typer.Option(
        None, help="Modèles entraînés à scorer sur les 500 emails communs (répétable)."
    ),
) -> None:
    """Score des modèles entraînés sur le sous-échantillon commun, puis tableau comparatif."""
    from phishbench.evaluation.subsample import write_comparison_table
    from phishbench.models import predict_subsample

    for name in model or []:
        predict_subsample.predict(name)
    typer.echo(f"Tableau écrit dans {write_comparison_table()}")


@app.command()
def evaluate(
    set_name: str = typer.Option(
        "test", "--set", help="test, test500, ceas08, ceas08_500, nazario5 ou nazario5_500"
    ),
    llm: bool = typer.Option(False, help="Évalue les variantes figées du LLM (ensembles _500)."),
) -> None:
    """Évaluation finale d'un ensemble avec les modèles figés (le test n'est ouvert qu'une fois)."""
    from phishbench.evaluation import final

    if llm:
        for definition, mode in final.final_variants():
            final.evaluate_llm(set_name, definition, mode)
    else:
        final.evaluate_trained(set_name)


@app.command()
def report() -> None:
    """Écrit `reports/results.md` et les figures finales à partir des prédictions."""
    from phishbench.evaluation.report import write_report

    typer.echo(f"Rapport écrit dans {write_report()}")


@app.command()
def predict(text: str) -> None:
    """Prédit si un email est du phishing."""
    _not_implemented("phase 6")


if __name__ == "__main__":
    app()
