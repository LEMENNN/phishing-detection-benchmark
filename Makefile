.DEFAULT_GOAL := help
.PHONY: help install lint format test data train llm compare eval mlflow clean

help: ## Affiche cette aide
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Installe les dépendances (uv) et les hooks pre-commit
	uv sync --all-extras
	uv run pre-commit install

lint: ## Vérifie le style (ruff)
	uv run ruff check .
	uv run ruff format --check .

format: ## Corrige le style (ruff)
	uv run ruff check --fix .
	uv run ruff format .

test: ## Lance les tests
	uv run pytest

data: ## Télécharge, nettoie et découpe les données
	uv run phishbench data

train: ## Entraîne les modèles
	uv run phishbench train

llm: ## Évalue qwen3 (Ollama) : 2 définitions x zero/few-shot sur 500 emails de validation
	uv run phishbench llm --definition strict --mode zero
	uv run phishbench llm --definition strict --mode few
	uv run phishbench llm --definition broad --mode zero
	uv run phishbench llm --definition broad --mode few

compare: ## Tableau des modèles sur les 500 emails communs (reports/val500_results.md)
	uv run phishbench compare

eval: ## Évalue les modèles et génère reports/results.md
	uv run phishbench evaluate

mlflow: ## Ouvre l'interface MLflow sur http://127.0.0.1:5000
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db

clean: ## Supprime les caches
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
