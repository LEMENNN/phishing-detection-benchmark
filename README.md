# Détection de phishing : ML classique vs fine-tuning vs LLM

[![CI](https://github.com/<github-user>/phishing-detection-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/<github-user>/phishing-detection-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

Benchmark de 5 détecteurs de phishing sur les mêmes données : TF-IDF + régression logistique, XGBoost, DistilBERT fine-tuné, et qwen3 en zero-shot et few-shot. On compare la qualité (F1, rappel, ROC-AUC), la latence, le coût et la généralisation à un corpus jamais vu.

> **Statut : en construction (phase 0 sur 7).** Feuille de route : [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Conclusion

_À venir après l'évaluation sur le test gelé (phase 5)._

## Résultats

| Modèle | F1 | Précision | Rappel | ROC-AUC | Latence / email | Coût / 1 000 emails |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + régression logistique | – | – | – | – | – | – |
| XGBoost (TF-IDF + features) | – | – | – | – | – | – |
| DistilBERT fine-tuné | – | – | – | – | – | – |
| qwen3 zero-shot | – | – | – | – | – | – |
| qwen3 few-shot | – | – | – | – | – | – |

## Lancer le projet

Prérequis : [uv](https://docs.astral.sh/uv/) et `make`.

```bash
make install
make data && make train && make eval
```

Autres commandes : `make help`.

## Méthode

- **Données** : [zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) (~18 700 emails, LGPL-3.0).
- **Nettoyage** : emails vides, doublons exacts et quasi-doublons supprimés avant le découpage.
- **Découpage** : stratifié 70 / 15 / 15, graine fixe, index versionnés dans `data/splits/`.
- **Protocole** : seuil choisi sur la validation ; test gelé, évalué une seule fois à la fin.

## Structure du dépôt

```
├── configs/              # un YAML par modèle
├── data/splits/          # index train/val/test versionnés
├── docs/ROADMAP.md       # feuille de route
├── notebooks/            # exploration et analyse d'erreurs
├── reports/              # tableau final et figures
├── src/phishbench/       # data, features, models, evaluation, api, cli
└── tests/
```

## Limites

_À compléter._

## Sources et travaux liés

- Dataset : [zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), LGPL-3.0.
- [SecureNet](https://arxiv.org/pdf/2406.06663) : comparaison de DeBERTa et de LLM pour la détection de phishing.

## Licence

Code sous licence [MIT](LICENSE).
