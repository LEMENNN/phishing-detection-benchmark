# Détection de phishing : ML classique vs fine-tuning vs LLM

[![CI](https://github.com/LEMENNN/phishing-detection-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/LEMENNN/phishing-detection-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

Benchmark de 5 détecteurs de phishing sur les mêmes données : TF-IDF + régression logistique, XGBoost, DistilBERT fine-tuné, et qwen3 en zero-shot et few-shot. On compare la qualité (F1, rappel, ROC-AUC), la latence, le coût et la généralisation à un corpus jamais vu.

> **Statut : en construction (phase 3 sur 7 en cours : fine-tuning de DistilBERT).** Feuille de route : [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Conclusion

_À venir après l'évaluation sur le test gelé (phase 5)._

## Résultats

### Validation (provisoire)

Les deux baselines de ML classique sur la validation. Le seuil est choisi sur cette même validation : les scores de référence seront ceux du test gelé, en phase 5. Détail dans [`reports/validation_results.md`](reports/validation_results.md).

| Modèle | F1 | Précision | Rappel | ROC-AUC | F1 CV (5 plis) | Latence / email |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + régression logistique | 0,983 | 0,984 | 0,983 | 0,999 | 0,979 ± 0,004 | 0,9 ms |
| XGBoost (TF-IDF + 8 features construites) | 0,971 | 0,963 | 0,978 | 0,998 | 0,966 ± 0,006 | 3,6 ms |

Sur du texte creux et de grande dimension, un modèle linéaire bat le boosting d'arbres, en étant 4 fois plus rapide à la prédiction et 10 fois plus rapide à l'entraînement.

### Final (test gelé)

| Modèle | F1 | Précision | Rappel | ROC-AUC | Latence / email | Coût / 1 000 emails |
| --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + régression logistique | – | – | – | – | – | – |
| XGBoost (TF-IDF + features) | – | – | – | – | – | – |
| DistilBERT fine-tuné | – | – | – | – | – | – |
| qwen3 zero-shot | – | – | – | – | – | – |
| qwen3 few-shot | – | – | – | – | – | – |

### Ce que les modèles ont vraiment appris

| Régression logistique : coefficients | XGBoost : valeurs SHAP |
| --- | --- |
| ![Coefficients](reports/figures/logreg_coefficients.png) | ![SHAP](reports/figures/xgboost_shap.png) |

Les deux modèles s'appuient en partie sur des **artefacts de source**, pas sur des indices de phishing :

- `enron` est le mot le plus « légitime » pour la régression logistique (coefficient −21,8, presque deux fois plus que le suivant) et la 2ᵉ feature de XGBoost.
- **Les années** : `2000`, `2001` et `2002` poussent vers « légitime », `2004` et `2005` vers « phishing ». Les deux classes ne viennent pas de la même période.
- **La part de majuscules** est la feature la plus importante de XGBoost : une partie des corpus de phishing a été mise en minuscules, pas les emails légitimes qui l'accompagnent.

Les vrais indices de phishing sont bien présents (`click here`, `your`, points d'exclamation, mots d'urgence, montants), mais ils ne sont pas seuls. Les scores près de 98 % surestiment donc la capacité à détecter du phishing réel : c'est ce que mesurera le test de généralisation (phase 5).

## Lancer le projet

Prérequis : [uv](https://docs.astral.sh/uv/) et `make`.

```bash
make install
make data && make train && make eval
```

Sans `make` (Windows), chaque cible correspond à une commande `uv run phishbench ...` : voir le [`Makefile`](Makefile).

### Fine-tuning de DistilBERT (GPU)

Le fine-tuning demande un GPU NVIDIA : il a été conçu pour une RTX 3050 de 4 Go. Sous Windows, `uv` installe PyTorch avec CUDA 12.6 ; sous Linux, la version CPU (modifier `[tool.uv.sources]` dans `pyproject.toml` pour un GPU sous Linux).

```bash
uv sync --extra transformer
uv run phishbench data
uv run phishbench train --model distilbert --strategy truncate
uv run phishbench train --model distilbert --strategy chunk
```

`--smoke` lance quelques étapes sur 256 emails, pour vérifier l'installation en deux minutes, même sur CPU.

Autres commandes : `make help`. Les expériences sont suivies dans MLflow (`make mlflow`, puis http://127.0.0.1:5000) :

![Run MLflow de la régression logistique](reports/figures/mlflow_run.png)

## Méthode

### Données

[zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) (LGPL-3.0), téléchargé à une révision figée du Hub.

### Nettoyage

`make data` retire 2 136 des 18 650 lignes (11,5 %) avant tout découpage, pour qu'aucun email du test n'ait de copie dans le train :

| Étape | Lignes retirées |
| --- | ---: |
| Emails vides ou sans étiquette | 19 |
| Ligne mal formée (un morceau du CSV, avec ~14 % des autres emails à l'intérieur) | 1 |
| Doublons exacts | 1 094 |
| Doublons après normalisation (casse, ponctuation, espaces) | 51 |
| Quasi-doublons MinHash (similarité de Jaccard ≥ 0,8 sur des 5-grammes de mots) | 969 |
| Textes identiques aux étiquettes contradictoires | 2 |
| **Restant** | **16 514** (35 % de phishing) |

Le détail est dans [`data/processed/cleaning_report.json`](data/processed/cleaning_report.json) et l'exploration dans [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb).

### Découpage et protocole

- Découpage stratifié 70 / 15 / 15 (11 559 / 2 477 / 2 478 emails), graine fixe.
- Index versionnés dans [`data/splits/`](data/splits/) : un identifiant par email, dérivé de son contenu. Les tests vérifient que les trois parties sont disjointes.
- Seuil de décision choisi sur la validation ; test gelé, évalué une seule fois à la fin.

### Ce que révèle l'exploration

![Mots les plus discriminants](reports/figures/top_words.png)

- **Artefacts de source** : les mots les plus « légitimes » trahissent le corpus d'origine (Enron, Ling-Spam, SpamAssassin) au lieu de décrire un email sain. 24 % des emails légitimes contiennent du vocabulaire Enron, contre 0 % des phishing. Le score sur ce dataset sera donc optimiste ; le test sur un second corpus dira si les modèles détectent le phishing ou la source.
- **Bruit d'étiquetage** : la classe « phishing » est surtout du spam commercial (médicaments, logiciels). Environ un tiers en relève clairement, contre 13 % seulement qui contiennent du vocabulaire d'hameçonnage.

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

- La classe « phishing » du dataset mélange hameçonnage et spam commercial ; les résultats portent sur cette définition.
- Les emails légitimes viennent de quelques corpus publics anciens (Enron, Ling-Spam, SpamAssassin) dont le vocabulaire et la mise en forme sont reconnaissables.
- Le signe des importances SHAP affiché pour XGBoost est l'effet moyen quand la feature est présente : une approximation pour les features continues.
- Après déduplication, 1,3 % des emails du test partagent encore leurs 300 premiers caractères avec un email du train : variantes d'une même campagne de spam ou newsletters au même en-tête.

## Sources et travaux liés

- Dataset : [zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), LGPL-3.0.
- [SecureNet](https://arxiv.org/pdf/2406.06663) : comparaison de DeBERTa et de LLM pour la détection de phishing.

## Licence

Code sous licence [MIT](LICENSE).
