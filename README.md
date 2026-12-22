# Détection de phishing : ML classique vs fine-tuning vs LLM

[![CI](https://github.com/LEMENNN/phishing-detection-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/LEMENNN/phishing-detection-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

Benchmark de 5 détecteurs de phishing sur les mêmes données : TF-IDF + régression logistique, XGBoost, DistilBERT fine-tuné, et qwen3 en zero-shot et few-shot. On compare la qualité (F1, rappel, ROC-AUC), la latence, le coût et la généralisation à un corpus jamais vu.

> **Statut : en construction (phase 4 sur 7 terminée : LLM en zero-shot et few-shot).** Feuille de route : [`docs/ROADMAP.md`](docs/ROADMAP.md).

## Conclusion

_À venir après l'évaluation sur le test gelé (phase 5)._

## Résultats

### Validation (provisoire)

Le seuil de décision est choisi sur la validation elle-même : les scores de référence seront ceux du test gelé, en phase 5. Détail dans [`reports/validation_results.md`](reports/validation_results.md).

| Modèle | F1 | F1 au seuil 0,5 | Rappel | ROC-AUC | Latence / email | Entraînement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + régression logistique | 0,983 | 0,981 | 0,983 | 0,999 | ~1 ms (CPU) | 11 s (CPU) |
| XGBoost (TF-IDF + 8 features construites) | 0,971 | 0,969 | 0,978 | 0,998 | 3,6 ms (CPU) | 87 s (CPU) |
| DistilBERT fine-tuné, début de l'email | 0,982 | 0,981 | 0,979 | 0,999 | 8,9 ms (GPU) | 7 min (GPU) |
| DistilBERT fine-tuné, email découpé en morceaux | 0,976 | 0,972 | 0,965 | 0,998 | 10,0 ms (GPU) | 25 min (GPU) |

CPU : 4 cœurs d'une machine cloud. GPU : RTX 3050 Laptop (4 Go), dont le fine-tuning n'utilise que 1,7 Go. Les latences seront remesurées sur une même machine en phase 5.

- **Un modèle de 66 M de paramètres ne fait pas mieux qu'une régression logistique.** L'écart de F1 (0,001) représente 2 à 3 emails sur 2 477, bien en dessous de l'incertitude de mesure (environ ±0,005). DistilBERT demande pourtant un GPU, est 7 à 10 fois plus lent par email et près de 40 fois plus long à entraîner. Sur ce dataset, les artefacts de source (voir plus bas) rendent la tâche facile pour un modèle de mots.
- **Un modèle linéaire bat le boosting d'arbres** sur ce texte représenté par des dizaines de milliers de colonnes creuses, en étant plus rapide.
- **Lire l'email en entier ne sert à rien, et nuit même.** Découper les emails longs en morceaux (jusqu'à 8 de 256 tokens) donne un F1 plus bas pour un entraînement près de 4 fois plus long. Chaque morceau hérite de l'étiquette de son email, alors que la fin d'un email (signature, réponse citée, désabonnement) ne porte souvent aucun signal : le modèle apprend sur des étiquettes bruitées.

| Début de l'email, 3 époques | Email découpé, 5 époques (configuration initiale) |
| --- | --- |
| ![Courbes truncate](reports/figures/distilbert-truncate_learning_curves.png) | ![Courbes chunk](reports/figures/distilbert-chunk_learning_curves.png) |

**Sur-apprentissage corrigé.** La première configuration (5 époques, meilleure époque choisie sur le F1 de validation) sur-apprenait dès la 2ᵉ époque : la perte de validation remontait (à droite) et les probabilités saturaient près de 0 ou 1, d'où un seuil choisi à 0,003. Avec 3 époques et une sélection sur la perte de validation, celle-ci baisse à chaque époque (à gauche) et le seuil remonte à 0,04. Le F1 de validation passe de 0,984 à 0,982, dans la marge d'incertitude ; l'ancien chiffre était d'ailleurs flatteur, puisque l'époque avait été choisie sur ce même F1 (résumé archivé dans [`reports/runs/archive/`](reports/runs/archive/)).

### Les 5 modèles sur 500 emails communs (validation)

Le LLM est trop lent pour classer toute la validation : les modèles sont comparés sur les 500 mêmes emails (174 phishing, 326 légitimes), tirés de la validation pour ne pas ouvrir le test. Détail et prédictions email par email dans [`reports/val500_results.md`](reports/val500_results.md) et [`reports/predictions/val500/`](reports/predictions/val500/).

| Modèle | F1 | Précision | Rappel | ROC-AUC | Latence / email | Coût / 1 000 emails |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DistilBERT fine-tuné, début de l'email | 0,989 | 0,989 | 0,989 | 1,000 | 8 ms (GPU) | 0,00005 € |
| TF-IDF + régression logistique | 0,983 | 0,983 | 0,983 | 0,998 | 1,3 ms (CPU) | 0,000003 € |
| XGBoost | 0,971 | 0,966 | 0,977 | 0,998 | 3,9 ms (CPU) | 0,000008 € |
| qwen3 4B, zero-shot, définition stricte | 0,837 | 0,733 | 0,977 | 0,894 | 1,2 s (GPU) | 0,0066 € |
| qwen3 4B, few-shot, définition large | 0,755 | 0,613 | 0,983 | 0,826 | 1,2 s (GPU) | 0,0064 € |

Coût : énergie consommée sur la machine locale (hypothèses dans [`configs/cost.yaml`](configs/cost.yaml)). Les 4 variantes de qwen3 sont dans le rapport détaillé ; aucune réponse n'a été invalide grâce au schéma JSON imposé.

- **Le LLM généraliste est loin derrière** : F1 de 0,74 à 0,84 contre 0,97 à 0,99, pour une latence 140 fois plus élevée que DistilBERT et un coût 2 500 fois plus élevé que la régression logistique.
- **Il ne rate presque aucun phishing** (4 sur 174), **mais il crie au loup** : il signale 19 % à 36 % des emails légitimes selon la variante. Ses fausses alertes sont des emails ordinaires (discussions de travail chez Enron, fils de listes de diffusion techniques, emails transférés) : il ne tombe pas dans les artefacts de source, il sur-réagit.
- **Ni les exemples ni la définition n'aident.** Le few-shot fait baisser le F1 (0,84 à 0,74 avec la définition stricte), et la définition large, alignée sur les étiquettes du dataset, ne fait pas mieux. Le problème n'est donc pas la frontière entre spam et phishing, mais les emails normaux.
- **Ses jugements sont instables** : sur 160 emails légitimes signalés par au moins une variante, seuls 38 le sont par les quatre.
- Le seuil du LLM est fixé à 0,5, sans réglage sur la validation contrairement aux autres modèles. Avec un ROC-AUC de 0,82 à 0,89, aucun seuil ne comblerait l'écart.

qwen3 tourne à 66 % sur le GPU et 34 % sur le processeur : avec un contexte de 4 096 tokens, il occupe 3,5 Go et ne tient pas entièrement dans les 4 Go de la carte.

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

### LLM en zero-shot et few-shot (Ollama)

qwen3 (4B) tourne en local avec [Ollama](https://ollama.com/download), sur 500 emails de la validation communs à tous les modèles (le test reste gelé jusqu'à la phase 5). Quatre variantes : deux définitions de la classe positive (`strict` : hameçonnage au sens strict ; `broad` : tout email malveillant ou indésirable, comme les étiquettes du dataset), chacune en zero-shot et avec 4 exemples tirés du train. La réponse est contrainte par un schéma JSON (`label`, `confidence`), et l'email est traité comme une donnée non fiable : il est placé entre balises et le modèle a pour consigne d'ignorer les instructions qu'il contient, une défense contre l'injection de prompt.

```bash
ollama pull qwen3:4b
uv sync --extra llm
uv run phishbench llm --definition strict --mode zero --limit 10
make llm
uv run phishbench compare --model distilbert-truncate
```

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
- Les probabilités de DistilBERT restent peu calibrées (seuil optimal à 0,04) : un seuil choisi sur la validation peut mal se transposer à un autre corpus.
- Un seul LLM a été testé (qwen3 4B, quantifié, sur un GPU de 4 Go) : un modèle plus grand ou hébergé ferait probablement mieux, pour un coût et une latence plus élevés encore.
- Le signe des importances SHAP affiché pour XGBoost est l'effet moyen quand la feature est présente : une approximation pour les features continues.
- Après déduplication, 1,3 % des emails du test partagent encore leurs 300 premiers caractères avec un email du train : variantes d'une même campagne de spam ou newsletters au même en-tête.

## Sources et travaux liés

- Dataset : [zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), LGPL-3.0.
- [SecureNet](https://arxiv.org/pdf/2406.06663) : comparaison de DeBERTa et de LLM pour la détection de phishing.

## Licence

Code sous licence [MIT](LICENSE).
