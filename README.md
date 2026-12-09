# Détection de phishing : ML classique vs fine-tuning vs LLM

[![CI](https://github.com/LEMENNN/phishing-detection-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/LEMENNN/phishing-detection-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

Benchmark de 5 détecteurs de phishing sur les mêmes données : TF-IDF + régression logistique, XGBoost, DistilBERT fine-tuné, et qwen3 en zero-shot et few-shot. On compare la qualité (F1, rappel, ROC-AUC), la latence, le coût et la généralisation à un corpus jamais vu.

> **Statut : en construction (phase 1 sur 7 terminée).** Feuille de route : [`docs/ROADMAP.md`](docs/ROADMAP.md).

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
- Après déduplication, 1,3 % des emails du test partagent encore leurs 300 premiers caractères avec un email du train : variantes d'une même campagne de spam ou newsletters au même en-tête.

## Sources et travaux liés

- Dataset : [zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), LGPL-3.0.
- [SecureNet](https://arxiv.org/pdf/2406.06663) : comparaison de DeBERTa et de LLM pour la détection de phishing.

## Licence

Code sous licence [MIT](LICENSE).
