# Roadmap – Détection de phishing (ML vs fine-tuning vs LLM)

Dec 9, 2026 · @Clément

## Objectif

Construire un détecteur de phishing qui compare trois approches sur les mêmes données : ML classique, petit Transformer fine-tuné et LLM en zero-shot. Le projet doit prouver à un recruteur ML que tu sais choisir un modèle sur des chiffres, pas seulement appeler un LLM.

Le message à faire passer en une phrase : « un modèle fine-tuné de 66 M de paramètres fait aussi bien ou mieux qu'un LLM, pour une fraction de la latence et du coût, et voici où chacun échoue ».

Ce que le projet prouve, et qui manque aujourd'hui à ton profil :

- du ML classique rigoureux (baseline, validation croisée, gestion du déséquilibre) ;
- du deep learning appliqué (fine-tuning Hugging Face sur GPU 4 Go) ;
- une évaluation honnête (fuites de données, généralisation hors distribution, analyse d'erreurs) ;
- du MLOps minimal (suivi MLflow, API FastAPI, Docker, CI) ;
- l'angle cyber qui te différencie des autres profils IA.

## Livrables et critères de réussite

Le projet est terminé quand un recruteur peut, en 2 minutes sur le README, voir le tableau de résultats, la démo et comprendre la conclusion.

- [ ] Un dépôt public `phishing-detection-benchmark` qui s'installe et se relance en 3 commandes
- [ ] Un tableau final : 5 modèles × F1, précision, rappel, ROC-AUC, latence par email, coût pour 1 000 emails
- [ ] Un test de généralisation sur un second dataset jamais vu pendant l'entraînement
- [ ] Une analyse d'erreurs : 10 faux positifs et 10 faux négatifs commentés
- [x] Une explicabilité : les mots qui pèsent le plus (coefficients ou SHAP) pour la baseline
- [x] Toutes les expériences suivies dans MLflow, avec une capture d'écran dans le README
- [ ] Une API FastAPI `POST /predict` dans une image Docker
- [ ] Une démo : GIF ou vidéo de 30 secondes, et idéalement un Space Hugging Face en ligne
- [ ] Une CI GitHub Actions verte (lint + tests)
- [ ] Le modèle fine-tuné publié sur le Hugging Face Hub avec une model card

## Données et protocole d'évaluation

Un dataset principal pour entraîner, un second pour tester la généralisation, et un test set gelé dès la phase 1. Les scores publiés sur ces datasets approchent déjà 98 % de F1 : la valeur du projet est dans la rigueur de l'évaluation, pas dans le score brut.

| Rôle | Dataset | Taille | Licence | À vérifier |
| --- | --- | --- | --- | --- |
| Entraînement + test | [zefang-liu/phishing-email-dataset](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset) (copie HF du dataset Kaggle « Phishing Email Detection ») | \~18 700 emails, anglais, CSV | LGPL-3.0 | Bruit d'étiquetage : des spams sont classés « Phishing » |
| Généralisation | [MeAJOR Corpus](https://arxiv.org/abs/2507.17978), multi-sources | À confirmer | À confirmer | Disponibilité publique et licence |
| Robustesse (option) | [Dataset de Toth et al.](https://arxiv.org/abs/2511.21448), phishing écrit par des humains et par des LLM | À confirmer | À confirmer | Disponibilité publique |

Protocole, à figer avant tout entraînement :

1. Nettoyage : emails vides et doublons exacts supprimés, puis quasi-doublons (texte normalisé identique). Les doublons entre train et test gonflent les scores : c'est le piège n° 1 de ce type de dataset.
2. Découpage stratifié 70 / 15 / 15 (train / validation / test), graine fixe, fichiers d'index versionnés.
3. Test set gelé : on ne le regarde qu'une fois, à la fin.
4. Seuil de décision choisi sur la validation, jamais sur le test.
5. Métriques : F1 et rappel sur la classe phishing (rater un phishing coûte plus cher qu'une fausse alerte), précision, ROC-AUC, PR-AUC, latence médiane par email, coût estimé pour 1 000 emails.
6. Généralisation : les modèles entraînés sur le dataset principal sont évalués tels quels sur le second.

Travaux liés à citer dans le README : [SecureNet](https://arxiv.org/pdf/2406.06663), qui compare déjà DeBERTa et des LLM sur la détection de phishing.

## Vue d'ensemble

&#91;embedded content: roadmap · 8 phases, 2 jalons\]

Deux jalons comptent : le test set gelé avant tout entraînement, et la v1.0 publique avant toute amélioration.

## Phases détaillées

Huit phases, à suivre dans l'ordre. Chaque phase se termine par un commit propre et une case cochée ici.

### Phase 0 – Mise en place

Objectif : un dépôt vide mais déjà professionnel.

- [ ] Créer le dépôt public `phishing-detection-benchmark`, licence MIT, `.gitignore` Python
- [x] Initialiser le projet avec `uv` et un `pyproject.toml` (dépendances figées)
- [x] Configurer `ruff` (lint + format) et `pre-commit`
- [x] Créer l’arborescence (section Structure) et un `Makefile` avec `make data`, `make train`, `make eval`, `make test`
- [ ] CI GitHub Actions : lint + tests sur chaque push
- [x] Lancer MLflow en local (`mlflow ui`)

Fini quand : la CI est verte sur un dépôt sans code métier.

### Phase 1 – Données et exploration

Objectif : un dataset propre, découpé une fois pour toutes.

- [x] Script `src/data/download.py` qui télécharge le dataset depuis Hugging Face
- [x] Script `src/data/clean.py` : vides, doublons exacts, quasi-doublons ; journaliser combien de lignes sont retirées
- [x] Script `src/data/split.py` : découpage stratifié 70/15/15, graine fixe, index sauvegardés dans `data/splits/`
- [x] Notebook `01_eda.ipynb` : répartition des classes, longueur des emails, mots fréquents par classe, exemples mal étiquetés
- [x] Tests unitaires : pas de recouvrement entre train, validation et test

Fini quand : `make data` recrée les trois fichiers à l'identique, et le test vérifie l'absence de fuite.

### Phase 2 – Baselines ML classique

Objectif : des références solides que le deep learning doit battre.

- [x] Modèle 1 : TF-IDF (mots + bigrammes) + régression logistique
- [x] Modèle 2 : XGBoost sur TF-IDF + features construites (nombre de liens, domaines, mots d'urgence, majuscules, montants)
- [x] Validation croisée 5 plis sur le train, recherche d'hyperparamètres simple
- [x] Gérer le déséquilibre (poids de classes) et choisir le seuil sur la validation
- [x] Explicabilité : coefficients de la régression, SHAP pour XGBoost
- [x] Tout logger dans MLflow : paramètres, métriques, modèle, matrice de confusion

Fini quand : deux runs MLflow comparables, et un premier tableau de résultats sur la validation.

### Phase 3 – Fine-tuning d'un Transformer

Objectif : un petit modèle spécialisé, entraîné sur ta RTX 3050 (4 Go).

- [x] Modèle 3 : DistilBERT (\~66 M de paramètres) fine-tuné avec `transformers` (Trainer)
- [x] Réglages pour 4 Go : fp16, longueur max 256 tokens, batch 8 avec accumulation de gradient
- [x] Early stopping sur le F1 de validation, 3 à 5 époques (finalement sur la perte de validation, 3 époques : le F1 était trop bruité)
- [x] Comparer la troncature (début de l'email) avec un découpage en morceaux pour les emails longs
- [x] Logger courbes d'apprentissage et métriques dans MLflow

Fini quand : le modèle fine-tuné est sauvegardé et évalué sur la validation, avec son temps d'entraînement.

### Phase 4 – LLM en zero-shot et few-shot

Objectif : mesurer ce que vaut un LLM généraliste sans entraînement.

- [x] Modèles 4 et 5 : qwen3 via Ollama, en zero-shot puis avec 4 exemples (few-shot)
- [x] Sortie structurée (JSON : label + confiance) et gestion des réponses invalides
- [x] Évaluer sur un sous-échantillon stratifié de 500 emails (de la validation pour la mise au point, le test restant gelé jusqu'à la phase 5) : sur ton GPU, un 8B prend de l'ordre de la minute par réponse, donc tester un 4B et mesurer
- [x] Mesurer la latence médiane par email et estimer le coût pour 1 000 emails

Fini quand : les 5 modèles ont des scores sur le même sous-échantillon.

### Phase 5 – Évaluation finale et analyse

Objectif : les conclusions du projet.

- [ ] Évaluer les 5 modèles une seule fois sur le test gelé
- [ ] Généralisation : évaluer les modèles sur le second dataset sans réentraînement
- [ ] Option : performance sur le phishing écrit par des LLM
- [ ] Analyse d'erreurs : 10 faux positifs et 10 faux négatifs commentés
- [ ] Graphiques : courbes précision-rappel, F1 contre latence (échelle log)
- [ ] Écrire 3 à 5 conclusions chiffrées

Fini quand : le tableau final et les graphiques sont dans `reports/`.

### Phase 6 – Industrialisation

Objectif : prouver que le modèle peut servir en production.

- [ ] API FastAPI : `POST /predict` (label, score, modèle utilisé) et `GET /health`
- [ ] `Dockerfile` multi-étapes et image légère, lancée par `docker run`
- [ ] Tests de l'API avec `pytest` et `httpx`
- [ ] Publier le modèle fine-tuné sur le Hugging Face Hub avec une model card (données, métriques, limites)
- [ ] Démo Gradio, en local puis sur un Space Hugging Face

Fini quand : `docker run` puis un `curl` renvoie une prédiction, et la démo est en ligne.

### Phase 7 – README et publication

Objectif : la vitrine.

- [ ] README selon le plan ci-dessous, avec tableau, graphique et GIF de démo
- [ ] Relecture : un inconnu doit pouvoir tout relancer avec les 3 commandes du README
- [ ] Tag `v1.0.0` et release GitHub
- [ ] Épingler le dépôt sur ton profil, mettre à jour le CV et LinkedIn

Fini quand : le dépôt est public, épinglé et cité sur le CV.

## Structure du dépôt

Une structure de projet ML standard : le code réutilisable dans `src/`, les configurations séparées du code, et les notebooks réservés à l'exploration.

```
phishing-detection-benchmark/
├── .github/workflows/ci.yml      # lint + tests à chaque push
├── configs/                      # un YAML par modèle (hyperparamètres)
│   ├── logreg.yaml
│   ├── xgboost.yaml
│   ├── distilbert.yaml
│   └── llm.yaml
├── data/                         # ignoré par Git, sauf splits/
│   ├── raw/
│   ├── processed/
│   └── splits/                   # index train/val/test versionnés
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_error_analysis.ipynb
├── src/phishbench/
│   ├── data/                     # download.py, clean.py, split.py
│   ├── features/                 # features construites (liens, urgence…)
│   ├── models/                   # classical.py, transformer.py, llm.py
│   ├── evaluation/               # métriques, latence, coût, graphiques
│   ├── api/                      # app FastAPI
│   └── cli.py                    # point d'entrée : train / evaluate / predict
├── tests/                        # test_split.py, test_features.py, test_api.py
├── reports/
│   ├── figures/                  # graphiques du README
│   └── results.md                # tableau final généré automatiquement
├── demo/app.py                   # démo Gradio
├── Dockerfile
├── Makefile
├── pyproject.toml
├── .pre-commit-config.yaml
├── LICENSE
└── README.md
```

Ce qui ne va jamais dans Git : les données brutes, les poids de modèles (`.pt`, `.safetensors`), le dossier `mlruns/`, les `__pycache__/` et le `.env`. Les poids vont sur le Hugging Face Hub.

## Standards de qualité

Un recruteur technique juge un dépôt en 30 secondes, sur des signaux visibles. Ceux-ci sont tous gratuits à mettre en place.

| Signal | Mise en place |
| --- | --- |
| Reproductible | `uv.lock`, graines fixes, `make data && make train && make eval` |
| Code propre | `ruff` en lint et en format, typage des fonctions publiques, docstrings courtes |
| Testé | `pytest` sur le découpage (pas de fuite), les features et l'API |
| CI visible | GitHub Actions + badge « CI passing » en haut du README |
| Expériences traçables | MLflow pour chaque run, capture d'écran dans le README |
| Historique lisible | Petits commits au format `feat:`, `fix:`, `docs:`, `test:` ; une branche et une PR par phase |
| Configs séparées | Hyperparamètres en YAML, aucun chemin ni valeur en dur dans le code |
| Honnêteté | Une section « Limites », comme dans `juri-llm` |

Tes commits doivent être signés avec l'adresse noreply de ton compte GitHub, sinon ils ne compteront pas dans ton graphe de contributions. Un commit par tâche donne un historique crédible ; un seul gros commit final donne l'impression d'un code déposé d'un coup.

## Plan du README final

Le README est la page que le recruteur lit vraiment : résultat d'abord, détails ensuite.

1. Titre, phrase de résumé et badges (CI, licence, Python, modèle sur le Hub, démo)
2. Conclusion en 3 lignes, avec les chiffres clés
3. GIF de la démo, puis lien vers le Space Hugging Face
4. Tableau des résultats : 5 modèles × F1, rappel, ROC-AUC, latence, coût
5. Graphique F1 contre latence
6. Résultats de généralisation sur le second dataset
7. Méthode : données, nettoyage, découpage, protocole (court, avec renvoi au code)
8. Choix techniques et leurs raisons, en tableau comme dans `juri-llm`
9. Analyse d'erreurs : 3 exemples parlants
10. Lancer le projet : 3 commandes, plus `docker run`
11. Structure du dépôt
12. Limites et pistes
13. Sources des données, licences et travaux liés

Règle : les points 1 à 4 doivent tenir sur un écran, sans faire défiler.

## Risques et pièges

| Risque | Conséquence | Parade |
| --- | --- | --- |
| Doublons entre train et test | Scores gonflés, crédibilité perdue si un recruteur le repère | Déduplication en phase 1 + test automatique |
| Tous les modèles à \~98 % de F1 | Comparaison sans intérêt | Mettre l'accent sur la généralisation, la latence, le coût et les erreurs |
| Second dataset indisponible ou sous licence restrictive | Pas de test de généralisation | Vérifier dès la phase 1 ; sinon, couper le dataset principal par source ou par période |
| GPU de 4 Go saturé | Fine-tuning impossible | fp16, 256 tokens, batch 8 + accumulation ; sinon Google Colab |
| LLM trop lent sur tout le test | Phase 4 qui s'éternise | Sous-échantillon de 500 emails, modèle 4B |
| Ajustements faits en regardant le test | Résultats biaisés | Test gelé, ouvert une seule fois en phase 5 |
| Projet qui dérive | Jamais publié | Chaque phase a son « fini quand » : publier la v1.0 avant toute amélioration |

## Mise à jour du CV

Une fois la v1.0 publiée, le projet passe en tête de la section Projets IA, avec les vrais chiffres à la place des XX.

```markdown
Détection de phishing : ML classique vs fine-tuning vs LLM | Projet personnel
• Benchmark de 5 modèles (TF-IDF + régression logistique, XGBoost, DistilBERT fine-tuné, qwen3 zero/few-shot) sur XX 000 emails dédupliqués.
• DistilBERT : F1 XX % pour XX ms par email, contre XX % et XX s pour le LLM ; test de généralisation sur un second corpus.
• Suivi MLflow, API FastAPI dockerisée, CI GitHub Actions, modèle publié sur Hugging Face.
```

Ce projet donnera aussi des preuves à des compétences déjà listées sur le CV sans projet pour les appuyer : XGBoost, Hugging Face, fine-tuning, MLflow, évaluation de modèles.
