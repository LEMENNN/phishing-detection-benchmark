# Résultats sur la validation

Généré par `make train`. Le seuil de décision est choisi sur la validation (F1 maximal) : ces scores sont donc légèrement optimistes. Les chiffres de référence seront ceux du test gelé (phase 5).

| Modèle | F1 | Précision | Rappel | ROC-AUC | PR-AUC | F1 CV (train, 5 plis) | Seuil | Latence / email | Entraînement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| distilbert-chunk | 0.9760 | 0.9870 | 0.9652 | 0.9983 | 0.9967 | - | 1.000 | 10.01 ms | 1504 s |
| distilbert-truncate | 0.9844 | 0.9815 | 0.9872 | 0.9990 | 0.9983 | - | 0.003 | 8.72 ms | 703 s |
