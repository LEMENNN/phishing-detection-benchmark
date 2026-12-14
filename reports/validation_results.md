# Résultats sur la validation

Généré par `make train`. Le seuil de décision est choisi sur la validation (F1 maximal) : ces scores sont donc légèrement optimistes. Les chiffres de référence seront ceux du test gelé (phase 5).

| Modèle | F1 | Précision | Rappel | ROC-AUC | PR-AUC | F1 CV (train, 5 plis) | Seuil | Latence / email | Entraînement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| distilbert-chunk | 0.9760 | 0.9870 | 0.9652 | 0.9983 | 0.9967 | - | 1.000 | 10.01 ms | 1504 s |
| distilbert-truncate | 0.9820 | 0.9848 | 0.9791 | 0.9986 | 0.9979 | - | 0.039 | 8.87 ms | 409 s |
| logreg | 0.9832 | 0.9837 | 0.9826 | 0.9987 | 0.9973 | 0.9785 ± 0.0041 | 0.558 | 1.26 ms | 11 s |
| xgboost | 0.9706 | 0.9634 | 0.9780 | 0.9975 | 0.9956 | 0.9656 ± 0.0062 | 0.554 | 3.62 ms | 87 s |
