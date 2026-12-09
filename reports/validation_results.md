# Résultats sur la validation

Généré par `make train`. Le seuil de décision est choisi sur la validation (F1 maximal) : ces scores sont donc légèrement optimistes. Les chiffres de référence seront ceux du test gelé (phase 5).

| Modèle | F1 | Précision | Rappel | ROC-AUC | PR-AUC | F1 CV (train, 5 plis) | Seuil | Latence / email | Entraînement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logreg | 0.9832 | 0.9837 | 0.9826 | 0.9987 | 0.9973 | 0.9785 ± 0.0041 | 0.558 | 0.86 ms | 9 s |
| xgboost | 0.9706 | 0.9634 | 0.9780 | 0.9975 | 0.9956 | 0.9656 ± 0.0062 | 0.554 | 3.62 ms | 87 s |
