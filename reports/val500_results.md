# Comparaison sur un sous-échantillon de la validation

Les 500 mêmes emails pour tous les modèles (`data/splits/val_subsample_500.txt`, stratifié, graine fixe). Seuil : celui choisi sur la validation complète pour les modèles entraînés, 0,5 pour le LLM. Coût : énergie consommée pour 1 000 emails classés un par un, hypothèses dans `configs/cost.yaml`. Le test reste gelé jusqu'à la phase 5.

| Modèle | F1 | Précision | Rappel | ROC-AUC | Seuil | Latence / email | Coût / 1 000 emails | Réponses invalides |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| logreg | 0.9828 | 0.9828 | 0.9828 | 0.9977 | 0.558 | 1.3 ms (CPU) | 0.0000026 € | - |
| xgboost | 0.9714 | 0.9659 | 0.9770 | 0.9975 | 0.554 | 3.9 ms (CPU) | 0.0000080 € | - |
