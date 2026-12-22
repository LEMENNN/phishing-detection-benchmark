# Comparaison sur un sous-échantillon de la validation

Les 500 mêmes emails pour tous les modèles (`data/splits/val_subsample_500.txt`, stratifié, graine fixe). Seuil : celui choisi sur la validation complète pour les modèles entraînés, 0,5 pour le LLM. Coût : énergie consommée pour 1 000 emails classés un par un, hypothèses dans `configs/cost.yaml`. Le test reste gelé jusqu'à la phase 5.

| Modèle | F1 | Précision | Rappel | ROC-AUC | Seuil | Latence / email | Coût / 1 000 emails | Réponses invalides |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| distilbert-chunk | 0.9855 | 0.9942 | 0.9770 | 0.9996 | 1.000 | 9.5 ms (GPU) | 0.000053 € | - |
| distilbert-truncate | 0.9885 | 0.9885 | 0.9885 | 0.9998 | 0.039 | 8.1 ms (GPU) | 0.000045 € | - |
| logreg | 0.9828 | 0.9828 | 0.9828 | 0.9977 | 0.558 | 1.3 ms (CPU) | 0.0000026 € | - |
| qwen3-4b-broad-fewshot | 0.7550 | 0.6129 | 0.9828 | 0.8257 | 0.500 | 1159.7 ms (GPU) | 0.0064 € | 0.0% |
| qwen3-4b-broad-zeroshot | 0.7478 | 0.6014 | 0.9885 | 0.8209 | 0.500 | 1095.3 ms (GPU) | 0.0061 € | 0.0% |
| qwen3-4b-strict-fewshot | 0.7419 | 0.5958 | 0.9828 | 0.8135 | 0.500 | 1143.5 ms (GPU) | 0.0064 € | 0.0% |
| qwen3-4b-strict-zeroshot | 0.8374 | 0.7328 | 0.9770 | 0.8937 | 0.500 | 1189.5 ms (GPU) | 0.0066 € | 0.0% |
| xgboost | 0.9714 | 0.9659 | 0.9770 | 0.9975 | 0.554 | 3.9 ms (CPU) | 0.0000080 € | - |
