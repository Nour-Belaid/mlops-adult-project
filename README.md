# MLOps - Projet Adult

Pipeline ML modulaire pour prédire si le revenu dépasse 50K (dataset Adult).

## Fichiers
- function.py : préparation des données, entraînement, évaluation, sauvegarde et chargement du modèle, et `run_pipeline` qui enchaîne tout
- main.py : lance le pipeline complet en ligne de commande
- .github/workflows/ml_pipeline.yml : exécution automatique à chaque push

## Utilisation
```bash
python main.py
python main.py --model-type knn
python main.py --no-retrain
```

## Résultats (arbre de décision)
Accuracy 0.8566, Precision 0.7710, Recall 0.5706, F1 0.6558
