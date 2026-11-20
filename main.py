"""
main.py : exécution des étapes du pipeline via la ligne de commande.

Exemples :
  python main.py --step all --train-data adult.data --test-data adult.test
  python main.py --step train --train-data adult.data --test-data adult.test
  python main.py --step evaluate --train-data adult.data --test-data adult.test
"""

import argparse

from function import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - projet Adult")
    parser.add_argument("--step", choices=["prepare", "train", "evaluate", "all"],
                        default="all", help="Étape à exécuter")
    parser.add_argument("--train-data", default="adult.data",
                        help="Chemin de adult.data (ou d'un CSV unique)")
    parser.add_argument("--test-data", default=None,
                        help="Chemin de adult.test (facultatif)")
    parser.add_argument("--model-path", default="model.joblib",
                        help="Fichier du modèle sauvegardé")
    parser.add_argument("--model-type", choices=["tree", "knn"], default="tree",
                        help="Algorithme à entraîner")
    return parser.parse_args()


def main():
    args = parse_args()

    X_train, X_test, y_train, y_test, _ = prepare_data(
        args.train_data, args.test_data
    )
    print(f"Données prêtes : train {X_train.shape}, test {X_test.shape}")
    if args.step == "prepare":
        return

    if args.step in ("train", "all"):
        model = train_model(X_train, y_train, model_type=args.model_type)
        save_model(model, args.model_path)
        if args.step == "train":
            return
    else:
        model = load_model(args.model_path)

    evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
