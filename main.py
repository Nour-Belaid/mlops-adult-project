"""
main.py : lance tout le pipeline MLOps automatiquement.

Exemples :
  python main.py
  python main.py --model-type knn
  python main.py --no-retrain
"""

import argparse

from function import run_pipeline


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - projet Adult")
    parser.add_argument("--train-data", default="adult.data",
                        help="Chemin de adult.data")
    parser.add_argument("--test-data", default="adult.test",
                        help="Chemin de adult.test")
    parser.add_argument("--model-path", default="model.joblib",
                        help="Fichier du modèle sauvegardé")
    parser.add_argument("--model-type", choices=["tree", "knn"], default="tree",
                        help="Algorithme à entraîner")
    parser.add_argument("--no-retrain", action="store_true",
                        help="Recharger le modèle existant au lieu de réentraîner")
    return parser.parse_args()


def main():
    args = parse_args()
    run_pipeline(
        train_path=args.train_data,
        test_path=args.test_data,
        model_path=args.model_path,
        model_type=args.model_type,
        retrain=not args.no_retrain,
    )


if __name__ == "__main__":
    main()
