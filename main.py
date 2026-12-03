"""
main.py : point d'entrée du projet. Expose les fonctions appelées par les
tasks Prefect (pipeline.py) et permet de lancer le pipeline complet.

Exemples :
  python main.py
  python main.py --model-type knn
  python main.py --no-retrain
"""

import argparse

from function import (
    evaluate_model,
    load_model,
    predict_model,
    prepare_data,
    run_pipeline,
    save_model,
    train_model,
)

TRAIN_PATH = "adult.data"
TEST_PATH = "adult.test"
MODEL_PATH = "model.joblib"


# --- Fonctions appelées par les tasks Prefect ---
def prepare():
    return prepare_data(TRAIN_PATH, TEST_PATH)


def train(X_train, y_train, model_type="tree"):
    return train_model(X_train, y_train, model_type=model_type)


def save(model):
    save_model(model, MODEL_PATH)


def load():
    return load_model(MODEL_PATH)


def evaluate(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


def predict(model, X):
    return predict_model(model, X)


# --- Lancement direct (sans Prefect) ---
def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - projet Adult")
    parser.add_argument("--train-data", default=TRAIN_PATH)
    parser.add_argument("--test-data", default=TEST_PATH)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--model-type", choices=["tree", "knn"], default="tree")
    parser.add_argument("--no-retrain", action="store_true")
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
