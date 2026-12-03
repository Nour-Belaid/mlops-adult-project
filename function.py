"""
function.py
Pipeline ML modulaire pour le projet Adult (prédiction de income >50K).
Issu du notebook AdultProject (CRISP-DM) : préparation, entraînement,
évaluation, sauvegarde et chargement du modèle.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

COLUMNS = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]
CAT_COLS = [
    "workclass",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "native_country",
]
QUANT_COLS = [
    "age",
    "fnlwgt",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]


def _load_raw(train_path, test_path=None):
    """Charge adult.data (et adult.test si fourni) dans un seul DataFrame."""
    train = pd.read_csv(
        train_path, names=COLUMNS, sep=",", skipinitialspace=True, na_values="?"
    )
    if test_path is None:
        return train
    test = pd.read_csv(
        test_path,
        names=COLUMNS,
        sep=",",
        skipinitialspace=True,
        na_values="?",
        skiprows=1,
    )
    return pd.concat([train, test], ignore_index=True)


def prepare_data(train_path, test_path=None, test_size=0.20, random_state=42):
    """
    Charge et prétraite les données.

    Étapes : fusion train/test, nettoyage de income, imputation par le mode,
    suppression des doublons, log1p sur les gains/pertes, feature engineering
    (work_intensity, age_group), encodage, suppression de education et fnlwgt,
    split stratifié, puis standardisation (scaler ajusté sur le train seul).

    Retourne : X_train, X_test, y_train, y_test, scaler
    """
    df = _load_raw(train_path, test_path)

    # Nettoyage de la cible (adult.test : "<=50K." / ">50K.")
    df["income"] = (
        df["income"].astype(str).str.strip().str.replace(".", "", regex=False)
    )

    # Valeurs manquantes : imputation par le mode
    for col in ["workclass", "occupation", "native_country"]:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Doublons
    df = df.drop_duplicates().reset_index(drop=True)

    # Transformation logarithmique
    df["capital_gain"] = np.log1p(df["capital_gain"])
    df["capital_loss"] = np.log1p(df["capital_loss"])

    # Feature engineering (calculé avant la standardisation)
    df["work_intensity"] = pd.cut(
        df["hours_per_week"], bins=[0, 34, 40, 50, 100], labels=[0, 1, 2, 3]
    ).astype(int)
    df["age_group"] = pd.cut(
        df["age"],
        bins=[0, 25, 35, 45, 55, 65, 100],
        labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"],
    )

    # Encodage
    df = pd.get_dummies(
        df, columns=CAT_COLS + ["age_group"], drop_first=True, dtype=int
    )
    df["sex"] = df["sex"].map({"Male": 1, "Female": 0})
    df["income"] = (df["income"] == ">50K").astype(int)

    # Suppression des variables redondantes / inutiles
    df = df.drop(columns=["education", "fnlwgt"])

    y = df["income"]
    X = df.drop(columns=["income"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Standardisation : ajustée sur le train uniquement (évite la fuite de données)
    quant = [c for c in QUANT_COLS if c in X_train.columns]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[quant] = scaler.fit_transform(X_train[quant])
    X_test[quant] = scaler.transform(X_test[quant])

    return X_train, X_test, y_train, y_test, scaler


def train_model(X_train, y_train, model_type="tree", n_neighbors=13, random_state=42):
    """
    Entraîne un modèle de classification.
    model_type : "tree" (arbre de décision, modèle retenu) ou "knn".
    """
    if model_type == "tree":
        model = DecisionTreeClassifier(
            criterion="gini",
            max_depth=5,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=random_state,
        )
    elif model_type == "knn":
        model = KNeighborsClassifier(n_neighbors=n_neighbors)
    else:
        raise ValueError("model_type doit être 'tree' ou 'knn'")
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """Évalue le modèle et retourne un dictionnaire de métriques."""
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }
    print(f"Accuracy  : {metrics['accuracy']:.4f}")
    print(f"Precision : {metrics['precision']:.4f}")
    print(f"Recall    : {metrics['recall']:.4f}")
    print(f"F1-score  : {metrics['f1']:.4f}")
    print("Matrice de confusion :")
    print(metrics["confusion_matrix"])
    print(classification_report(y_test, y_pred, target_names=["<=50K", ">50K"]))
    return metrics


def save_model(model, path="model.joblib"):
    """Sauvegarde le modèle entraîné avec joblib."""
    joblib.dump(model, path)
    print(f"Modèle sauvegardé : {path}")


def load_model(path="model.joblib"):
    """Charge un modèle sauvegardé avec joblib."""
    model = joblib.load(path)
    print(f"Modèle chargé : {path}")
    return model


def run_pipeline(
    train_path,
    test_path=None,
    model_path="model.joblib",
    model_type="tree",
    retrain=True,
):
    """
    Pipeline complet et automatique :
    préparation -> entraînement -> sauvegarde -> évaluation.

    Si retrain=False et que le modèle existe déjà, il est rechargé
    au lieu d'être réentraîné.
    Retourne : (model, metrics)
    """
    print("=== 1/4 Préparation des données ===")
    X_train, X_test, y_train, y_test, _ = prepare_data(train_path, test_path)
    print(f"Données prêtes : train {X_train.shape}, test {X_test.shape}")

    if retrain or not os.path.exists(model_path):
        print(f"=== 2/4 Entraînement ({model_type}) ===")
        model = train_model(X_train, y_train, model_type=model_type)
        print("=== 3/4 Sauvegarde du modèle ===")
        save_model(model, model_path)
    else:
        print("=== 2-3/4 Chargement du modèle existant ===")
        model = load_model(model_path)

    print("=== 4/4 Évaluation ===")
    metrics = evaluate_model(model, X_test, y_test)
    return model, metrics


def predict_model(model, X):
    return model.predict(X)
