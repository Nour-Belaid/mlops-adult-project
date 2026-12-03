"""
pipeline.py : orchestration Prefect du pipeline ML (projet Adult).
Chaque étape est une task, chaque scénario est un flow.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from prefect import flow, get_run_logger, task

import main as app

# Les étapes qualité/sécurité ne ciblent que nos fichiers (pas le venv !)
CODE_FILES = ["function.py", "main.py", "pipeline.py"]
REPO_URL = "https://github.com/Nour-Belaid/mlops-adult-project.git"


def _run(cmd):
    subprocess.run(cmd, check=True)


# ----------------------------- TASKS -----------------------------
@task(name="git-pull")
def task_git_pull():
    if Path(".git").exists():
        _run(["git", "pull", "origin", "main"])
    else:
        _run(["git", "clone", REPO_URL])
    get_run_logger().info("Project fetched from Git.")


@task(name="install-dependencies")
def task_install():
    _run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    get_run_logger().info("Dependencies installed.")


@task(name="format-code")
def task_format():
    _run([sys.executable, "-m", "black", *CODE_FILES])
    get_run_logger().info("Code formatted (black).")


@task(name="quality-code")
def task_quality():
    _run([sys.executable, "-m", "flake8", "--max-line-length", "100", *CODE_FILES])
    get_run_logger().info("Quality check passed (flake8).")


@task(name="security-code")
def task_security():
    # -ll : n'échoue que pour les alertes de sévérité moyenne ou haute
    _run([sys.executable, "-m", "bandit", "-q", "-ll", *CODE_FILES])
    get_run_logger().info("Security check passed (bandit).")


@task(name="run-tests")
def task_tests():
    _run([sys.executable, "-m", "pytest", "-q", "test_model.py"])
    get_run_logger().info("Tests passed.")


@task(name="prepare-data")
def task_prepare():
    data = app.prepare()
    get_run_logger().info("Data preparation complete.")
    return data


@task(name="train-model", retries=2, retry_delay_seconds=5)
def task_train(X_train, y_train, model_type="tree"):
    model = app.train(X_train, y_train, model_type)
    get_run_logger().info("Training complete.")
    return model


@task(name="save-model")
def task_save(model):
    app.save(model)


@task(name="load-model")
def task_load():
    return app.load()


@task(name="evaluate-model")
def task_evaluate(model, X_test, y_test):
    metrics = app.evaluate(model, X_test, y_test)
    get_run_logger().info(f"Accuracy={metrics['accuracy']:.4f} F1={metrics['f1']:.4f}")
    return metrics


@task(name="predict")
def task_predict(model, X):
    preds = app.predict(model, X)
    get_run_logger().info(f"Predictions (5 premières) : {preds[:5].tolist()}")
    return preds


@task(name="clean-artifacts")
def task_clean():
    Path(app.MODEL_PATH).unlink(missing_ok=True)
    get_run_logger().info(f"{app.MODEL_PATH} removed.")


# ----------------------------- FLOWS -----------------------------
@flow(name="install", log_prints=True)
def flow_install():
    task_git_pull()
    task_install()


@flow(name="code", log_prints=True)
def flow_code():
    task_format()
    task_quality()
    task_security()
    task_tests()


@flow(name="prepare", log_prints=True)
def flow_prepare():
    X_train, X_test, y_train, y_test, _ = task_prepare()
    print(f"Train {X_train.shape}, test {X_test.shape}")


@flow(name="train", log_prints=True)
def flow_train(model_type: str = "tree"):
    X_train, X_test, y_train, y_test, _ = task_prepare()
    model = task_train(X_train, y_train, model_type)
    task_save(model)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    X_train, X_test, y_train, y_test, _ = task_prepare()
    model = task_load()
    task_evaluate(model, X_test, y_test)


@flow(name="predict", log_prints=True)
def flow_predict():
    X_train, X_test, y_train, y_test, _ = task_prepare()
    model = task_load()
    task_predict(model, X_test)


@flow(name="clean", log_prints=True)
def flow_clean():
    task_clean()


@flow(name="all", log_prints=True)
def flow_all(model_type: str = "tree"):
    task_git_pull()
    # étapes code AVANT la préparation des données
    task_format()
    task_quality()
    task_security()
    task_tests()
    X_train, X_test, y_train, y_test, _ = task_prepare()
    model = task_train(X_train, y_train, model_type)
    task_save(model)
    task_evaluate(model, X_test, y_test)


FLOWS = {
    "install": flow_install,
    "code": flow_code,
    "prepare": flow_prepare,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "predict": flow_predict,
    "clean": flow_clean,
    "all": flow_all,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=list(FLOWS), default="all")
    FLOWS[parser.parse_args().flow]()
