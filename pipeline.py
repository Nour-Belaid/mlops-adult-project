"""
pipeline.py : orchestration Prefect du pipeline ML (projet Adult).
Chaque étape est une task, chaque scénario est un flow.
"""

import sys

from prefect import flow, get_run_logger, task

from function import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

TRAIN_PATH = "adult.data"
TEST_PATH = "adult.test"
MODEL_PATH = "model.joblib"


@task(name="prepare-data")
def task_prepare():
    logger = get_run_logger()
    data = prepare_data(TRAIN_PATH, TEST_PATH)
    logger.info("Data preparation complete.")
    return data


@task(name="train-model", retries=2, retry_delay_seconds=5)
def task_train(X_train, y_train, model_type="tree"):
    logger = get_run_logger()
    model = train_model(X_train, y_train, model_type=model_type)
    logger.info("Training complete.")
    return model


@task(name="save-model")
def task_save(model):
    save_model(model, MODEL_PATH)


@task(name="load-model")
def task_load():
    return load_model(MODEL_PATH)


@task(name="evaluate-model")
def task_evaluate(model, X_test, y_test):
    logger = get_run_logger()
    metrics = evaluate_model(model, X_test, y_test)
    logger.info(f"Accuracy={metrics['accuracy']:.4f} F1={metrics['f1']:.4f}")
    return metrics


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


@flow(name="all", log_prints=True)
def flow_all(model_type: str = "tree"):
    X_train, X_test, y_train, y_test, _ = task_prepare()
    model = task_train(X_train, y_train, model_type)
    task_save(model)
    task_evaluate(model, X_test, y_test)


FLOWS = {
    "prepare": flow_prepare,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "all": flow_all,
}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "all"
    FLOWS[name]()
