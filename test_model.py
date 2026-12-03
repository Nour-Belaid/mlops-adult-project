import numpy as np
import pandas as pd
import pytest

from function import train_model


def _data():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    y = (X["a"] > 0).astype(int)
    return X, y


def test_train_model_tree_learns():
    X, y = _data()
    model = train_model(X, y, model_type="tree")
    assert (model.predict(X) == y).mean() > 0.9


def test_train_model_invalid_type():
    X, y = _data()
    with pytest.raises(ValueError):
        train_model(X, y, model_type="xyz")
