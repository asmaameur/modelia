"""Tests for modelia/models.py."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression

from modelia.models import (
    MODELS,
    RANDOM_STATE,
    create_model,
    get_hyperparameters,
    get_model_names,
)

# Every (problem type, model name) pair of the catalog, for parametrized tests
ALL_MODELS = [
    (problem_type, model_name)
    for problem_type in MODELS
    for model_name in MODELS[problem_type]
]


def test_model_names():
    assert get_model_names("classification") == [
        "Logistic Regression", "Decision Tree", "Random Forest",
        "K-Nearest Neighbors", "Gradient Boosting",
    ]
    assert get_model_names("regression")[0] == "Linear Regression"


def test_create_model_with_default_values():
    model = create_model("classification", "Random Forest")
    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 100
    assert model.max_depth == 10
    assert model.random_state == RANDOM_STATE  # fixed setting


def test_create_model_with_chosen_values():
    model = create_model("classification", "Random Forest", {"n_estimators": 50})
    assert model.n_estimators == 50
    assert model.max_depth == 10  # not given -> default


def test_create_model_without_hyperparameters():
    assert get_hyperparameters("regression", "Linear Regression") == {}
    assert isinstance(create_model("regression", "Linear Regression"), LinearRegression)


def test_unknown_hyperparameter_raises_error():
    with pytest.raises(ValueError, match="Unknown hyperparameter"):
        create_model("classification", "K-Nearest Neighbors", {"n_trees": 3})


def test_out_of_range_value_raises_error():
    with pytest.raises(ValueError, match="between 1 and 50"):
        create_model("classification", "K-Nearest Neighbors", {"n_neighbors": 0})


def test_unknown_model_raises_error():
    with pytest.raises(KeyError):
        create_model("classification", "Linear Regression")  # regression only


def test_every_default_is_inside_its_range():
    for problem_type, model_name in ALL_MODELS:
        for name, spec in get_hyperparameters(problem_type, model_name).items():
            assert spec["min"] <= spec["default"] <= spec["max"], (model_name, name)


@pytest.mark.parametrize("problem_type, model_name", ALL_MODELS)
def test_every_model_can_learn(problem_type, model_name):
    """Each model trains and predicts on a tiny dataset without errors."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = (X[:, 0] > 0).astype(int) if problem_type == "classification" else X[:, 0] * 2
    model = create_model(problem_type, model_name)
    model.fit(X, y)
    assert len(model.predict(X)) == 60
