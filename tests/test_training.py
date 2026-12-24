"""Tests for modelia/training.py."""

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from modelia.data_loader import get_column_types
from modelia.models import create_model
from modelia.preprocessing import split_data
from modelia.training import build_training_pipeline, load_model, save_model, train_model


@pytest.fixture
def prepared():
    """A small "prepared" dictionary, like the one the Preprocessing page creates."""
    df = pd.DataFrame({
        "age": list(range(20, 80)),
        "job": ["teacher", "nurse", "pilot"] * 20,
        "y": ["no", "yes"] * 30,
    })
    X_train, X_test, y_train, y_test = split_data(df, "y")
    column_types = get_column_types(X_train)
    return {
        "target": "y",
        "problem_type": "classification",
        "placeholder_option": "Keep as a category",
        "scale": True,
        "numerical_columns": column_types["numerical"],
        "categorical_columns": column_types["categorical"],
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def test_pipeline_has_preprocessing_then_model(prepared):
    pipeline = build_training_pipeline(prepared, create_model("classification", "Decision Tree"))
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["preprocessing", "model"]


def test_train_model_returns_fitted_pipeline(prepared):
    trained = train_model(prepared, "Random Forest", {"n_estimators": 20})
    assert trained["model_name"] == "Random Forest"
    assert trained["params"] == {"n_estimators": 20}
    assert trained["training_seconds"] >= 0
    # The pipeline accepts RAW data (text included) and prepares it itself
    predictions = trained["pipeline"].predict(prepared["X_test"])
    assert set(predictions) <= {"no", "yes"}
    assert len(predictions) == len(prepared["X_test"])


def test_train_model_uses_chosen_hyperparameters(prepared):
    trained = train_model(prepared, "K-Nearest Neighbors", {"n_neighbors": 3})
    assert trained["pipeline"].named_steps["model"].n_neighbors == 3


def test_save_and_load_model(prepared, tmp_path):
    trained = train_model(prepared, "Logistic Regression")
    path = save_model(trained, prepared, folder=tmp_path)

    assert path.exists()
    assert path.name.startswith("logistic_regression_")
    assert path.suffix == ".joblib"

    loaded = load_model(path)
    assert loaded["model_name"] == "Logistic Regression"
    assert loaded["target"] == "y"
    assert loaded["feature_columns"] == ["age", "job"]
    # The loaded pipeline gives exactly the same predictions as the original
    original = trained["pipeline"].predict(prepared["X_test"])
    reloaded = loaded["pipeline"].predict(prepared["X_test"])
    assert list(original) == list(reloaded)


def test_save_model_creates_missing_folder(prepared, tmp_path):
    trained = train_model(prepared, "Decision Tree")
    path = save_model(trained, prepared, folder=tmp_path / "new_folder")
    assert path.parent.name == "new_folder"


def test_load_missing_file_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")
