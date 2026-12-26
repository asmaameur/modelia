"""Tests for modelia/prediction.py."""

import time

import pandas as pd
import pytest

from modelia.prediction import (
    PredictionError,
    input_fields,
    list_saved_models,
    predict,
    unseen_categories,
    validate_input,
)
from modelia.training import load_model, save_model, train_model


@pytest.fixture
def saved(prepared, tmp_path):
    """A model trained on the shared "prepared" fixture (columns: age, job), saved and loaded."""
    path = save_model(train_model(prepared, "Logistic Regression"), prepared, folder=tmp_path)
    return load_model(path)


# ---------- list_saved_models ----------

def test_list_saved_models_newest_first(tmp_path):
    old = tmp_path / "old.joblib"
    old.write_text("x")
    time.sleep(0.05)
    new = tmp_path / "new.joblib"
    new.write_text("x")
    (tmp_path / "notes.txt").write_text("not a model")
    assert list_saved_models(tmp_path) == [new, old]


def test_list_saved_models_missing_folder(tmp_path):
    assert list_saved_models(tmp_path / "missing") == []


# ---------- input_fields ----------

def test_input_fields_come_from_the_training_data(saved, prepared):
    fields = {field["column"]: field for field in input_fields(saved)}
    assert list(fields) == ["age", "job"]  # same order as training

    assert fields["age"]["kind"] == "number"
    # age holds whole numbers, so the default is the median rounded to a whole number
    assert saved["integer_columns"] == ["age"]
    assert fields["age"]["default"] == round(prepared["X_train"]["age"].median())
    assert isinstance(fields["age"]["default"], int)

    assert fields["job"]["kind"] == "category"
    assert fields["job"]["options"] == ["nurse", "pilot", "teacher"]
    assert fields["job"]["default"] == prepared["X_train"]["job"].mode()[0]


def test_input_fields_for_a_model_saved_without_integer_columns(saved, prepared):
    # Models saved before "integer_columns" existed still work, with decimal defaults
    del saved["integer_columns"]
    fields = {field["column"]: field for field in input_fields(saved)}
    assert fields["age"]["default"] == prepared["X_train"]["age"].median()
    assert isinstance(fields["age"]["default"], float)


# ---------- validate_input ----------

def test_validate_input_keeps_model_columns_in_order(saved):
    df = pd.DataFrame({"job": ["nurse"], "y": ["yes"], "age": [40]})  # extra target column
    data = validate_input(df, saved)
    assert list(data.columns) == ["age", "job"]


def test_validate_input_missing_column(saved):
    with pytest.raises(PredictionError, match="Missing column.*age"):
        validate_input(pd.DataFrame({"job": ["nurse"]}), saved)


def test_validate_input_text_in_number_column(saved):
    with pytest.raises(PredictionError, match="'age' must contain numbers"):
        validate_input(pd.DataFrame({"age": ["forty"], "job": ["nurse"]}), saved)


def test_validate_input_converts_numbers_written_as_text(saved):
    data = validate_input(pd.DataFrame({"age": ["40", None], "job": ["nurse", "pilot"]}), saved)
    assert data["age"].tolist()[0] == 40
    assert pd.isna(data["age"].tolist()[1])  # empty cells are allowed (filled by the pipeline)


def test_validate_input_no_rows(saved):
    with pytest.raises(PredictionError, match="no rows"):
        validate_input(pd.DataFrame({"age": [], "job": []}), saved)


def test_validate_input_applies_placeholder_setting(saved):
    saved["placeholder_option"] = "Treat as missing"
    data = validate_input(pd.DataFrame({"age": [40], "job": ["unknown"]}), saved)
    assert data["job"].isna().all()


# ---------- unseen_categories ----------

def test_unseen_categories(saved):
    data = pd.DataFrame({"age": [30, 40, 50], "job": ["nurse", "astronaut", None]})
    assert unseen_categories(data, saved) == {"job": ["astronaut"]}


def test_no_unseen_categories(saved):
    assert unseen_categories(pd.DataFrame({"age": [30], "job": ["pilot"]}), saved) == {}


# ---------- predict ----------

def test_predict_classification(saved):
    data = validate_input(pd.DataFrame({"age": [25, 70], "job": ["nurse", "astronaut"]}), saved)
    results = predict(saved, data)
    assert list(results.columns) == ["age", "job", "prediction", "probability no", "probability yes"]
    assert set(results["prediction"]) <= {"no", "yes"}
    # the probabilities of each row add up to 1
    assert (results["probability no"] + results["probability yes"]).round(3).tolist() == [1.0, 1.0]


def test_predict_gives_same_answer_as_the_pipeline(saved, prepared):
    data = validate_input(prepared["X_test"], saved)
    results = predict(saved, data)
    assert results["prediction"].tolist() == saved["pipeline"].predict(prepared["X_test"]).tolist()


def test_predict_regression(prepared_regression, tmp_path):
    trained = train_model(prepared_regression, "Linear Regression")
    saved = load_model(save_model(trained, prepared_regression, folder=tmp_path))
    data = validate_input(pd.DataFrame({"size": [10], "city": ["Tunis"]}), saved)
    results = predict(saved, data)
    assert results["prediction"].tolist() == pytest.approx([150])  # price = 100 + 5 × size
    assert "probability" not in " ".join(results.columns)
