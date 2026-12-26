"""Tests for modelia/explainability.py."""

import numpy as np
import pandas as pd
import pytest
from conftest import build_prepared

from modelia.explainability import (
    compute_shap_values,
    explain_row,
    global_shap_importance,
    importance_scoring,
    original_columns_of_features,
    permutation_feature_importance,
    sample_rows,
    shap_units,
    supports_shap,
)
from modelia.preprocessing import build_preprocessor
from modelia.training import train_model


@pytest.fixture
def signal_and_noise():
    """400 rows: the target depends ONLY on "signal". "noise" is random."""
    rng = np.random.default_rng(0)
    signal = rng.normal(size=400)
    df = pd.DataFrame({
        "signal": signal,
        "noise": rng.normal(size=400),
        "color": rng.choice(["red", "blue"], size=400),  # random too
        "y": np.where(signal > 0, "yes", "no"),
    })
    return build_prepared(df, "y", "classification")


# ---------- sample_rows ----------

def test_sample_rows_limits_the_size():
    X = pd.DataFrame({"a": range(100)})
    X_sample, y_sample = sample_rows(X, pd.Series(range(100)), size=10)
    assert len(X_sample) == 10
    assert X_sample.index.tolist() == y_sample.index.tolist()  # X and y still match


def test_sample_rows_keeps_small_data_unchanged():
    X = pd.DataFrame({"a": range(5)})
    X_sample, _ = sample_rows(X, pd.Series(range(5)), size=10)
    assert len(X_sample) == 5


# ---------- importance_scoring ----------

def test_importance_scoring(prepared, prepared_regression):
    assert importance_scoring(prepared) == "roc_auc"
    assert importance_scoring(prepared_regression) == "r2"


# ---------- permutation_feature_importance ----------

def test_important_column_comes_first(signal_and_noise):
    pipeline = train_model(signal_and_noise, "Decision Tree")["pipeline"]
    table = permutation_feature_importance(pipeline, signal_and_noise)
    assert table["column"].tolist()[0] == "signal"
    assert set(table["column"]) == {"signal", "noise", "color"}  # original columns, not one-hot


def test_random_columns_have_almost_no_importance(signal_and_noise):
    pipeline = train_model(signal_and_noise, "Logistic Regression")["pipeline"]
    table = permutation_feature_importance(pipeline, signal_and_noise).set_index("column")
    assert table.loc["signal", "importance"] > 0.3
    assert abs(table.loc["noise", "importance"]) < 0.05
    assert abs(table.loc["color", "importance"]) < 0.05


def test_importance_for_regression(prepared_regression):
    pipeline = train_model(prepared_regression, "Linear Regression")["pipeline"]
    table = permutation_feature_importance(pipeline, prepared_regression)
    assert table["column"].tolist()[0] == "size"  # price depends only on size


# ---------- supports_shap and shap_units ----------

def test_supports_shap(prepared):
    assert supports_shap(train_model(prepared, "Gradient Boosting")["pipeline"], prepared)
    assert supports_shap(train_model(prepared, "Logistic Regression")["pipeline"], prepared)
    assert not supports_shap(train_model(prepared, "K-Nearest Neighbors")["pipeline"], prepared)


def test_no_shap_with_three_classes():
    df = pd.DataFrame({"x": range(60), "y": ["a", "b", "c"] * 20})
    three_classes = build_prepared(df, "y", "classification")
    pipeline = train_model(three_classes, "Decision Tree")["pipeline"]
    assert not supports_shap(pipeline, three_classes)


def test_shap_units(prepared, prepared_regression):
    assert shap_units(train_model(prepared, "Random Forest")["pipeline"], "classification") == "probability"
    assert "log-odds" in shap_units(train_model(prepared, "Gradient Boosting")["pipeline"], "classification")
    assert shap_units(train_model(prepared_regression, "Linear Regression")["pipeline"], "regression") == "units of the target"


# ---------- original_columns_of_features ----------

def test_original_columns_with_similar_names():
    # "job_type" looks like a category of "job", but it is a separate column
    X = pd.DataFrame({
        "age": [30, 40, 50],
        "job": ["nurse", "pilot", "nurse"],
        "job_type": ["full", "part", "full"],
    })
    preprocessor = build_preprocessor(["age"], ["job", "job_type"]).fit(X)
    assert list(preprocessor.get_feature_names_out()) == [
        "age", "job_nurse", "job_pilot", "job_type_full", "job_type_part",
    ]
    assert original_columns_of_features(preprocessor) == ["age", "job", "job", "job_type", "job_type"]


# ---------- compute_shap_values ----------

def test_shap_values_are_grouped_by_original_column(signal_and_noise):
    pipeline = train_model(signal_and_noise, "Gradient Boosting")["pipeline"]
    X = signal_and_noise["X_test"]
    result = compute_shap_values(pipeline, X, positive_class="yes")
    assert list(result["values"].columns) == ["signal", "noise", "color"]  # not color_blue, color_red
    assert result["values"].index.tolist() == X.index.tolist()


@pytest.mark.parametrize("model_name, output", [
    ("Decision Tree", "probability"),    # SHAP explains the probability of "yes"
    ("Gradient Boosting", "log-odds"),   # SHAP explains the raw score
    ("Logistic Regression", "log-odds"),
])
def test_starting_point_plus_pushes_equals_model_output(signal_and_noise, model_name, output):
    """SHAP's promise: base value + sum of contributions = the model's output."""
    pipeline = train_model(signal_and_noise, model_name)["pipeline"]
    X = signal_and_noise["X_test"]
    result = compute_shap_values(pipeline, X, positive_class="yes")
    reconstructed = result["base_value"] + result["values"].sum(axis=1)

    if output == "probability":
        yes_index = list(pipeline.classes_).index("yes")
        expected = pipeline.predict_proba(X)[:, yes_index]
    else:
        expected = pipeline.decision_function(X)
    assert reconstructed.to_numpy() == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("model_name", ["Decision Tree", "Random Forest", "Gradient Boosting"])
def test_shap_does_not_crash_when_a_value_lies_on_a_split(model_name):
    # Found by the app smoke test: on this data a scaled "age" value lies exactly on a
    # tree split, and SHAP's own additivity check used to raise an ExplainerError.
    rng = np.random.default_rng(42)
    age = rng.integers(20, 70, size=200)
    job = rng.choice(["teacher", "nurse", "pilot"], size=200)
    df = pd.DataFrame({"age": age, "job": job, "y": np.where((age > 45) | (job == "pilot"), "yes", "no")})
    prepared = build_prepared(df, "y", "classification")

    pipeline = train_model(prepared, model_name)["pipeline"]
    result = compute_shap_values(pipeline, prepared["X_test"], positive_class="yes")
    assert list(result["values"].columns) == ["age", "job"]


def test_shap_for_regression(prepared_regression):
    pipeline = train_model(prepared_regression, "Linear Regression")["pipeline"]
    X = prepared_regression["X_test"]
    result = compute_shap_values(pipeline, X)
    reconstructed = result["base_value"] + result["values"].sum(axis=1)
    assert reconstructed.to_numpy() == pytest.approx(pipeline.predict(X), abs=1e-6)


# ---------- global and local explanations ----------

def test_global_shap_importance_puts_signal_first(signal_and_noise):
    pipeline = train_model(signal_and_noise, "Gradient Boosting")["pipeline"]
    result = compute_shap_values(pipeline, signal_and_noise["X_test"], positive_class="yes")
    table = global_shap_importance(result["values"])
    assert table["column"].tolist()[0] == "signal"
    assert (table["mean_abs_shap"] >= 0).all()


def test_explain_row():
    shap_values = pd.DataFrame({"age": [0.1, -0.5], "job": [0.3, 0.2]}, index=[10, 11])
    X = pd.DataFrame({"age": [30, 60], "job": ["nurse", "pilot"]}, index=[10, 11])
    table = explain_row(shap_values, X, 11)
    assert table["column"].tolist() == ["age", "job"]       # |-0.5| > |0.2|: biggest push first
    assert table["value"].tolist() == [60, "pilot"]         # this client's own values
    assert table["contribution"].tolist() == [-0.5, 0.2]
