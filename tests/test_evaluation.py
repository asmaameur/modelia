"""Tests for modelia/evaluation.py."""

import pandas as pd
import pytest

from modelia.evaluation import (
    check_overfitting,
    classification_metrics,
    compare_models,
    confusion_matrix_table,
    cross_validate_model,
    evaluate_model,
    get_positive_class,
    regression_metrics,
)
from modelia.training import train_model

# 5 clients. Confusion matrix for "yes":
#   true positive = 1 (row 0), false negative = 1 (row 1),
#   false positive = 1 (row 2), true negative = 2 (rows 3, 4)
Y_TRUE = ["yes", "yes", "no", "no", "no"]
Y_PRED = ["yes", "no", "yes", "no", "no"]


# ---------- get_positive_class ----------

def test_positive_class_is_the_rarer_class():
    assert get_positive_class(pd.Series(["no", "no", "no", "yes"])) == "yes"


def test_positive_class_with_a_tie_is_always_the_same():
    assert get_positive_class(pd.Series(["b", "a", "b", "a"])) == "a"


def test_no_positive_class_with_three_classes():
    assert get_positive_class(pd.Series(["a", "b", "c"])) is None


# ---------- classification_metrics ----------

def test_classification_metrics_by_hand():
    metrics = classification_metrics(Y_TRUE, Y_PRED, positive_class="yes")
    assert metrics["accuracy"] == pytest.approx(3 / 5)   # 3 correct answers out of 5
    assert metrics["precision"] == pytest.approx(1 / 2)  # said "yes" twice, right once
    assert metrics["recall"] == pytest.approx(1 / 2)     # 2 real "yes", found 1
    assert metrics["f1"] == pytest.approx(1 / 2)
    assert metrics["roc_auc"] is None                    # no probabilities given


def test_roc_auc_by_hand():
    # Scores of the 2 real "yes": 0.9 and 0.4. Scores of the 3 real "no": 0.6, 0.2, 0.1.
    # Pairs (yes, no) where the "yes" has the higher score: 0.9 beats all 3, 0.4 beats 2
    # -> 5 out of 6 pairs are ranked correctly.
    metrics = classification_metrics(Y_TRUE, Y_PRED, "yes", positive_scores=[0.9, 0.4, 0.6, 0.2, 0.1])
    assert metrics["roc_auc"] == pytest.approx(5 / 6)


def test_model_that_always_says_no():
    """The accuracy trap: high accuracy, but it never finds a "yes"."""
    y_true = ["no"] * 9 + ["yes"]
    metrics = classification_metrics(y_true, ["no"] * 10, positive_class="yes")
    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["precision"] == 0  # zero_division=0: no error
    assert metrics["recall"] == 0
    assert metrics["f1"] == 0


def test_classification_metrics_with_three_classes():
    metrics = classification_metrics(["a", "b", "c"], ["a", "b", "b"])
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    # recall per class: a = 1, b = 1, c = 0 -> macro average = 2/3
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["roc_auc"] is None


# ---------- confusion_matrix_table ----------

def test_confusion_matrix_by_hand():
    table = confusion_matrix_table(Y_TRUE, Y_PRED)
    assert table.index.tolist() == ["Real: no", "Real: yes"]
    assert table.columns.tolist() == ["Predicted: no", "Predicted: yes"]
    assert table.loc["Real: no"].tolist() == [2, 1]   # 2 true negatives, 1 false positive
    assert table.loc["Real: yes"].tolist() == [1, 1]  # 1 false negative, 1 true positive


def test_confusion_matrix_total_is_number_of_rows():
    assert confusion_matrix_table(Y_TRUE, Y_PRED).values.sum() == len(Y_TRUE)


def test_confusion_matrix_includes_a_never_predicted_class():
    # The model never predicts "yes", but the "Predicted: yes" column still exists
    table = confusion_matrix_table(["no", "yes"], ["no", "no"])
    assert table["Predicted: yes"].tolist() == [0, 0]


def test_confusion_matrix_with_three_classes():
    table = confusion_matrix_table(["a", "b", "c"], ["a", "b", "b"])
    assert table.shape == (3, 3)
    assert table.loc["Real: c", "Predicted: b"] == 1  # the one mistake


# ---------- regression_metrics ----------

def test_regression_metrics_by_hand():
    # errors: 1, 0, 1
    metrics = regression_metrics([1, 2, 3], [2, 2, 4])
    assert metrics["mae"] == pytest.approx(2 / 3)            # (1 + 0 + 1) / 3
    assert metrics["rmse"] == pytest.approx((2 / 3) ** 0.5)  # square root of (1 + 0 + 1) / 3
    assert metrics["r2"] == pytest.approx(0)                 # no better than predicting the mean


def test_perfect_regression():
    metrics = regression_metrics([10, 20, 30], [10, 20, 30])
    assert metrics["mae"] == 0 and metrics["r2"] == 1


# ---------- evaluate_model and compare_models ----------

def test_evaluate_model_scores_train_and_test(prepared):
    pipeline = train_model(prepared, "Logistic Regression")["pipeline"]
    evaluation = evaluate_model(pipeline, prepared)
    assert set(evaluation) == {"train", "test"}
    assert set(evaluation["test"]) == {"accuracy", "precision", "recall", "f1", "roc_auc"}
    assert 0 <= evaluation["test"]["roc_auc"] <= 1


def test_evaluate_regression_model(prepared_regression):
    pipeline = train_model(prepared_regression, "Linear Regression")["pipeline"]
    evaluation = evaluate_model(pipeline, prepared_regression)
    # price = 100 + 5 × size exactly, so a straight line is perfect
    assert evaluation["test"]["r2"] == pytest.approx(1)


def test_compare_models_puts_best_model_first():
    evaluations = {
        "Model A": {"train": {"f1": 0.25}, "test": {"accuracy": 0.9, "f1": 0.2}},
        "Model B": {"train": {"f1": 0.95}, "test": {"accuracy": 0.8, "f1": 0.6}},
    }
    table = compare_models(evaluations, "classification")
    assert table["model"].tolist() == ["Model B", "Model A"]  # sorted by F1, not accuracy
    assert table["train f1"].tolist() == [0.95, 0.25]
    assert table["overfitting"].tolist() == [True, False]  # gap 0.35 vs 0.05


# ---------- check_overfitting ----------

def test_overfitting_detected():
    result = check_overfitting({"train": {"f1": 0.90}, "test": {"f1": 0.70}}, "classification")
    assert result["gap"] == pytest.approx(0.20)
    assert result["overfitting"] is True


def test_no_overfitting_with_a_small_gap():
    result = check_overfitting({"train": {"r2": 0.80}, "test": {"r2": 0.75}}, "regression")
    assert result["overfitting"] is False


def test_overfitting_with_a_custom_gap():
    evaluation = {"train": {"f1": 0.80}, "test": {"f1": 0.75}}
    assert check_overfitting(evaluation, "classification", max_gap=0.01)["overfitting"] is True


# ---------- cross_validate_model ----------

def test_cross_validation_returns_one_score_per_fold(prepared):
    result = cross_validate_model(prepared, "Logistic Regression", folds=3)
    assert result["metric"] == "f1"
    assert len(result["scores"]) == 3
    assert result["mean"] == pytest.approx(sum(result["scores"]) / 3, abs=0.001)
    assert result["std"] >= 0


def test_cross_validation_is_reproducible(prepared):
    first = cross_validate_model(prepared, "Decision Tree")
    second = cross_validate_model(prepared, "Decision Tree")
    assert first["scores"] == second["scores"]  # same folds every time (random_state)


def test_cross_validation_for_regression(prepared_regression):
    result = cross_validate_model(prepared_regression, "Linear Regression")
    assert result["metric"] == "r2"
    assert result["mean"] == pytest.approx(1)  # a straight line fits perfectly


def test_cross_validation_needs_two_folds(prepared):
    with pytest.raises(ValueError, match="at least 2 folds"):
        cross_validate_model(prepared, "Decision Tree", folds=1)


def test_compare_models_with_no_models():
    assert compare_models({}, "classification").empty
