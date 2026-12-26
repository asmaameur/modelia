"""Tests for modelia/preprocessing.py."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelia.data_loader import load_dataset
from modelia.data_loader import get_column_types
from modelia.preprocessing import (
    PreprocessingError,
    build_preprocessor,
    detect_problem_type,
    identifier_like_columns,
    replace_placeholders,
    split_data,
)

BANK_DATASET = Path(__file__).parent.parent / "data" / "bank-full.csv"


@pytest.fixture
def classification_df():
    """100 clients: 80 "no" and 20 "yes" (an imbalanced target, like the bank)."""
    return pd.DataFrame({
        "age": range(100),
        "job": ["teacher", "nurse"] * 50,
        "y": ["no"] * 80 + ["yes"] * 20,
    })


# ---------- detect_problem_type ----------

@pytest.mark.parametrize("values, expected", [
    (["yes", "no", "yes"], "classification"),       # text
    ([0, 1, 1, 0], "classification"),               # numbers, only 2 distinct values
    (list(range(100)), "regression"),               # many distinct integers
    ([1.5, 2.25, 3.1, 4.8, 5.0, 6.2, 7.7, 8.1, 9.9, 10.4, 11.3], "regression"),  # 11 floats
])
def test_detect_problem_type(values, expected):
    assert detect_problem_type(pd.Series(values)) == expected


# ---------- replace_placeholders ----------

def test_replace_placeholders_turns_placeholders_into_nan():
    df = pd.DataFrame({"job": ["teacher", "unknown", " Unknown "], "age": [30, 40, 50]})
    result = replace_placeholders(df)
    assert result["job"].isna().tolist() == [False, True, True]
    assert result["age"].tolist() == [30, 40, 50]  # numerical columns are not touched


def test_replace_placeholders_does_not_modify_the_original():
    df = pd.DataFrame({"job": ["teacher", "unknown"], "age": [30, 40]})
    replace_placeholders(df)
    assert df["job"].tolist() == ["teacher", "unknown"]


def test_replace_placeholders_with_custom_list():
    df = pd.DataFrame({"answer": ["yes", "missing", "unknown"], "age": [1, 2, 3]})
    result = replace_placeholders(df, placeholders=["missing"])
    assert result["answer"].isna().tolist() == [False, True, False]


# ---------- split_data ----------

def test_split_data_sizes_and_columns(classification_df):
    X_train, X_test, y_train, y_test = split_data(classification_df, "y")
    assert len(X_train) == 80 and len(X_test) == 20
    assert len(y_train) == 80 and len(y_test) == 20
    assert "y" not in X_train.columns  # the target must never be a feature


def test_split_data_is_stratified(classification_df):
    _, _, y_train, y_test = split_data(classification_df, "y")
    # 20% "yes" in the full data -> 20% "yes" in both sets
    assert (y_train == "yes").sum() == 16
    assert (y_test == "yes").sum() == 4


def test_split_data_is_reproducible(classification_df):
    first = split_data(classification_df, "y", random_state=7)
    second = split_data(classification_df, "y", random_state=7)
    assert first[1].index.tolist() == second[1].index.tolist()  # same test rows


def test_split_data_for_regression():
    df = pd.DataFrame({"size": range(50), "price": np.linspace(100, 500, 50)})
    X_train, X_test, _, _ = split_data(df, "price", test_size=0.2)
    assert len(X_train) == 40 and len(X_test) == 10


def test_split_data_removes_rows_with_missing_target(classification_df):
    classification_df.loc[[0, 1], "y"] = None
    X_train, X_test, _, _ = split_data(classification_df, "y")
    assert len(X_train) + len(X_test) == 98


def test_split_data_unknown_target_raises_error(classification_df):
    with pytest.raises(KeyError, match="price"):
        split_data(classification_df, "price")


def test_split_data_regression_on_text_target_raises_error(classification_df):
    with pytest.raises(PreprocessingError, match="contains text"):
        split_data(classification_df, "y", problem_type="regression")


def test_split_data_target_with_one_value_raises_error():
    df = pd.DataFrame({"age": range(20), "y": ["no"] * 20})
    with pytest.raises(PreprocessingError, match="only one value"):
        split_data(df, "y", problem_type="classification")


def test_identifier_like_columns():
    df = pd.DataFrame({
        "client": [f"C{i}" for i in range(10)],  # every value different -> ID-like
        "job": ["teacher", "nurse"] * 5,         # 2 values -> a normal category
        "age": range(10),                        # numbers are never flagged
    })
    assert identifier_like_columns(df) == ["client"]


def test_bank_dataset_has_no_identifier_like_columns():
    assert identifier_like_columns(load_dataset(BANK_DATASET)) == []


def test_split_data_class_with_one_row_raises_error():
    df = pd.DataFrame({"age": range(10), "y": ["no"] * 9 + ["yes"]})
    with pytest.raises(PreprocessingError, match="at least 2 rows"):
        split_data(df, "y")


def test_split_data_test_set_too_small_raises_error():
    # 3 classes but a test set of only 1 row: it cannot contain every class
    df = pd.DataFrame({"age": range(10), "y": ["a"] * 4 + ["b"] * 3 + ["c"] * 3})
    with pytest.raises(PreprocessingError, match="could not be split"):
        split_data(df, "y", test_size=0.1)


# ---------- build_preprocessor ----------

def test_preprocessor_fills_missing_values():
    X = pd.DataFrame({
        "age": [10.0, None, 30.0, 40.0],                 # median of 10, 30, 40 = 30
        "job": ["nurse", "nurse", None, "teacher"],      # most frequent = nurse
    })
    preprocessor = build_preprocessor(["age"], ["job"], scale=False)
    result = preprocessor.fit_transform(X)
    assert result["age"].tolist() == [10.0, 30.0, 30.0, 40.0]
    assert result["job_nurse"].tolist() == [1, 1, 1, 0]  # the empty cell became "nurse"
    assert not result.isna().any().any()                 # no NaN left anywhere


def test_preprocessor_one_hot_encodes_categories():
    X = pd.DataFrame({"job": ["teacher", "pilot", "teacher"]})
    result = build_preprocessor([], ["job"]).fit_transform(X)
    assert sorted(result.columns) == ["job_pilot", "job_teacher"]
    assert result["job_teacher"].tolist() == [1, 0, 1]


def test_preprocessor_standardizes_numbers():
    X = pd.DataFrame({"age": [10.0, 20.0, 30.0, 40.0]})
    result = build_preprocessor(["age"], []).fit_transform(X)
    assert result["age"].mean() == pytest.approx(0)         # mean becomes 0
    assert result["age"].std(ddof=0) == pytest.approx(1)    # standard deviation becomes 1


def test_preprocessor_without_scaling_keeps_original_values():
    X = pd.DataFrame({"age": [10.0, 20.0, 30.0]})
    result = build_preprocessor(["age"], [], scale=False).fit_transform(X)
    assert result["age"].tolist() == [10.0, 20.0, 30.0]


def test_preprocessor_learns_only_from_training_data():
    """The leakage test: values learned during fit come from X_train only."""
    X_train = pd.DataFrame({"age": [10.0, 20.0, 30.0], "job": ["nurse", "nurse", "pilot"]})
    X_test = pd.DataFrame({"age": [None, 1000.0], "job": [None, "astronaut"]})

    preprocessor = build_preprocessor(["age"], ["job"], scale=False)
    preprocessor.fit_transform(X_train)
    result = preprocessor.transform(X_test)

    # The missing age is filled with the TRAINING median (20), not the median of
    # train + test (25). The 1000 of the test set had no influence.
    assert result["age"].tolist() == [20.0, 1000.0]
    # The missing job is filled with the TRAINING most frequent value
    assert result.loc[0, "job_nurse"] == 1
    # "astronaut" was never seen during training: all zeros, no new column, no error
    assert result.loc[1, ["job_nurse", "job_pilot"]].tolist() == [0, 0]
    assert "job_astronaut" not in result.columns


def test_preprocessor_scales_test_data_with_training_values():
    X_train = pd.DataFrame({"age": [10.0, 20.0, 30.0]})  # mean 20
    X_test = pd.DataFrame({"age": [20.0, 1000.0]})
    preprocessor = build_preprocessor(["age"], [])
    preprocessor.fit(X_train)
    result = preprocessor.transform(X_test)
    assert result.loc[0, "age"] == pytest.approx(0)  # 20 = training mean -> 0


def test_preprocessor_needs_at_least_one_column():
    with pytest.raises(PreprocessingError, match="At least one"):
        build_preprocessor([], [])


# ---------- Real dataset ----------

def test_split_bank_marketing_dataset():
    df = load_dataset(BANK_DATASET)
    X_train, X_test, y_train, y_test = split_data(df, "y")
    assert len(X_train) + len(X_test) == 45211
    assert X_train.shape[1] == 16  # 17 columns minus the target
    # the 11.7% "yes" proportion is kept in both sets
    assert round((y_train == "yes").mean() * 100, 1) == 11.7
    assert round((y_test == "yes").mean() * 100, 1) == 11.7


def test_preprocess_bank_marketing_dataset():
    df = load_dataset(BANK_DATASET).drop(columns=["duration"])  # leakage column
    X_train, X_test, _, _ = split_data(df, "y")
    column_types = get_column_types(X_train)

    preprocessor = build_preprocessor(column_types["numerical"], column_types["categorical"])
    train_ready = preprocessor.fit_transform(X_train)
    test_ready = preprocessor.transform(X_test)

    # 6 numerical + 44 one-hot columns (job 12, marital 3, education 4, default 2,
    # housing 2, loan 2, contact 3, month 12, poutcome 4)
    assert train_ready.shape == (36168, 50)
    assert test_ready.shape == (9043, 50)
    assert list(train_ready.columns) == list(test_ready.columns)
    assert not train_ready.isna().any().any()
    assert "poutcome_unknown" in train_ready.columns  # "unknown" kept as a category
