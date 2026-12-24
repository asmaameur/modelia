"""Tests for modelia/eda.py."""

from pathlib import Path

import pandas as pd
import pytest

from modelia.data_loader import load_dataset
from modelia.eda import (
    categorical_summary,
    class_balance,
    correlation_matrix,
    count_outliers_iqr,
    hidden_missing_values,
    missing_values_table,
    numerical_summary,
)

BANK_DATASET = Path(__file__).parent.parent / "data" / "bank-full.csv"


# ---------- Missing values ----------

def test_missing_values_table_counts_empty_cells():
    df = pd.DataFrame({"age": [30, None, None, 50], "job": ["a", "b", None, "c"]})
    table = missing_values_table(df).set_index("column")
    assert table.loc["age", "missing"] == 2
    assert table.loc["age", "missing_percent"] == 50.0
    assert table.loc["job", "missing"] == 1
    assert table.loc["job", "missing_percent"] == 25.0


def test_hidden_missing_values_ignores_case_and_spaces():
    df = pd.DataFrame({
        "job": ["teacher", "unknown", " Unknown ", "nurse"],
        "city": ["Sousse", "Tunis", "Sfax", "Monastir"],  # no placeholders
    })
    table = hidden_missing_values(df)
    assert list(table["column"]) == ["job"]  # "city" is not listed
    assert table.loc[0, "placeholder_values"] == 2
    assert table.loc[0, "placeholder_percent"] == 50.0


def test_hidden_missing_values_with_custom_placeholders():
    df = pd.DataFrame({"answer": ["yes", "missing", "no"], "x": [1, 2, 3]})
    table = hidden_missing_values(df, placeholders=["missing"])
    assert table.loc[0, "placeholder_values"] == 1


def test_hidden_missing_values_returns_empty_table_when_none_found():
    df = pd.DataFrame({"job": ["teacher", "nurse"], "age": [30, 40]})
    assert hidden_missing_values(df).empty


# ---------- Summaries ----------

def test_numerical_summary_values():
    df = pd.DataFrame({"age": [1, 2, 3, 4, 100], "job": list("abcde")})
    summary = numerical_summary(df)
    assert list(summary.index) == ["age"]  # the text column is ignored
    assert summary.loc["age", "mean"] == 22.0
    assert summary.loc["age", "median"] == 3.0  # the median is not affected by 100
    assert summary.loc["age", "min"] == 1
    assert summary.loc["age", "max"] == 100


def test_numerical_summary_without_numerical_columns():
    df = pd.DataFrame({"job": ["a", "b"], "city": ["x", "y"]})
    assert numerical_summary(df).empty


def test_categorical_summary_finds_most_frequent_value():
    df = pd.DataFrame({"job": ["nurse", "teacher", "nurse", "nurse"], "age": [1, 2, 3, 4]})
    summary = categorical_summary(df).set_index("column")
    assert summary.loc["job", "unique_values"] == 2
    assert summary.loc["job", "most_frequent"] == "nurse"
    assert summary.loc["job", "most_frequent_percent"] == 75.0


def test_categorical_summary_with_only_missing_values():
    # dtype=object: a text column where every cell happens to be empty
    df = pd.DataFrame({"job": pd.Series([None, None], dtype=object), "age": [1, 2]})
    summary = categorical_summary(df).set_index("column")
    assert summary.loc["job", "most_frequent"] is None


def test_class_balance():
    df = pd.DataFrame({"y": ["no", "no", "no", "yes"], "age": [1, 2, 3, 4]})
    balance = class_balance(df, "y").set_index("value")
    assert balance.loc["no", "count"] == 3
    assert balance.loc["no", "percent"] == 75.0
    assert balance.loc["yes", "percent"] == 25.0


def test_class_balance_unknown_column_raises_error():
    df = pd.DataFrame({"y": ["no"], "age": [1]})
    with pytest.raises(KeyError, match="target"):
        class_balance(df, "target")


# ---------- Outliers ----------

def test_count_outliers_iqr():
    # Q1 = 2, Q3 = 4, IQR = 2 -> bounds are 2 - 3 = -1 and 4 + 3 = 7: only 100 is outside.
    df = pd.DataFrame({"age": [1, 2, 3, 4, 100], "job": list("abcde")})
    table = count_outliers_iqr(df).set_index("column")
    assert table.loc["age", "lower_bound"] == -1.0
    assert table.loc["age", "upper_bound"] == 7.0
    assert table.loc["age", "outliers"] == 1
    assert table.loc["age", "outliers_percent"] == 20.0


def test_count_outliers_iqr_without_outliers():
    df = pd.DataFrame({"age": [10, 11, 12, 13], "job": list("abcd")})
    assert count_outliers_iqr(df).loc[0, "outliers"] == 0


# ---------- Correlation ----------

def test_correlation_matrix():
    df = pd.DataFrame({
        "x": [1, 2, 3, 4],
        "double_x": [2, 4, 6, 8],    # rises with x       -> +1
        "minus_x": [-1, -2, -3, -4], # falls when x rises -> -1
        "job": list("abcd"),         # text: ignored
    })
    corr = correlation_matrix(df)
    assert list(corr.columns) == ["x", "double_x", "minus_x"]
    assert corr.loc["x", "double_x"] == 1.0
    assert corr.loc["x", "minus_x"] == -1.0
    assert corr.loc["x", "x"] == 1.0  # every column is perfectly correlated with itself


def test_correlation_matrix_needs_two_numerical_columns():
    df = pd.DataFrame({"x": [1, 2, 3], "job": list("abc")})
    assert correlation_matrix(df).empty


# ---------- Real dataset ----------

def test_eda_on_bank_marketing_dataset():
    df = load_dataset(BANK_DATASET)

    assert missing_values_table(df)["missing"].sum() == 0

    hidden = hidden_missing_values(df).set_index("column")
    assert hidden.loc["poutcome", "placeholder_values"] == 36959
    assert hidden.loc["job", "placeholder_values"] == 288

    balance = class_balance(df, "y").set_index("value")
    assert balance.loc["no", "percent"] == 88.3
    assert balance.loc["yes", "percent"] == 11.7

    assert correlation_matrix(df).shape == (7, 7)
