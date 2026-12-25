"""Shared test fixtures. pytest loads this file automatically for every test file."""

import pandas as pd
import pytest

from modelia.data_loader import get_column_types
from modelia.preprocessing import split_data


def build_prepared(df: pd.DataFrame, target: str, problem_type: str) -> dict:
    """Create a "prepared" dictionary, like the one the Preprocessing page creates."""
    X_train, X_test, y_train, y_test = split_data(df, target, problem_type=problem_type)
    column_types = get_column_types(X_train)
    return {
        "target": target,
        "problem_type": problem_type,
        "placeholder_option": "Keep as a category",
        "scale": True,
        "numerical_columns": column_types["numerical"],
        "categorical_columns": column_types["categorical"],
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


@pytest.fixture
def prepared():
    """A small classification dataset (60 rows), already prepared."""
    df = pd.DataFrame({
        "age": list(range(20, 80)),
        "job": ["teacher", "nurse", "pilot"] * 20,
        "y": ["no", "yes"] * 30,
    })
    return build_prepared(df, "y", "classification")


@pytest.fixture
def prepared_regression():
    """A small regression dataset (60 rows): price grows with size."""
    df = pd.DataFrame({
        "size": list(range(60)),
        "city": ["Sousse", "Tunis"] * 30,
        "price": [100 + 5 * size for size in range(60)],
    })
    return build_prepared(df, "price", "regression")
