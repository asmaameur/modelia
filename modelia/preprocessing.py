"""Prepare a dataset for Machine Learning: target, placeholders, train/test split,
and a preprocessing pipeline that turns every column into numbers."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelia.data_loader import get_column_types
from modelia.eda import DEFAULT_PLACEHOLDERS, is_placeholder

# A numerical target with this many distinct values or fewer is treated as
# categories (e.g. 0/1, or ratings 1-5) rather than as a quantity to predict.
MAX_CLASSES = 10


class PreprocessingError(Exception):
    """Raised when the data cannot be prepared with the chosen settings."""


def detect_problem_type(y: pd.Series) -> str:
    """Guess whether predicting y is "classification" or "regression".

    - Text values (e.g. "yes"/"no")                -> classification
    - Numbers with few distinct values (e.g. 0/1)  -> classification
    - Numbers with many distinct values (a price)  -> regression
    This is only a suggestion: the user can change it in the interface.
    """
    if not pd.api.types.is_numeric_dtype(y):
        return "classification"
    if y.nunique() <= MAX_CLASSES:
        return "classification"
    return "regression"


def replace_placeholders(df: pd.DataFrame, placeholders=DEFAULT_PLACEHOLDERS) -> pd.DataFrame:
    """Return a copy of df where placeholder texts (e.g. "unknown") become NaN.

    Only categorical (text) columns are changed. The original df is not modified.
    """
    result = df.copy()
    for column in get_column_types(df)["categorical"]:
        # .mask() replaces the values where the condition is True with NaN
        result[column] = result[column].mask(is_placeholder(result[column], placeholders))
    return result


def identifier_like_columns(df: pd.DataFrame, max_unique_share: float = 0.5) -> list:
    """Text columns where most rows have a different value (e.g. a client code).

    One-hot encoding would create one new column per value, and such a column
    rarely helps a model to generalize: it is usually better to drop it.
    """
    categorical = get_column_types(df)["categorical"]
    return [
        column for column in categorical
        if len(df) > 0 and df[column].nunique() / len(df) > max_unique_share
    ]


def split_data(
    df: pd.DataFrame,
    target: str,
    problem_type: str | None = None,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Split the dataset into training and testing sets.

    Returns (X_train, X_test, y_train, y_test):
    X = the feature columns, y = the target column.

    - Rows where the target is missing are removed: we cannot learn from them.
    - For classification the split is stratified: both sets keep the same
      proportion of each class.
    - random_state makes the split reproducible (same rows every time).
    """
    if target not in df.columns:
        raise KeyError(f"Column '{target}' not found in the dataset.")

    df = df.dropna(subset=[target])
    X = df.drop(columns=[target])
    y = df[target]

    if problem_type is None:
        problem_type = detect_problem_type(y)

    if problem_type == "regression" and not pd.api.types.is_numeric_dtype(y):
        raise PreprocessingError(
            f"Regression predicts a number, but '{target}' contains text. "
            "Choose classification instead."
        )

    stratify = None
    if problem_type == "classification":
        if y.nunique() < 2:
            raise PreprocessingError(
                f"The target '{target}' has only one value, so there is nothing to predict. "
                "Choose another target column."
            )
        smallest_class = y.value_counts().min()
        if smallest_class < 2:
            raise PreprocessingError(
                "Each class of the target needs at least 2 rows to be split into "
                f"training and testing sets (the smallest class has {smallest_class})."
            )
        stratify = y

    try:
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
    except ValueError as error:  # e.g. a test set too small to contain every class
        raise PreprocessingError(f"The data could not be split: {error}") from error


def build_preprocessor(numerical_columns: list, categorical_columns: list, scale: bool = True):
    """Create the (not yet fitted) preprocessing pipeline.

    Numerical columns:   fill missing values with the median -> standardize (optional)
    Categorical columns: fill missing values with the most frequent value -> one-hot encode

    Use it like this, to avoid data leakage:
        X_train_ready = preprocessor.fit_transform(X_train)  # learn from training data only
        X_test_ready = preprocessor.transform(X_test)        # apply what was learned
    """
    if not numerical_columns and not categorical_columns:
        raise PreprocessingError("At least one feature column is needed.")

    numerical_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        numerical_steps.append(("scaler", StandardScaler()))

    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        # handle_unknown="ignore": a category never seen during training becomes
        # all zeros instead of causing an error.
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", Pipeline(numerical_steps), numerical_columns),
            ("categorical", Pipeline(categorical_steps), categorical_columns),
        ],
        verbose_feature_names_out=False,  # keep short names: "job_teacher", not "categorical__job_teacher"
    )
    # Return pandas DataFrames (with column names) instead of bare NumPy arrays.
    return preprocessor.set_output(transform="pandas")
