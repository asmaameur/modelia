"""Exploratory Data Analysis: calculations that describe a dataset.

Every function here only *reads* the DataFrame: nothing is modified.
Fixing problems (missing values, outliers...) is the job of preprocessing.
"""

import pandas as pd

from modelia.data_loader import get_column_types

# Texts that are often used instead of an empty cell to mean "no value".
DEFAULT_PLACEHOLDERS = ("unknown", "?", "n/a", "na", "none", "-")


def _percent(count, total: int):
    """Return count as a percentage of total, rounded to 2 decimals.

    count can be a single number or a whole pandas Series: the built-in
    round() works with both (a float has no .round() method, a Series does).
    """
    return round(count / total * 100, 2) if total else 0.0


def missing_values_table(df: pd.DataFrame) -> pd.DataFrame:
    """Count the empty cells (NaN) in each column.

    Returns one row per column: "column", "missing", "missing_percent".
    """
    missing = df.isna().sum()
    return pd.DataFrame({
        "column": df.columns,
        "missing": missing.values,
        "missing_percent": _percent(missing, len(df)).values,
    })


def is_placeholder(values: pd.Series, placeholders=DEFAULT_PLACEHOLDERS) -> pd.Series:
    """Return True for each value that is a placeholder text such as "unknown".

    The comparison ignores upper/lower case and surrounding spaces.
    """
    placeholders = {text.lower() for text in placeholders}
    cleaned = values.astype(str).str.strip().str.lower()
    return cleaned.isin(placeholders)


def hidden_missing_values(df: pd.DataFrame, placeholders=DEFAULT_PLACEHOLDERS) -> pd.DataFrame:
    """Count cells that contain a placeholder text such as "unknown".

    pandas does not see these cells as missing, but they carry no information.
    Only columns that contain at least one placeholder are returned.
    """
    rows = []
    for column in get_column_types(df)["categorical"]:
        count = int(is_placeholder(df[column], placeholders).sum())
        if count > 0:
            rows.append({
                "column": column,
                "placeholder_values": count,
                "placeholder_percent": _percent(count, len(df)),
            })
    return pd.DataFrame(rows, columns=["column", "placeholder_values", "placeholder_percent"])


def numerical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return mean, median, standard deviation, min and max of each numerical column.

    Each row is a column of the dataset. Returns an empty DataFrame if there
    are no numerical columns.
    """
    numerical_columns = get_column_types(df)["numerical"]
    if not numerical_columns:
        return pd.DataFrame()
    summary = df[numerical_columns].agg(["mean", "median", "std", "min", "max"])
    return summary.T.round(2)  # .T (transpose) puts one dataset column per row


def categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """For each categorical column: number of distinct values and the most frequent one."""
    rows = []
    for column in get_column_types(df)["categorical"]:
        counts = df[column].value_counts()  # sorted from most to least frequent
        if counts.empty:  # the column contains only missing values
            top_value, top_percent = None, 0.0
        else:
            top_value = counts.index[0]
            top_percent = _percent(int(counts.iloc[0]), len(df))
        rows.append({
            "column": column,
            "unique_values": int(df[column].nunique()),
            "most_frequent": top_value,
            "most_frequent_percent": top_percent,
        })
    return pd.DataFrame(
        rows, columns=["column", "unique_values", "most_frequent", "most_frequent_percent"]
    )


def class_balance(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Count how often each value of a column appears (useful for the target column)."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in the dataset.")
    counts = df[column].value_counts()
    return pd.DataFrame({
        "value": counts.index,
        "count": counts.values,
        "percent": _percent(counts, len(df)).values,
    })


def count_outliers_iqr(df: pd.DataFrame, factor: float = 1.5) -> pd.DataFrame:
    """Count the outliers of each numerical column using the IQR rule.

    Q1 = value below which 25% of the data falls, Q3 = the same for 75%.
    IQR = Q3 - Q1 (the width of the middle 50% of the data).
    A value is an outlier if it is below Q1 - factor*IQR or above Q3 + factor*IQR.
    """
    rows = []
    for column in get_column_types(df)["numerical"]:
        values = df[column].dropna()
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        lower_bound, upper_bound = q1 - factor * iqr, q3 + factor * iqr
        count = int(((values < lower_bound) | (values > upper_bound)).sum())
        rows.append({
            "column": column,
            "lower_bound": round(float(lower_bound), 2),
            "upper_bound": round(float(upper_bound), 2),
            "outliers": count,
            "outliers_percent": _percent(count, len(values)),
        })
    return pd.DataFrame(
        rows, columns=["column", "lower_bound", "upper_bound", "outliers", "outliers_percent"]
    )


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return the Pearson correlation (-1 to +1) between every pair of numerical columns.

    Returns an empty DataFrame if there are fewer than 2 numerical columns.
    """
    numerical_columns = get_column_types(df)["numerical"]
    if len(numerical_columns) < 2:
        return pd.DataFrame()
    return df[numerical_columns].corr().round(2)
