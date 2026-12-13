"""Load, validate and describe tabular datasets (CSV files)."""

import csv
import io
from pathlib import Path

import pandas as pd

# Separators we try to recognise automatically, in order of preference.
CANDIDATE_SEPARATORS = [",", ";", "\t", "|"]

MIN_ROWS = 1
MIN_COLUMNS = 2  # supervised ML needs at least one feature and one target


class DatasetError(Exception):
    """Raised when a dataset cannot be used by Modelia (a problem with the user's data)."""


def _read_text(source) -> str:
    """Return the content of a file path or an uploaded file as text."""
    if isinstance(source, (str, Path)):
        raw_bytes = Path(source).read_bytes()
    else:
        # A file-like object, e.g. a Streamlit UploadedFile or io.BytesIO
        raw_bytes = source.getvalue()

    # A NUL byte never appears in a normal text file: this is a binary file
    # (for example a PDF or an image renamed to .csv).
    if b"\x00" in raw_bytes:
        raise DatasetError("The file is not a text file. Please upload a CSV file.")

    try:
        return raw_bytes.decode("utf-8-sig")  # "-sig" also removes an optional BOM
    except UnicodeDecodeError:
        # Many European CSV files (e.g. exported from Excel) use Latin-1.
        return raw_bytes.decode("latin-1")


def _detect_separator(first_line: str) -> str:
    """Guess the separator by counting candidates in the header line."""
    counts = {separator: first_line.count(separator) for separator in CANDIDATE_SEPARATORS}
    best_separator = max(counts, key=counts.get)
    if counts[best_separator] == 0:
        return ","  # no separator found: the file has a single column
    return best_separator


def _find_duplicates(names) -> list:
    """Return the names that appear more than once, in order of first appearance."""
    seen = set()
    duplicates = []
    for name in names:
        if name in seen and name not in duplicates:
            duplicates.append(name)
        seen.add(name)
    return duplicates


def validate_dataset(df: pd.DataFrame) -> None:
    """Check that a DataFrame can be used by Modelia. Raise DatasetError if not."""
    if len(df) < MIN_ROWS:
        raise DatasetError("The dataset contains no data rows.")

    if df.shape[1] < MIN_COLUMNS:
        raise DatasetError(
            f"The dataset has only {df.shape[1]} column. At least {MIN_COLUMNS} are "
            "needed (features + target). Check that the file uses a standard "
            "separator: comma, semicolon, tab or |."
        )

    duplicates = _find_duplicates(df.columns)
    if duplicates:
        raise DatasetError(f"Duplicate column names: {duplicates}")


def load_dataset(source) -> pd.DataFrame:
    """Read a CSV file (path or uploaded file), validate it and return a DataFrame.

    The separator is detected automatically.
    Raises DatasetError if the file cannot be used.
    """
    text = _read_text(source)
    if not text.strip():
        raise DatasetError("The file is empty.")

    first_line = text.splitlines()[0]
    separator = _detect_separator(first_line)

    # pandas silently renames duplicate columns ("age", "age.1"), so we check
    # the original header names ourselves before reading. csv.reader handles quotes.
    header_names = next(csv.reader([first_line], delimiter=separator))
    duplicates = _find_duplicates(header_names)
    if duplicates:
        raise DatasetError(f"Duplicate column names: {duplicates}")

    try:
        df = pd.read_csv(io.StringIO(text), sep=separator)
    except pd.errors.ParserError as error:
        raise DatasetError(f"The file could not be read as a CSV: {error}") from error

    validate_dataset(df)
    return df


def get_column_types(df: pd.DataFrame) -> dict:
    """Split the columns into numerical and categorical lists.

    Numerical = integer or float columns. Everything else (text, booleans...)
    is treated as categorical.
    """
    numerical = df.select_dtypes(include="number").columns.tolist()
    categorical = [column for column in df.columns if column not in numerical]
    return {"numerical": numerical, "categorical": categorical}


def get_dataset_summary(df: pd.DataFrame) -> dict:
    """Return basic facts about the dataset."""
    column_types = get_column_types(df)
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "numerical_columns": len(column_types["numerical"]),
        "categorical_columns": len(column_types["categorical"]),
        "missing_values": int(df.isna().sum().sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024**2, 2),
    }
