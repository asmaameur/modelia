"""Tests for modelia/data_loader.py."""

import io
from pathlib import Path

import pandas as pd
import pytest

from modelia.data_loader import (
    DatasetError,
    get_column_types,
    get_dataset_summary,
    load_dataset,
    validate_dataset,
)

BANK_DATASET = Path(__file__).parent.parent / "data" / "bank-full.csv"


def write_file(folder: Path, content: str, name: str = "data.csv") -> Path:
    """Helper: create a small CSV file inside a temporary folder."""
    path = folder / name
    path.write_text(content, encoding="utf-8")
    return path


# ---------- Valid files ----------

def test_load_comma_separated_file(tmp_path):
    path = write_file(tmp_path, "age,job\n30,teacher\n45,nurse\n")
    df = load_dataset(path)
    assert df.shape == (2, 2)
    assert list(df.columns) == ["age", "job"]


def test_load_semicolon_separated_file(tmp_path):
    path = write_file(tmp_path, '"age";"job"\n30;"teacher"\n45;"nurse"\n')
    df = load_dataset(path)
    assert df.shape == (2, 2)
    assert list(df.columns) == ["age", "job"]


def test_load_from_uploaded_file_object():
    # Streamlit gives us a file-like object, not a path: BytesIO simulates it.
    uploaded = io.BytesIO(b"age,job\n30,teacher\n")
    df = load_dataset(uploaded)
    assert df.shape == (1, 2)


def test_missing_values_are_allowed(tmp_path):
    path = write_file(tmp_path, "age,job\n30,\n,nurse\n")
    df = load_dataset(path)
    assert df.isna().sum().sum() == 2


# ---------- Invalid files ----------

def test_empty_file_raises_error(tmp_path):
    path = write_file(tmp_path, "")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(path)


def test_header_only_raises_error(tmp_path):
    path = write_file(tmp_path, "age,job\n")
    with pytest.raises(DatasetError, match="no data rows"):
        load_dataset(path)


def test_single_column_raises_error(tmp_path):
    path = write_file(tmp_path, "age\n30\n45\n")
    with pytest.raises(DatasetError, match="only 1 column"):
        load_dataset(path)


def test_duplicate_column_names_raise_error(tmp_path):
    path = write_file(tmp_path, "age,job,age\n30,teacher,31\n")
    with pytest.raises(DatasetError, match="Duplicate"):
        load_dataset(path)


def test_binary_file_raises_error(tmp_path):
    path = tmp_path / "image.csv"
    path.write_bytes(b"\x89PNG\x00\x00\x00fake image")
    with pytest.raises(DatasetError, match="not a text file"):
        load_dataset(path)


def test_validate_dataset_rejects_duplicate_columns():
    df = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(DatasetError, match="Duplicate"):
        validate_dataset(df)


# ---------- Column types and summary ----------

def test_get_column_types():
    df = pd.DataFrame({"age": [30, 45], "salary": [1.5, 2.0], "job": ["a", "b"]})
    assert get_column_types(df) == {
        "numerical": ["age", "salary"],
        "categorical": ["job"],
    }


def test_get_dataset_summary():
    df = pd.DataFrame({"age": [30, None], "job": ["a", "b"]})
    summary = get_dataset_summary(df)
    assert summary["rows"] == 2
    assert summary["columns"] == 2
    assert summary["numerical_columns"] == 1
    assert summary["categorical_columns"] == 1
    assert summary["missing_values"] == 1


# ---------- Real dataset ----------

def test_bank_marketing_dataset():
    df = load_dataset(BANK_DATASET)
    assert df.shape == (45211, 17)
    column_types = get_column_types(df)
    assert column_types["numerical"] == [
        "age", "balance", "day", "duration", "campaign", "pdays", "previous",
    ]
    assert len(column_types["categorical"]) == 10
    assert "y" in column_types["categorical"]
