"""Use a saved model to make predictions on new data.

"saved" below is the dictionary returned by training.load_model.
"""

from pathlib import Path

import pandas as pd

from modelia.preprocessing import replace_placeholders
from modelia.training import MODELS_FOLDER

TREAT_PLACEHOLDERS_AS_MISSING = "Treat as missing"  # same text as the Preprocessing page


class PredictionError(Exception):
    """Raised when new data cannot be used with the chosen model."""


def list_saved_models(folder: Path = MODELS_FOLDER) -> list:
    """Return the paths of the saved model files, newest first."""
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(folder.glob("*.joblib"), key=lambda path: path.stat().st_mtime, reverse=True)


def _fitted_steps(saved: dict) -> dict:
    """Return the fitted preprocessing steps: {"numerical": ..., "categorical": ...}.

    Each value is (pipeline of steps, list of columns), or missing if unused.
    """
    preprocessor = saved["pipeline"].named_steps["preprocessing"]
    return {
        name: (transformer, list(columns))
        for name, transformer, columns in preprocessor.transformers_
        if name in ("numerical", "categorical") and len(columns) > 0
    }


def input_fields(saved: dict) -> list:
    """Describe one input field per feature column, for a form.

    Each field: {"column", "kind": "number" or "category", "default", "options"}.
    The values come from the fitted pipeline: the training median (numbers),
    the most frequent value and the known categories (categories).
    Whole-number columns get a whole-number default (60, not 60.0).
    """
    fields = {}
    steps = _fitted_steps(saved)
    integer_columns = saved.get("integer_columns", [])  # missing in models saved before this was added

    if "numerical" in steps:
        transformer, columns = steps["numerical"]
        medians = transformer.named_steps["imputer"].statistics_
        for column, median in zip(columns, medians):
            default = int(round(median)) if column in integer_columns else float(median)
            fields[column] = {"column": column, "kind": "number", "default": default, "options": None}

    if "categorical" in steps:
        transformer, columns = steps["categorical"]
        most_frequent = transformer.named_steps["imputer"].statistics_
        categories = transformer.named_steps["encoder"].categories_
        for column, default, options in zip(columns, most_frequent, categories):
            fields[column] = {
                "column": column, "kind": "category", "default": default, "options": list(options),
            }

    # Same order as the training data
    return [fields[column] for column in saved["feature_columns"]]


def validate_input(df: pd.DataFrame, saved: dict) -> pd.DataFrame:
    """Check new data and return it ready for the pipeline.

    - every feature column must be present (extra columns, e.g. the target, are ignored)
    - number columns must contain numbers (empty cells are allowed: they are filled)
    - placeholders become empty cells if the model was trained that way
    Raises PredictionError with a clear message otherwise.
    """
    if df.empty:
        raise PredictionError("The data contains no rows.")

    missing = [column for column in saved["feature_columns"] if column not in df.columns]
    if missing:
        raise PredictionError(f"Missing column(s) needed by the model: {missing}")

    data = df[saved["feature_columns"]].copy()  # keep only the model's columns, in order

    for field in input_fields(saved):
        if field["kind"] == "number":
            column = field["column"]
            converted = pd.to_numeric(data[column], errors="coerce")  # text -> NaN
            not_numbers = converted.isna() & data[column].notna()
            if not_numbers.any():
                examples = data.loc[not_numbers, column].unique()[:3].tolist()
                raise PredictionError(f"Column '{column}' must contain numbers (found {examples}).")
            data[column] = converted

    if saved["placeholder_option"] == TREAT_PLACEHOLDERS_AS_MISSING:
        data = replace_placeholders(data)
    return data


def unseen_categories(data: pd.DataFrame, saved: dict) -> dict:
    """Find category values that the model never saw during training.

    The model still works (it ignores them), but those predictions are less reliable.
    Returns {column: [unseen values]} for the columns that have some.
    """
    unseen = {}
    for field in input_fields(saved):
        if field["kind"] == "category":
            values = data[field["column"]].dropna().unique()
            new_values = [value for value in values if value not in field["options"]]
            if new_values:
                unseen[field["column"]] = new_values
    return unseen


def predict(saved: dict, data: pd.DataFrame) -> pd.DataFrame:
    """Predict for every row of (validated) data.

    Returns the rows with a "prediction" column, plus one probability column
    per class for classification (e.g. "probability yes").
    """
    pipeline = saved["pipeline"]
    results = data.copy()
    results["prediction"] = pipeline.predict(data)
    if saved["problem_type"] == "classification" and hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(data)
        for index, label in enumerate(pipeline.classes_):
            results[f"probability {label}"] = probabilities[:, index].round(3)
    return results
