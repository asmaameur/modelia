"""Explain trained models: which columns matter, and why a prediction was made."""

import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from modelia.evaluation import get_positive_class
from modelia.models import RANDOM_STATE

# Explaining is slow on big datasets, so we use a random sample of rows.
IMPORTANCE_SAMPLE_SIZE = 2000
SHAP_SAMPLE_SIZE = 300
SHAP_BACKGROUND_SIZE = 100  # rows SHAP uses as "the average client"

# SHAP has fast explainers for these models. Others (e.g. K-Nearest Neighbors)
# would need the general explainer, which is far too slow.
TREE_MODELS = (
    DecisionTreeClassifier, DecisionTreeRegressor,
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
)
LINEAR_MODELS = (LogisticRegression, LinearRegression)
# These models give SHAP values in probability units; the others in "log-odds"
PROBABILITY_MODELS = (DecisionTreeClassifier, RandomForestClassifier)


def sample_rows(X: pd.DataFrame, y: pd.Series, size: int):
    """Return a random sample of at most `size` rows of X and the matching y."""
    if len(X) <= size:
        return X, y
    X_sample = X.sample(size, random_state=RANDOM_STATE)
    return X_sample, y.loc[X_sample.index]


def importance_scoring(prepared: dict) -> str:
    """The score used to measure importance.

    ROC-AUC for yes/no targets (more stable than F1 when few "yes" are
    found), macro F1 for 3+ classes, R² for regression.
    """
    if prepared["problem_type"] == "regression":
        return "r2"
    if get_positive_class(prepared["y_train"]) is not None:
        return "roc_auc"
    return "f1_macro"


def permutation_feature_importance(
    pipeline, prepared: dict, sample_size: int = IMPORTANCE_SAMPLE_SIZE, repeats: int = 5
) -> pd.DataFrame:
    """Measure how much each original column helps the model.

    For each column: shuffle its values (which breaks its link with the
    target), score the model again, and measure how much the score drops.
    This is repeated `repeats` times. Big drop = important column.

    Uses the TESTING set, so it measures what helps on new data.
    Returns one row per column, most important first.
    """
    X, y = sample_rows(prepared["X_test"], prepared["y_test"], sample_size)
    result = permutation_importance(
        pipeline, X, y,
        scoring=importance_scoring(prepared),
        n_repeats=repeats,
        random_state=RANDOM_STATE,
    )
    table = pd.DataFrame({
        "column": X.columns,
        "importance": result.importances_mean,  # average score drop
        "spread": result.importances_std,       # how much it varied between repeats
    })
    return table.sort_values("importance", ascending=False).round(4).reset_index(drop=True)


# ---------- SHAP ----------

def supports_shap(pipeline, prepared: dict) -> bool:
    """True if SHAP can explain this model quickly.

    Only tree and linear models, for regression or yes/no classification.
    """
    model = pipeline.named_steps["model"]
    if not isinstance(model, TREE_MODELS + LINEAR_MODELS):
        return False
    if prepared["problem_type"] == "classification":
        return get_positive_class(prepared["y_train"]) is not None
    return True


def shap_units(pipeline, problem_type: str) -> str:
    """Describe what the SHAP values are measured in."""
    if problem_type == "regression":
        return "units of the target"
    if isinstance(pipeline.named_steps["model"], PROBABILITY_MODELS):
        return "probability"
    return "log-odds (a score where higher means more likely)"


def original_columns_of_features(preprocessor) -> list:
    """For each column produced by the preprocessor, the original column it comes from.

    Example: ["age", "job", "job", "job"] for ["age", "job_nurse", "job_pilot", "job_teacher"].
    Read from the fitted encoder, so it is exact even with similar column names.
    """
    owners = []
    for name, transformer, columns in preprocessor.transformers_:
        if name == "numerical":
            owners.extend(columns)  # one output column per input column
        elif name == "categorical" and len(columns) > 0:
            encoder = transformer.named_steps["encoder"]
            for column, categories in zip(encoder.feature_names_in_, encoder.categories_):
                owners.extend([column] * len(categories))  # one output column per category
    return owners


def compute_shap_values(pipeline, X: pd.DataFrame, positive_class=None) -> dict:
    """Compute SHAP values for each row of X, grouped by original column.

    Returns:
        "values": a DataFrame (same rows as X, one column per original column):
                  how much each column pushed the prediction up (+) or down (-)
        "base_value": the starting point (the average prediction)
    Starting point + sum of a row's values = the model's output for that row.
    """
    preprocessor = pipeline.named_steps["preprocessing"]
    model = pipeline.named_steps["model"]
    X_ready = preprocessor.transform(X)
    background = shap.sample(X_ready, min(SHAP_BACKGROUND_SIZE, len(X_ready)), random_state=RANDOM_STATE)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # SHAP prints technical warnings we do not need
        # check_additivity=False: scikit-learn trees compare numbers in float32, SHAP
        # rounds slightly differently. A value lying exactly on a split can then go
        # down the other branch, the totals differ a little and SHAP would crash.
        explanation = shap.Explainer(model, background)(X_ready, check_additivity=False)

    values, base_values = explanation.values, explanation.base_values
    if values.ndim == 3:
        # Some models return one set of values per class: keep the positive class
        class_index = list(model.classes_).index(positive_class)
        values, base_values = values[:, :, class_index], base_values[:, class_index]

    per_feature = pd.DataFrame(values, index=X.index, columns=original_columns_of_features(preprocessor))
    # Add up the one-hot columns of each original column (job_nurse + job_pilot + ... = job)
    grouped = per_feature.T.groupby(level=0, sort=False).sum().T
    return {"values": grouped, "base_value": float(np.mean(base_values))}


def global_shap_importance(shap_values: pd.DataFrame) -> pd.DataFrame:
    """Average size of each column's push over all rows (global explanation)."""
    importance = shap_values.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"column": importance.index, "mean_abs_shap": importance.values.round(4)})


def explain_row(shap_values: pd.DataFrame, X: pd.DataFrame, row_index) -> pd.DataFrame:
    """Explain one prediction (local explanation).

    Returns one row per column: its value for this row and how much it
    pushed the prediction, biggest pushes first.
    """
    contributions = shap_values.loc[row_index]
    table = pd.DataFrame({
        "column": contributions.index,
        "value": [X.loc[row_index, column] for column in contributions.index],
        "contribution": contributions.values,
    })
    order = table["contribution"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)
