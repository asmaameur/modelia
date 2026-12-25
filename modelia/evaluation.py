"""Measure how good trained models are, and compare them."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score

from modelia.models import RANDOM_STATE, create_model
from modelia.training import build_training_pipeline

# The score used to rank models: F1 is honest with imbalanced classes,
# R² summarizes a regression model in one number.
MAIN_SCORE = {"classification": "f1", "regression": "r2"}

# A training score this much higher than the test score signals overfitting.
OVERFITTING_GAP = 0.10


def get_positive_class(y: pd.Series):
    """For a yes/no target, return the rarer class (the one we want to find).

    Returns None when there are more than 2 classes.
    """
    counts = y.value_counts()
    if len(counts) != 2:
        return None
    # sort_index() first so that a tie always gives the same answer
    return counts.sort_index().idxmin()


def classification_metrics(y_true, y_pred, positive_class=None, positive_scores=None) -> dict:
    """Return accuracy, precision, recall, F1 and ROC-AUC.

    positive_class: the class precision/recall are computed for (2 classes).
        With None (3+ classes), they are averaged over all classes ("macro").
    positive_scores: the predicted probability of the positive class for each
        row. Needed for ROC-AUC (otherwise ROC-AUC is None).
    """
    if positive_class is None:
        options = {"average": "macro"}
    else:
        options = {"pos_label": positive_class, "average": "binary"}

    roc_auc = None
    if positive_class is not None and positive_scores is not None:
        roc_auc = roc_auc_score(pd.Series(y_true) == positive_class, positive_scores)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        # zero_division=0: a model that never predicts the class gets 0, not an error
        "precision": precision_score(y_true, y_pred, zero_division=0, **options),
        "recall": recall_score(y_true, y_pred, zero_division=0, **options),
        "f1": f1_score(y_true, y_pred, zero_division=0, **options),
        "roc_auc": roc_auc,
    }


def regression_metrics(y_true, y_pred) -> dict:
    """Return MAE, RMSE and R²."""
    return {
        "mae": mean_absolute_error(y_true, y_pred),    # average error
        "rmse": root_mean_squared_error(y_true, y_pred),  # big errors count more
        "r2": r2_score(y_true, y_pred),                 # 1 = perfect, 0 = no better than the mean
    }


def confusion_matrix_table(y_true, y_pred) -> pd.DataFrame:
    """Count how often each real class was predicted as each class.

    Rows = the real class, columns = the predicted class.
    Correct answers are on the diagonal (top-left to bottom-right).
    """
    labels = sorted(set(y_true) | set(y_pred))
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(
        counts,
        index=[f"Real: {label}" for label in labels],
        columns=[f"Predicted: {label}" for label in labels],
    )


def get_positive_scores(pipeline, X, positive_class):
    """Return the probability of the positive class for each row (or None)."""
    if positive_class is None or not hasattr(pipeline, "predict_proba"):
        return None
    class_index = list(pipeline.classes_).index(positive_class)
    return pipeline.predict_proba(X)[:, class_index]


def score_model(pipeline, X, y, problem_type: str, positive_class=None) -> dict:
    """Ask a fitted pipeline for its predictions on X and score them against y."""
    y_pred = pipeline.predict(X)
    if problem_type == "regression":
        return regression_metrics(y, y_pred)
    scores = get_positive_scores(pipeline, X, positive_class)
    return classification_metrics(y, y_pred, positive_class, scores)


def evaluate_model(pipeline, prepared: dict) -> dict:
    """Score a trained pipeline on the training set AND the testing set.

    Comparing the two shows overfitting: much better on train than on test.
    """
    problem_type = prepared["problem_type"]
    positive_class = get_positive_class(prepared["y_train"]) if problem_type == "classification" else None
    return {
        "train": score_model(pipeline, prepared["X_train"], prepared["y_train"], problem_type, positive_class),
        "test": score_model(pipeline, prepared["X_test"], prepared["y_test"], problem_type, positive_class),
    }


def check_overfitting(evaluation: dict, problem_type: str, max_gap: float = OVERFITTING_GAP) -> dict:
    """Compare the main score on the training and testing sets.

    A model that is much better on the data it learned from than on new
    data has memorized the training set instead of learning general rules.
    """
    score = MAIN_SCORE[problem_type]
    train, test = evaluation["train"][score], evaluation["test"][score]
    gap = train - test
    return {"train": train, "test": test, "gap": gap, "overfitting": gap > max_gap}


def compare_models(evaluations: dict, problem_type: str) -> pd.DataFrame:
    """Build one table with the test scores of every model, best model first.

    evaluations: {model name: result of evaluate_model}
    The last columns compare the main score on train vs test (overfitting).
    """
    score = MAIN_SCORE[problem_type]
    rows = []
    for name, result in evaluations.items():
        overfitting = check_overfitting(result, problem_type)
        rows.append({
            "model": name,
            **result["test"],
            f"train {score}": overfitting["train"],
            "overfitting": overfitting["overfitting"],
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(score, ascending=False).round(3).reset_index(drop=True)


def cross_validate_model(prepared: dict, model_name: str, params: dict | None = None, folds: int = 5) -> dict:
    """Score a model with k-fold cross-validation on the TRAINING set.

    The training set is cut into `folds` parts. The model is trained `folds`
    times, each time tested on a different part. The test set is not used.
    A fresh pipeline is fitted each time, so the preprocessing also learns
    only from the parts used for training (no data leakage).

    Returns the score of each fold, their mean and their standard deviation.
    """
    if folds < 2:
        raise ValueError("Cross-validation needs at least 2 folds.")

    problem_type = prepared["problem_type"]
    pipeline = build_training_pipeline(prepared, create_model(problem_type, model_name, params))

    if problem_type == "classification":
        # Stratified: each fold keeps the same proportion of each class
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        positive_class = get_positive_class(prepared["y_train"])
        if positive_class is None:
            scoring = "f1_macro"
        else:
            scoring = make_scorer(f1_score, pos_label=positive_class, zero_division=0)
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        scoring = "r2"

    scores = cross_val_score(pipeline, prepared["X_train"], prepared["y_train"], cv=splitter, scoring=scoring)
    return {
        "metric": MAIN_SCORE[problem_type],
        "scores": [round(float(s), 3) for s in scores],
        "mean": round(float(scores.mean()), 3),
        "std": round(float(scores.std()), 3),
    }
