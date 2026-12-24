"""The Machine Learning models available in Modelia and their main hyperparameters."""

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

RANDOM_STATE = 42  # same value everywhere, so results can be reproduced

# ---------- Hyperparameters shown to the user ----------
# Each one has a range (min, max) and a default value. An integer default
# means the hyperparameter only accepts whole numbers.

TREE_HYPERPARAMETERS = {
    "max_depth": {"min": 1, "max": 30, "default": 5,
                  "help": "Maximum number of questions in a row. Deeper = more complex."},
    "min_samples_leaf": {"min": 1, "max": 100, "default": 1,
                         "help": "Minimum number of rows in each final group (leaf)."},
}
FOREST_HYPERPARAMETERS = {
    "n_estimators": {"min": 10, "max": 500, "default": 100,
                     "help": "Number of trees that vote."},
    "max_depth": {"min": 1, "max": 30, "default": 10,
                  "help": "Maximum depth of each tree."},
}
KNN_HYPERPARAMETERS = {
    "n_neighbors": {"min": 1, "max": 50, "default": 5,
                    "help": "Number of similar rows (K) used to decide."},
}
BOOSTING_HYPERPARAMETERS = {
    "n_estimators": {"min": 10, "max": 500, "default": 100,
                     "help": "Number of trees built one after another."},
    "learning_rate": {"min": 0.01, "max": 1.0, "default": 0.1,
                      "help": "How strongly each new tree corrects the previous ones."},
    "max_depth": {"min": 1, "max": 10, "default": 3,
                  "help": "Maximum depth of each tree (usually small)."},
}

# ---------- The catalog ----------
# "model_class": the scikit-learn class to create
# "fixed": settings the user does not change
MODELS = {
    "classification": {
        "Logistic Regression": {
            "model_class": LogisticRegression,
            "fixed": {"max_iter": 1000},  # allow enough steps to finish learning
            "hyperparameters": {
                "alpha": {"min": 0.01, "max": 100.0, "default": 1.0,
                          "help": "Larger alpha = simpler model (stronger regularization)."},
            },
        },
        "Decision Tree": {
            "model_class": DecisionTreeClassifier,
            "fixed": {"random_state": RANDOM_STATE},
            "hyperparameters": TREE_HYPERPARAMETERS,
        },
        "Random Forest": {
            "model_class": RandomForestClassifier,
            "fixed": {"random_state": RANDOM_STATE},
            "hyperparameters": FOREST_HYPERPARAMETERS,
        },
        "K-Nearest Neighbors": {
            "model_class": KNeighborsClassifier,
            "fixed": {},
            "hyperparameters": KNN_HYPERPARAMETERS,
        },
        "Gradient Boosting": {
            "model_class": GradientBoostingClassifier,
            "fixed": {"random_state": RANDOM_STATE},
            "hyperparameters": BOOSTING_HYPERPARAMETERS,
        },
    },
    "regression": {
        "Linear Regression": {
            "model_class": LinearRegression,
            "fixed": {},
            "hyperparameters": {},  # nothing important to tune
        },
        "Decision Tree": {
            "model_class": DecisionTreeRegressor,
            "fixed": {"random_state": RANDOM_STATE},
            "hyperparameters": TREE_HYPERPARAMETERS,
        },
        "Random Forest": {
            "model_class": RandomForestRegressor,
            "fixed": {"random_state": RANDOM_STATE},
            "hyperparameters": FOREST_HYPERPARAMETERS,
        },
        "K-Nearest Neighbors": {
            "model_class": KNeighborsRegressor,
            "fixed": {},
            "hyperparameters": KNN_HYPERPARAMETERS,
        },
        "Gradient Boosting": {
            "model_class": GradientBoostingRegressor,
            "fixed": {"random_state": RANDOM_STATE},
            "hyperparameters": BOOSTING_HYPERPARAMETERS,
        },
    },
}


def get_model_names(problem_type: str) -> list:
    """Return the names of the models available for "classification" or "regression"."""
    return list(MODELS[problem_type])


def get_hyperparameters(problem_type: str, model_name: str) -> dict:
    """Return the hyperparameters (with their range and default) of one model."""
    return MODELS[problem_type][model_name]["hyperparameters"]


def create_model(problem_type: str, model_name: str, params: dict | None = None):
    """Create a new (untrained) model.

    params: the hyperparameter values chosen by the user. Missing ones use
    their default value. Raises ValueError for an unknown or out-of-range value.
    """
    entry = MODELS[problem_type][model_name]
    params = params or {}

    unknown = set(params) - set(entry["hyperparameters"])
    if unknown:
        raise ValueError(f"Unknown hyperparameter(s) for {model_name}: {sorted(unknown)}")

    settings = {}
    for name, spec in entry["hyperparameters"].items():
        value = params.get(name, spec["default"])
        if not spec["min"] <= value <= spec["max"]:
            raise ValueError(
                f"{name} must be between {spec['min']} and {spec['max']} (got {value})."
            )
        settings[name] = value

    return entry["model_class"](**entry["fixed"], **settings)
