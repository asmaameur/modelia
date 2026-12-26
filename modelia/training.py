"""Train models and save them to disk.

The "prepared" argument used below is the dictionary created by the
Preprocessing page: training data + the preprocessing settings.
"""

import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from modelia.models import create_model
from modelia.preprocessing import build_preprocessor

MODELS_FOLDER = Path(__file__).parent.parent / "models"


def build_training_pipeline(prepared: dict, model) -> Pipeline:
    """Chain the preprocessing and the model into one pipeline.

    Calling .fit() on it prepares the data AND trains the model, always
    using only the data it receives (no data leakage).
    """
    preprocessor = build_preprocessor(
        prepared["numerical_columns"], prepared["categorical_columns"], scale=prepared["scale"]
    )
    return Pipeline([("preprocessing", preprocessor), ("model", model)])


def train_model(prepared: dict, model_name: str, params: dict | None = None) -> dict:
    """Train one model on the training set.

    Returns a dictionary with the fitted pipeline, the model name, the
    hyperparameters used and the training time in seconds.
    """
    model = create_model(prepared["problem_type"], model_name, params)
    pipeline = build_training_pipeline(prepared, model)

    start = time.perf_counter()
    pipeline.fit(prepared["X_train"], prepared["y_train"])
    training_seconds = time.perf_counter() - start

    return {
        "pipeline": pipeline,
        "model_name": model_name,
        "params": params or {},
        "training_seconds": round(training_seconds, 2),
    }


def save_model(trained: dict, prepared: dict, folder: Path = MODELS_FOLDER) -> Path:
    """Save a trained pipeline and the information needed to use it later.

    Returns the path of the created file, e.g. models/random_forest_20261224-153000.joblib
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    file_name = trained["model_name"].lower().replace(" ", "_").replace("-", "_")
    path = folder / f"{file_name}_{timestamp}.joblib"

    joblib.dump({
        "pipeline": trained["pipeline"],
        "model_name": trained["model_name"],
        "params": trained["params"],
        "problem_type": prepared["problem_type"],
        "target": prepared["target"],
        # The columns a new row must contain to get a prediction (Phase 8)
        "feature_columns": list(prepared["X_train"].columns),
        # Columns of whole numbers (e.g. an age), so the Predict form shows 60, not 60.00
        "integer_columns": [
            column for column in prepared["X_train"].columns
            if pd.api.types.is_integer_dtype(prepared["X_train"][column])
        ],
        "placeholder_option": prepared["placeholder_option"],
        "trained_at": timestamp,
        # A saved model may not load with another scikit-learn version
        "sklearn_version": sklearn.__version__,
    }, path)
    return path


def load_model(path) -> dict:
    """Load a model saved with save_model.

    Security: loading a .joblib file can run code, so only load files you created
    or trust.
    """
    return joblib.load(Path(path))
