from datetime import datetime

import pandas as pd
import sklearn
import streamlit as st

from modelia.data_loader import DatasetError, load_dataset
from modelia.prediction import (
    PredictionError,
    input_fields,
    list_saved_models,
    predict,
    unseen_categories,
    validate_input,
)
from modelia.session import show_missing_step
from modelia.training import load_model

ONE_ROW = "One row (form)"
MANY_ROWS = "Many rows (CSV file)"


@st.cache_resource(max_entries=5)
def load_saved_model(path: str, modified_time: float) -> dict:
    """Load a model file once and keep it in memory.

    modified_time is part of the cache key: if the file changes, it is loaded again.
    Only files from Modelia's own models folder are loaded (loading a file can run code).
    """
    return load_model(path)


def describe_file(path) -> str:
    """'gradient_boosting_20261224-165116.joblib' -> 'Gradient boosting · 2026-12-24 16:51'"""
    name, _, timestamp = path.stem.rpartition("_")
    try:
        saved_at = datetime.strptime(timestamp, "%Y%m%d-%H%M%S").strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return path.name
    return f"{name.replace('_', ' ').capitalize()} · {saved_at}"


def show_unseen_warning(data: pd.DataFrame, saved: dict) -> None:
    unseen = unseen_categories(data, saved)
    if unseen:
        details = "; ".join(f"{column}: {', '.join(map(str, values))}" for column, values in unseen.items())
        st.warning(
            f"Values never seen during training: {details}. The model ignores them, "
            "so these predictions are less reliable.",
            title="Unknown values",
        )


st.title("Predict")

# ---------- Choose a saved model ----------
paths = list_saved_models()
if not paths:
    show_missing_step(
        "No saved model yet. Train a model, then click **Save models**.",
        "app_pages/train.py", "Train models", ":material/model_training:",
    )

path = st.selectbox("Saved model", paths, format_func=describe_file, key="predict_model")
saved = load_saved_model(str(path), path.stat().st_mtime)

st.caption(
    f"**{saved['model_name']}** · {saved['problem_type']} · predicts **{saved['target']}** · "
    f"needs {len(saved['feature_columns'])} columns"
)
if saved["sklearn_version"] != sklearn.__version__:
    st.warning(
        f"This model was saved with scikit-learn {saved['sklearn_version']}, but "
        f"{sklearn.__version__} is installed. Predictions may be wrong: retrain the model.",
        title="Different scikit-learn version",
    )

mode = st.segmented_control("Input", [ONE_ROW, MANY_ROWS], default=ONE_ROW, required=True, key="predict_mode")

# ---------- One row: a form built from the model ----------
if mode == ONE_ROW:
    st.caption("The values start at a typical row of the training data (median or most frequent value).")
    with st.form("predict_form"):
        values = {}
        columns = st.columns(3)
        for position, field in enumerate(input_fields(saved)):
            with columns[position % 3]:
                key = f"predict_{path.stem}_{field['column']}"  # new model -> new fields
                if field["kind"] == "number":
                    values[field["column"]] = st.number_input(field["column"], value=field["default"], key=key)
                else:
                    values[field["column"]] = st.selectbox(
                        field["column"], field["options"],
                        index=field["options"].index(field["default"]), key=key,
                    )
        submitted = st.form_submit_button("Predict", type="primary", icon=":material/online_prediction:")

    if submitted:
        data = validate_input(pd.DataFrame([values]), saved)
        result = predict(saved, data).iloc[0]
        probability_columns = [column for column in result.index if column.startswith("probability ")]

        metrics = st.columns(1 + min(len(probability_columns), 3))
        prediction = result["prediction"]
        metrics[0].metric(
            f"Predicted {saved['target']}",
            prediction if isinstance(prediction, str) else f"{prediction:,.2f}",
        )
        if 0 < len(probability_columns) <= 3:
            for metric, column in zip(metrics[1:], probability_columns):
                metric.metric(column.capitalize(), f"{result[column]:.0%}")
        elif probability_columns:
            st.dataframe(result[probability_columns].to_frame("probability"), alt="Probability of each class")

# ---------- Many rows: upload a CSV file ----------
else:
    st.caption(
        f"The file must contain these columns: {', '.join(saved['feature_columns'])}. "
        "Other columns are ignored."
    )
    uploaded_file = st.file_uploader("CSV file with new rows", type=["csv"], key="predict_file")
    if uploaded_file is None:
        st.stop()

    try:
        new_rows = load_dataset(uploaded_file)
        data = validate_input(new_rows, saved)
    except (DatasetError, PredictionError) as error:
        st.error(str(error), title="The file cannot be used")
        st.stop()

    show_unseen_warning(data, saved)
    results = predict(saved, data)

    # Columns the model does not use (e.g. a client ID) can be kept in the results.
    extra_columns = [column for column in new_rows.columns if column not in saved["feature_columns"]]
    keep_columns = st.multiselect(
        "Keep extra columns in the results",
        extra_columns,
        placeholder="For example an ID column",
        key="predict_keep_columns",
    )
    if keep_columns:
        # Both tables share the same row index, so the rows line up side by side.
        results = pd.concat([new_rows[keep_columns], results], axis=1)
    st.success(f"{len(results):,} predictions made.")
    st.dataframe(results, alt=f"New rows with the predicted {saved['target']}")
    st.download_button(
        "Download predictions",
        results.to_csv(index=False),
        file_name="predictions.csv",
        mime="text/csv",
        icon=":material/download:",
        on_click="ignore",  # downloading does not need to rerun the page
    )
