"""Shared access to the results each page stores in st.session_state.

Each workflow step depends on the previous one:
    dataset  ->  prepared data  ->  trained models
A result is only returned if it is still up to date (e.g. data prepared from
a previously uploaded dataset is out of date).

The `state` argument is st.session_state in the app. Tests pass a plain dict.
"""

import streamlit as st


def _state(state):
    return st.session_state if state is None else state


def get_dataset(state=None):
    """Return the uploaded dataset, or None."""
    return _state(state).get("dataset")


def get_prepared_data(state=None):
    """Return the prepared data if it was made from the current dataset, or None."""
    state = _state(state)
    prepared = state.get("prepared_data")
    if prepared is None or prepared["dataset_file_id"] != state.get("dataset_file_id"):
        return None
    return prepared


def get_trained_models(state=None):
    """Return the trained models if they were trained on the current prepared data, or None."""
    state = _state(state)
    prepared = get_prepared_data(state)
    trained_models = state.get("trained_models")
    if (
        prepared is None
        or trained_models is None
        or trained_models["prepared"] is not prepared  # trained on an older preparation
        or not trained_models["results"]
    ):
        return None
    return trained_models


def workflow_progress(state=None) -> dict:
    """Which steps are done: {"dataset": bool, "prepared": bool, "trained": number of models}."""
    trained_models = get_trained_models(state)
    return {
        "dataset": get_dataset(state) is not None,
        "prepared": get_prepared_data(state) is not None,
        "trained": len(trained_models["results"]) if trained_models else 0,
    }


DONE, READY, NOT_YET = "Done", "Ready", "Not yet"


def workflow_steps(state=None, saved_models: int = 0) -> list:
    """Describe each step of the workflow and its status.

    Status: "Done" (finished), "Ready" (can be used now), "Not yet" (a
    previous step is missing). Returns a list of
    {"page", "title", "icon", "status", "detail"}, in workflow order.
    """
    state = _state(state)
    progress = workflow_progress(state)
    has_data, prepared, trained = progress["dataset"], progress["prepared"], progress["trained"]

    def step(page, title, icon, status, detail):
        return {"page": f"app_pages/{page}.py", "title": title, "icon": icon, "status": status, "detail": detail}

    return [
        step("upload", "Upload dataset", ":material/upload_file:",
             DONE if has_data else READY,
             state.get("dataset_name", "Load a CSV file") if has_data else "Load a CSV file"),
        # Visits are not tracked: once the data is prepared, exploring counts as done
        step("explore", "Explore data", ":material/query_stats:",
             DONE if prepared else (READY if has_data else NOT_YET), "Statistics, missing values, charts"),
        step("preprocessing", "Preprocessing", ":material/tune:",
             DONE if prepared else (READY if has_data else NOT_YET),
             f"Target: {state['prepared_data']['target']}" if prepared else "Choose the target and split the data"),
        step("train", "Train models", ":material/model_training:",
             DONE if trained else (READY if prepared else NOT_YET),
             f"{trained} model(s) trained" if trained else "Train and save models"),
        step("evaluate", "Evaluate models", ":material/leaderboard:",
             READY if trained else NOT_YET, "Compare scores, find overfitting"),
        step("explain", "Explain models", ":material/lightbulb:",
             READY if trained else NOT_YET, "Feature importance and SHAP"),
        step("predict", "Predict", ":material/online_prediction:",
             READY if saved_models else NOT_YET,
             f"{saved_models} saved model(s)" if saved_models else "Needs a saved model"),
    ]


def next_step(steps: list):
    """Return the first main step (upload, preprocessing, training) that is not done, or None."""
    for step in steps:
        if step["title"] in ("Upload dataset", "Preprocessing", "Train models") and step["status"] != DONE:
            return step
    return None


def show_missing_step(message: str, page: str, link_label: str, icon: str) -> None:
    """Tell the user which step is missing, link to its page, and stop this page."""
    st.info(message)
    st.page_link(page, label=link_label, icon=icon)
    st.stop()
