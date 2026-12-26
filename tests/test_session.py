"""Tests for modelia/session.py (a plain dict stands in for st.session_state)."""

import pandas as pd

from modelia.session import (
    DONE,
    NOT_YET,
    READY,
    get_dataset,
    get_prepared_data,
    get_trained_models,
    next_step,
    workflow_progress,
    workflow_steps,
)


def full_state():
    """A session where every step is done and up to date."""
    prepared = {"dataset_file_id": "file-1", "target": "y"}
    return {
        "dataset": pd.DataFrame({"a": [1]}),
        "dataset_name": "bank.csv",
        "dataset_file_id": "file-1",
        "prepared_data": prepared,
        "trained_models": {"prepared": prepared, "results": {"Decision Tree": {}}},
    }


def test_empty_session():
    assert get_dataset({}) is None
    assert get_prepared_data({}) is None
    assert get_trained_models({}) is None
    assert workflow_progress({}) == {"dataset": False, "prepared": False, "trained": 0}


def test_every_step_done():
    state = full_state()
    assert get_prepared_data(state) is state["prepared_data"]
    assert get_trained_models(state) is state["trained_models"]
    assert workflow_progress(state) == {"dataset": True, "prepared": True, "trained": 1}


def test_new_dataset_makes_later_steps_out_of_date():
    state = full_state()
    state["dataset_file_id"] = "file-2"  # the user uploaded another file
    assert get_dataset(state) is not None
    assert get_prepared_data(state) is None
    assert get_trained_models(state) is None  # depends on the prepared data


def test_new_preparation_makes_trained_models_out_of_date():
    state = full_state()
    state["prepared_data"] = {"dataset_file_id": "file-1"}  # "Prepare data" clicked again
    assert get_prepared_data(state) is not None
    assert get_trained_models(state) is None


def test_no_successful_model_counts_as_not_trained():
    state = full_state()
    state["trained_models"]["results"] = {}  # every model failed
    assert get_trained_models(state) is None


# ---------- workflow_steps and next_step ----------

def statuses(steps):
    return {step["title"]: step["status"] for step in steps}


def test_steps_of_an_empty_session():
    steps = workflow_steps({})
    assert statuses(steps) == {
        "Upload dataset": READY, "Explore data": NOT_YET, "Preprocessing": NOT_YET,
        "Train models": NOT_YET, "Evaluate models": NOT_YET, "Explain models": NOT_YET,
        "Predict": NOT_YET,
    }
    assert next_step(steps)["title"] == "Upload dataset"


def test_steps_after_upload():
    state = {"dataset": pd.DataFrame({"a": [1]}), "dataset_name": "bank.csv", "dataset_file_id": "f"}
    steps = workflow_steps(state)
    assert statuses(steps)["Upload dataset"] == DONE
    assert statuses(steps)["Explore data"] == READY
    assert statuses(steps)["Preprocessing"] == READY
    assert steps[0]["detail"] == "bank.csv"
    assert next_step(steps)["title"] == "Preprocessing"


def test_steps_when_everything_is_done():
    steps = workflow_steps(full_state(), saved_models=2)
    assert statuses(steps)["Explore data"] == DONE  # the data is prepared: exploring is behind us
    assert statuses(steps)["Train models"] == DONE
    assert statuses(steps)["Evaluate models"] == READY
    assert statuses(steps)["Predict"] == READY
    assert steps[2]["detail"] == "Target: y"
    assert next_step(steps) is None


def test_predict_is_ready_with_saved_models_only():
    # Saved models stay on disk, so Predict works even in a new, empty session
    assert statuses(workflow_steps({}, saved_models=1))["Predict"] == READY
