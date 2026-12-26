"""Smoke tests for the Streamlit interface.

A smoke test checks that something starts without crashing ("no smoke"),
not that every number is right: the modelia/ tests already check the logic.

AppTest runs the app without a browser. We can click buttons, choose values
and read what the page shows. It cannot upload a file, so the tests put a
small dataset directly into st.session_state, as the Upload page would.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).parent.parent / "app.py")
TIMEOUT = 120  # seconds: the first run imports SHAP and scikit-learn, which is slow

PAGES = [
    "app_pages/home.py",
    "app_pages/upload.py",
    "app_pages/explore.py",
    "app_pages/preprocessing.py",
    "app_pages/train.py",
    "app_pages/evaluate.py",
    "app_pages/explain.py",
    "app_pages/predict.py",
]


def small_dataset() -> pd.DataFrame:
    """200 rows with a number, a category and a target that depends on them."""
    rng = np.random.default_rng(42)
    age = rng.integers(20, 70, size=200)
    job = rng.choice(["teacher", "nurse", "pilot"], size=200)
    y = np.where((age > 45) | (job == "pilot"), "yes", "no")
    return pd.DataFrame({"age": age, "job": job, "y": y})


def load_dataset_into(app: AppTest) -> None:
    """Do what the Upload page does after a successful upload."""
    app.session_state["dataset"] = small_dataset()
    app.session_state["dataset_name"] = "small.csv"
    app.session_state["dataset_file_id"] = "test-file"


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens_on_an_empty_session(page):
    # With no dataset, each page must open (or point to the missing step) without an error.
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()
    app.switch_page(page).run()
    assert not app.exception


def test_pages_without_data_link_to_the_missing_step():
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()
    app.switch_page("app_pages/train.py").run()
    assert "The data is not prepared yet." in [info.value for info in app.info]
    assert len(app.get("page_link")) >= 1  # the "Prepare the data" link


def test_full_workflow_from_dataset_to_explanations():
    app = AppTest.from_file(APP_FILE, default_timeout=TIMEOUT).run()
    load_dataset_into(app)

    # Explore: the dataset is shown without errors
    app.switch_page("app_pages/explore.py").run()
    assert not app.exception

    # Preprocessing: choose the target and prepare the data
    app.switch_page("app_pages/preprocessing.py").run()
    app.selectbox(key="prep_target").set_value("y").run()
    app.button[0].click().run()  # "Prepare data" (the form button)
    assert not app.exception
    assert app.session_state["prepared_data"]["target"] == "y"

    # Train: train two fast models (not all of them, to keep the test quick)
    app.switch_page("app_pages/train.py").run()
    app.multiselect(key="train_models_classification").set_value(
        ["Logistic Regression", "Decision Tree"]
    ).run()
    train_button = next(button for button in app.button if button.label == "Train")
    train_button.click().run()
    assert not app.exception
    assert set(app.session_state["trained_models"]["results"]) == {"Logistic Regression", "Decision Tree"}

    # Evaluate and Explain: both pages use the trained models
    for page in ["app_pages/evaluate.py", "app_pages/explain.py"]:
        app.switch_page(page).run()
        assert not app.exception, page

    # Home: the next step is now to evaluate, explain or predict, not to upload
    app.switch_page("app_pages/home.py").run()
    assert not app.exception
    assert "small.csv" in " ".join(caption.value for caption in app.sidebar.caption)
