"""Modelia entry point: run with `streamlit run app.py`.

This file only defines the navigation. Each page lives in app_pages/.
"""

import streamlit as st

from modelia.session import get_prepared_data, workflow_progress

st.set_page_config(layout="wide")  # wide layout: more room for tables and charts

pages = {
    "": [
        st.Page(
            "app_pages/home.py", title="Home", icon=":material/home:", default=True,
            help="What Modelia does and where you are in the workflow.",
        ),
    ],
    "Data": [
        st.Page(
            "app_pages/upload.py", title="Upload dataset", icon=":material/upload_file:",
            help="Upload a CSV file. Modelia checks it and shows its columns and types.",
        ),
        st.Page(
            "app_pages/explore.py", title="Explore data", icon=":material/query_stats:",
            help="Missing values, statistics, distributions and correlations of the dataset.",
        ),
        st.Page(
            "app_pages/preprocessing.py", title="Preprocessing", icon=":material/tune:",
            help="Choose the target and settings, then split and prepare the data for training.",
        ),
    ],
    "Models": [
        st.Page(
            "app_pages/train.py", title="Train models", icon=":material/model_training:",
            help="Choose models and their settings, train them and save them.",
        ),
        st.Page(
            "app_pages/evaluate.py", title="Evaluate models", icon=":material/leaderboard:",
            help="Compare the trained models: metrics, confusion matrix, overfitting and cross-validation.",
        ),
        st.Page(
            "app_pages/explain.py", title="Explain models", icon=":material/lightbulb:",
            help="Which columns matter most, and why a model made one prediction (SHAP).",
        ),
    ],
    "Use": [
        st.Page(
            "app_pages/predict.py", title="Predict", icon=":material/online_prediction:",
            help="Use a saved model on new data: fill in a form or upload a CSV file.",
        ),
    ],
}

page = st.navigation(pages, position="sidebar")

# Shown below the menu on every page: what the user is working on
with st.sidebar:
    progress = workflow_progress()
    if progress["dataset"]:
        st.caption(f":material/dataset: **{st.session_state['dataset_name']}**")
        prepared = get_prepared_data()
        if prepared is not None:
            st.caption(f"Target: **{prepared['target']}** ({prepared['problem_type']})")
        if progress["trained"]:
            st.caption(f"{progress['trained']} model(s) trained")
    else:
        st.caption("No dataset loaded")

page.run()
