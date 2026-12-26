import streamlit as st

from modelia import charts
from modelia.evaluation import compare_models, evaluate_model, get_positive_class
from modelia.explainability import (
    SHAP_SAMPLE_SIZE,
    compute_shap_values,
    explain_row,
    global_shap_importance,
    permutation_feature_importance,
    sample_rows,
    shap_units,
    supports_shap,
)

st.title("Explain models")

# The trained models come from the Train Models page.
prepared = st.session_state.get("prepared_data")
trained_models = st.session_state.get("trained_models")
if (
    prepared is None
    or prepared["dataset_file_id"] != st.session_state.get("dataset_file_id")
    or trained_models is None
    or trained_models["prepared"] is not prepared
    or not trained_models["results"]
):
    st.info("Train at least one model on the **Train Models** page first.")
    st.stop()

problem_type = prepared["problem_type"]
results = trained_models["results"]
positive_class = get_positive_class(prepared["y_train"]) if problem_type == "classification" else None

# Explanations are slow: keep them per model until new models are trained.
cache = st.session_state.get("explanations")
if cache is None or cache["trained_models"] is not trained_models:
    cache = {"trained_models": trained_models, "by_model": {}}
    st.session_state["explanations"] = cache

# Suggest the best model first (by the main score on the testing set).
# The scores are shared with the Evaluate Models page (same format), so they
# are calculated only once, by whichever page is opened first.
saved_evaluations = st.session_state.get("evaluations")
if saved_evaluations is None or saved_evaluations["trained_models"] is not trained_models:
    with st.spinner("Scoring the models..."):
        st.session_state["evaluations"] = {
            "trained_models": trained_models,
            "results": {name: evaluate_model(t["pipeline"], prepared) for name, t in results.items()},
        }
evaluations = st.session_state["evaluations"]["results"]
ranked_models = compare_models(evaluations, problem_type)["model"].tolist()

model_name = st.selectbox("Model", ranked_models, key="explain_model")
pipeline = results[model_name]["pipeline"]

if model_name not in cache["by_model"]:
    with st.spinner(f"Explaining {model_name}..."):
        X_sample, _ = sample_rows(prepared["X_test"], prepared["y_test"], SHAP_SAMPLE_SIZE)
        cache["by_model"][model_name] = {
            "importance": permutation_feature_importance(pipeline, prepared),
            "X": X_sample,
            "shap": compute_shap_values(pipeline, X_sample, positive_class)
            if supports_shap(pipeline, prepared) else None,
        }
explained = cache["by_model"][model_name]

# ---------- 1. Feature importance ----------
st.subheader("Which columns matter most?")
importance = explained["importance"]
top = importance.iloc[0]["column"]
st.plotly_chart(
    charts.importance_bar_chart(
        importance, "importance", "Feature importance (permutation)", "Score drop when the column is shuffled"
    ),
    alt=f"Feature importance of {model_name}: {top} matters most",
)
st.caption(
    "Each column is shuffled to break its link with the target. The bigger the drop in "
    "the model's score, the more the model needs that column. Values near 0 mean the "
    "model barely uses the column."
)

# ---------- 2. SHAP: global explanation ----------
st.subheader("SHAP: how much each column pushes predictions")
shap_result = explained["shap"]
if shap_result is None:
    st.info(
        f"SHAP explanations are available for tree and linear models only. "
        f"For {model_name} they would take too long to calculate.",
        title="No SHAP explanation for this model",
    )
    st.stop()

global_importance = global_shap_importance(shap_result["values"])
st.plotly_chart(
    charts.importance_bar_chart(
        global_importance, "mean_abs_shap", "Average push of each column (SHAP)", "Average size of the push"
    ),
    alt=f"Average SHAP push of each column for {model_name}: {global_importance.iloc[0]['column']} pushes most",
)
st.caption(f"Calculated on {len(explained['X'])} random clients of the testing set.")

# ---------- 3. SHAP: one prediction ----------
st.subheader("Explain one prediction")
X_sample = explained["X"]
predictions = pipeline.predict(X_sample)
if positive_class is not None:
    class_index = list(pipeline.classes_).index(positive_class)
    probabilities = pipeline.predict_proba(X_sample)[:, class_index]
    labels = {
        row: f"Row {row} · predicted {pred} ({prob:.0%} {positive_class})"
        for row, pred, prob in zip(X_sample.index, predictions, probabilities)
    }
else:
    labels = {row: f"Row {row} · predicted {pred:,.2f}" for row, pred in zip(X_sample.index, predictions)}

row = st.selectbox("Row from the testing set", X_sample.index, format_func=labels.get, key="explain_row")
real_value = prepared["y_test"].loc[row]
st.markdown(f"{labels[row]} · real answer: **{real_value}**")

explanation = explain_row(shap_result["values"], X_sample, row)
biggest = explanation.iloc[0]
st.plotly_chart(
    charts.contribution_chart(explanation),
    alt=f"Explanation of row {row}: {biggest['column']} = {biggest['value']} has the biggest push",
)
direction = f"toward {positive_class}" if positive_class is not None else "toward a higher value"
st.caption(
    f"Red bars push the prediction {direction}, blue bars push it the other way. "
    f"Values are in {shap_units(pipeline, problem_type)}. SHAP explains what the model "
    "learned, not how the real world works."
)
with st.expander("All columns for this row"):
    # "value" mixes numbers and text (61, "success"): show them all as text
    st.dataframe(
        explanation.assign(value=explanation["value"].astype(str)).round(4),
        hide_index=True,
        alt=f"Value and SHAP push of every column for row {row}",
    )
