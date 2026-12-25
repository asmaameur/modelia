import pandas as pd
import streamlit as st

from modelia import charts
from modelia.evaluation import (
    MAIN_SCORE,
    OVERFITTING_GAP,
    compare_models,
    confusion_matrix_table,
    cross_validate_model,
    evaluate_model,
    get_positive_class,
)

st.title("Evaluate models")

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
main_score = MAIN_SCORE[problem_type]
results = trained_models["results"]

# ---------- Score every model (once per training) ----------
saved = st.session_state.get("evaluations")
if saved is None or saved["trained_models"] is not trained_models:
    with st.spinner("Scoring the models on the training and testing sets..."):
        evaluations = {
            name: evaluate_model(trained["pipeline"], prepared) for name, trained in results.items()
        }
    st.session_state["evaluations"] = {"trained_models": trained_models, "results": evaluations}
evaluations = st.session_state["evaluations"]["results"]

# ---------- Comparison ----------
st.subheader("Model comparison (testing set)")
comparison = compare_models(evaluations, problem_type)
best = comparison.iloc[0]
st.success(f"Best model: **{best['model']}** ({main_score} = {best[main_score]})")

st.dataframe(
    comparison,
    hide_index=True,
    alt=f"Test scores of every model, best {main_score} first",
)
if problem_type == "classification":
    positive_class = get_positive_class(prepared["y_train"])
    if positive_class is not None:
        st.caption(f"Precision, recall and F1 are calculated for the class **{positive_class}**.")

overfitting_models = comparison.loc[comparison["overfitting"], "model"].tolist()
if overfitting_models:
    st.warning(
        f"{', '.join(overfitting_models)}: the training {main_score} is more than "
        f"{OVERFITTING_GAP} higher than the testing {main_score}. The model may have "
        "memorized the training data.",
        title="Possible overfitting",
    )

# ---------- One model in detail ----------
if problem_type == "classification":
    st.subheader("Confusion matrix")
    model_name = st.selectbox("Model", comparison["model"], key="eval_model")
    pipeline = results[model_name]["pipeline"]
    table = confusion_matrix_table(prepared["y_test"], pipeline.predict(prepared["X_test"]))
    correct = int(sum(table.values[i][i] for i in range(len(table))))
    st.plotly_chart(
        charts.confusion_matrix_heatmap(table),
        alt=f"Confusion matrix of {model_name}: {correct:,} of {int(table.values.sum()):,} test rows correct",
    )
    st.caption("Rows = the real class, columns = the predicted class. Correct answers are on the diagonal.")

# ---------- Cross-validation ----------
st.subheader("Cross-validation (5 folds)")
st.caption(
    "Each model is trained 5 times on different parts of the training set. "
    "The average is more reliable than a single test score. This can take a minute."
)
if st.button("Run cross-validation", icon=":material/repeat:"):
    cv_results = {}
    with st.status("Cross-validating...", expanded=True) as status:
        for name, trained in results.items():
            st.write(f"{name}...")
            cv_results[name] = cross_validate_model(prepared, name, trained["params"])
        status.update(label="Cross-validation finished", state="complete")
    st.session_state["cross_validation"] = {"trained_models": trained_models, "results": cv_results}

saved_cv = st.session_state.get("cross_validation")
if saved_cv is not None and saved_cv["trained_models"] is trained_models:
    cv_table = pd.DataFrame([
        {
            "model": name,
            f"mean {main_score}": cv["mean"],
            "spread (±)": cv["std"],
            "fold scores": ", ".join(str(score) for score in cv["scores"]),
        }
        for name, cv in saved_cv["results"].items()
    ]).sort_values(f"mean {main_score}", ascending=False)
    st.dataframe(
        cv_table,
        hide_index=True,
        alt=f"Cross-validation {main_score} of every model, best first",
    )
    st.caption("A small spread means the model's score does not depend much on luck.")
