import pandas as pd
import streamlit as st

from modelia.models import get_hyperparameters, get_model_names
from modelia.session import get_prepared_data, get_trained_models, show_missing_step
from modelia.training import save_model, train_model

st.title("Train models")

prepared = get_prepared_data()
if prepared is None:
    show_missing_step("The data is not prepared yet.", "app_pages/preprocessing.py", "Prepare the data", ":material/tune:")

problem_type = prepared["problem_type"]
st.caption(
    f"**{problem_type.capitalize()}** · target **{prepared['target']}** · "
    f"{len(prepared['X_train']):,} training rows"
)

# ---------- Choose the models and their hyperparameters ----------
model_names = st.multiselect(
    "Models to train",
    get_model_names(problem_type),
    default=get_model_names(problem_type),
    key=f"train_models_{problem_type}",
)

all_params = {}
for model_name in model_names:
    hyperparameters = get_hyperparameters(problem_type, model_name)
    with st.expander(f"{model_name} settings"):
        if not hyperparameters:
            st.caption("This model has no settings to adjust.")
        params = {}
        for name, spec in hyperparameters.items():
            # An integer default means whole numbers only (e.g. a number of trees)
            step = 1 if isinstance(spec["default"], int) else 0.01
            params[name] = st.slider(
                name,
                min_value=spec["min"],
                max_value=spec["max"],
                value=spec["default"],
                step=step,
                help=spec["help"],
                key=f"hp_{problem_type}_{model_name}_{name}",
            )
        all_params[model_name] = params

# ---------- Train ----------
if st.button("Train", type="primary", icon=":material/model_training:", disabled=not model_names):
    results = {}
    with st.status("Training models...", expanded=True) as status:
        for model_name in model_names:
            st.write(f"Training {model_name}...")
            try:
                results[model_name] = train_model(prepared, model_name, all_params[model_name])
            except ValueError as error:
                st.error(f"{model_name} could not be trained: {error}")
        status.update(label=f"{len(results)} of {len(model_names)} models trained", state="complete")

    # Remember which preparation these models were trained on
    st.session_state["trained_models"] = {"prepared": prepared, "results": results}

# ---------- Results ----------
trained_models = get_trained_models()  # None if nothing trained, or trained on older data
if trained_models is None:
    st.stop()

results = trained_models["results"]
st.subheader("Trained models")
summary = pd.DataFrame([
    {
        "Model": trained["model_name"],
        "Settings": ", ".join(f"{k}={v}" for k, v in trained["params"].items()) or "-",
        "Training time (s)": trained["training_seconds"],
    }
    for trained in results.values()
])
st.dataframe(summary, hide_index=True, alt="Trained models with their settings and training time")
st.caption("The models are trained. Their performance is measured on the Evaluation step.")

if st.button("Save models", icon=":material/save:"):
    paths = [save_model(trained, prepared) for trained in results.values()]
    st.success("Saved in the models folder: " + ", ".join(path.name for path in paths))
