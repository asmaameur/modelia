import pandas as pd
import streamlit as st

from modelia.data_loader import get_column_types
from modelia.preprocessing import (
    PreprocessingError,
    build_preprocessor,
    detect_problem_type,
    identifier_like_columns,
    replace_placeholders,
    split_data,
)
from modelia.session import get_dataset, get_prepared_data, show_missing_step

KEEP_PLACEHOLDERS = "Keep as a category"
PLACEHOLDERS_AS_MISSING = "Treat as missing"

st.title("Preprocessing")

df = get_dataset()
if df is None:
    show_missing_step("No dataset loaded yet.", "app_pages/upload.py", "Upload a dataset", ":material/upload_file:")

# ---------- Settings ----------
# The target is chosen outside the form so the suggested problem type
# updates immediately when the target changes.
target = st.selectbox(
    "Target column (what the model will predict)",
    df.columns,
    index=len(df.columns) - 1,  # by convention, the target is often the last column
    key="prep_target",
)
suggested_type = detect_problem_type(df[target].dropna())

id_columns = [column for column in identifier_like_columns(df) if column != target]
if id_columns:
    st.warning(
        f"{', '.join(id_columns)}: almost every row has a different value, like an ID. "
        "Each value would become a new column, which is slow and rarely helps the model. "
        "Consider dropping them below.",
        title="Columns that look like identifiers",
    )

# Inside a form, changing a setting does not rerun the page: everything is
# applied at once when the user clicks the submit button.
with st.form("preprocessing_settings"):
    problem_type = st.segmented_control(
        "Problem type",
        ["classification", "regression"],
        default=suggested_type,
        required=True,
        key=f"prep_problem_type_{target}",  # a new target resets the suggestion
        help="Classification predicts a category (yes/no). Regression predicts a number (a price).",
    )
    dropped_columns = st.multiselect(
        "Columns to drop",
        [column for column in df.columns if column != target],
        key="prep_dropped",
        help=(
            "Drop identifiers (e.g. a client ID) and columns that would not be known "
            "at prediction time (data leakage)."
        ),
    )
    placeholder_option = st.segmented_control(
        "Placeholder texts such as \"unknown\"",
        [KEEP_PLACEHOLDERS, PLACEHOLDERS_AS_MISSING],
        default=KEEP_PLACEHOLDERS,
        required=True,
        key="prep_placeholders",
        help="Treat as missing: they are replaced by the most frequent value of the column.",
    )
    scale = st.toggle(
        "Standardize numerical columns",
        value=True,
        key="prep_scale",
        help="Needed by K-Nearest Neighbors and linear models. Tree-based models do not need it.",
    )
    test_percent = st.slider(
        "Test set size (%)", min_value=10, max_value=40, value=20, step=5, key="prep_test_size"
    )
    submitted = st.form_submit_button("Prepare data", type="primary", icon=":material/tune:")

# ---------- Run the preparation ----------
if submitted:
    try:
        data = df.drop(columns=dropped_columns)
        if placeholder_option == PLACEHOLDERS_AS_MISSING:
            data = replace_placeholders(data)

        X_train, X_test, y_train, y_test = split_data(
            data, target, problem_type=problem_type, test_size=test_percent / 100
        )
        column_types = get_column_types(X_train)
        preprocessor = build_preprocessor(
            column_types["numerical"], column_types["categorical"], scale=scale
        )
        # Fitted on the training set only, just to preview the result.
        # The model training page builds its own pipeline from these settings.
        X_train_ready = preprocessor.fit_transform(X_train)
    except PreprocessingError as error:
        # Remove older results so they are not mistaken for this attempt
        st.session_state.pop("prepared_data", None)
        st.error(str(error), title="The data could not be prepared")
        st.stop()

    st.session_state["prepared_data"] = {
        "dataset_file_id": st.session_state.get("dataset_file_id"),
        "target": target,
        "problem_type": problem_type,
        "dropped_columns": dropped_columns,
        "rows_without_target": int(data[target].isna().sum()),
        "placeholder_option": placeholder_option,
        "scale": scale,
        "numerical_columns": column_types["numerical"],
        "categorical_columns": column_types["categorical"],
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_count_after": X_train_ready.shape[1],
        "preview": X_train_ready.head(10),
    }

# ---------- Results ----------
prepared = get_prepared_data()  # None if nothing prepared yet, or prepared from an older dataset
if prepared is None:
    st.stop()

st.success(
    f"Data prepared for **{prepared['problem_type']}** · target **{prepared['target']}**"
)

col1, col2, col3 = st.columns(3)
col1.metric("Training rows", f"{len(prepared['X_train']):,}")
col2.metric("Testing rows", f"{len(prepared['X_test']):,}")
col3.metric(
    "Features",
    f"{prepared['X_train'].shape[1]} → {prepared['feature_count_after']}",
    help="Number of columns before → after one-hot encoding.",
)

if prepared["dropped_columns"]:
    st.caption("Dropped columns: " + ", ".join(prepared["dropped_columns"]))
if prepared["rows_without_target"]:
    st.caption(
        f"{prepared['rows_without_target']:,} rows were removed because their target is empty: "
        "a model cannot learn from them."
    )

if prepared["problem_type"] == "classification":
    st.subheader("Class balance")
    balance = pd.DataFrame({
        "Training %": prepared["y_train"].value_counts(normalize=True) * 100,
        "Testing %": prepared["y_test"].value_counts(normalize=True) * 100,
    }).round(1)
    st.dataframe(balance, alt="Percentage of each class in the training and testing sets")
    st.caption("Stratified split: both sets keep the same proportion of each class.")

st.subheader("Preview of the prepared training data")
st.dataframe(
    prepared["preview"].round(3),
    alt="First 10 rows of the training data after preprocessing, all columns numerical",
)
st.caption(
    "Every column is now a number: categories became 0/1 columns, missing values were "
    "filled, and numerical columns were standardized (if selected)."
)
