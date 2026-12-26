import pandas as pd
import streamlit as st

from modelia.data_loader import (
    DatasetError,
    get_column_types,
    get_dataset_summary,
    load_dataset,
)

st.title("Upload dataset")
st.write("Upload a CSV file. The separator (comma, semicolon, tab or |) is detected automatically.")

uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])

# Streamlit re-runs this script after every interaction, so we only read
# the file when a *new* file is uploaded, and keep the result in session_state.
if uploaded_file is not None and uploaded_file.file_id != st.session_state.get("dataset_file_id"):
    try:
        st.session_state["dataset"] = load_dataset(uploaded_file)
        st.session_state["dataset_name"] = uploaded_file.name
        st.session_state["dataset_file_id"] = uploaded_file.file_id
    except DatasetError as error:
        st.error(f"Invalid dataset: {error}")
        st.stop()

if "dataset" not in st.session_state:
    st.info("No dataset loaded yet.")
    st.stop()

df = st.session_state["dataset"]
st.success(f"Dataset loaded: **{st.session_state['dataset_name']}**")

# ---------- Summary ----------
summary = get_dataset_summary(df)
col1, col2, col3, col4 = st.columns(4)
col1.metric("Rows", f"{summary['rows']:,}")
col2.metric("Columns", summary["columns"])
col3.metric("Missing values", f"{summary['missing_values']:,}")
col4.metric("Memory", f"{summary['memory_mb']} MB")

# ---------- Preview ----------
st.subheader("Preview")
st.dataframe(df.head(10), alt="First 10 rows of the uploaded dataset")

# ---------- Columns ----------
st.subheader("Columns")
column_types = get_column_types(df)
columns_table = pd.DataFrame({
    "Column": df.columns,
    "Pandas type": df.dtypes.astype(str).values,
    "Kind": ["Numerical" if c in column_types["numerical"] else "Categorical" for c in df.columns],
    "Missing values": df.isna().sum().values,
    "Unique values": df.nunique().values,
})
st.dataframe(
    columns_table,
    hide_index=True,
    alt="Each column with its type, kind, missing values and unique values",
)
