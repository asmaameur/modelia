import streamlit as st

from modelia import charts, eda
from modelia.data_loader import get_column_types

st.title("Explore data")

# The dataset is loaded on the Upload page and shared through session_state.
if "dataset" not in st.session_state:
    st.info("No dataset loaded yet. Upload a CSV file on the **Upload Dataset** page first.")
    st.stop()

df = st.session_state["dataset"]
column_types = get_column_types(df)
st.caption(
    f"Dataset: **{st.session_state['dataset_name']}** · {len(df):,} rows · "
    f"{df.shape[1]} columns ({len(column_types['numerical'])} numerical, "
    f"{len(column_types['categorical'])} categorical)"
)

# Only the selected section is calculated and drawn, which keeps the page fast.
section = st.segmented_control(
    "Section",
    ["Missing values", "Statistics", "Distributions", "Correlations"],
    default="Missing values",
    required=True,
    key="eda_section",
)

# ---------- Missing values ----------
if section == "Missing values":
    missing = eda.missing_values_table(df)
    hidden = eda.hidden_missing_values(df)

    col1, col2 = st.columns(2)
    col1.metric("Empty cells", f"{missing['missing'].sum():,}")
    col2.metric("Placeholder cells (e.g. \"unknown\")", f"{hidden['placeholder_values'].sum():,}")

    st.subheader("Empty cells")
    missing = missing[missing["missing"] > 0]
    if missing.empty:
        st.success("No column contains empty cells.")
    else:
        st.dataframe(missing, hide_index=True, alt="Columns that contain empty cells")

    st.subheader("Hidden missing values")
    if hidden.empty:
        st.success("No placeholder text such as \"unknown\" or \"?\" was found.")
    else:
        st.warning(
            "These cells are not empty, but their text (such as \"unknown\") means "
            "the value is missing. They will need a decision during preprocessing.",
            title="Hidden missing values found",
        )
        st.dataframe(hidden, hide_index=True, alt="Columns that contain placeholder texts")

# ---------- Statistics ----------
elif section == "Statistics":
    st.subheader("Numerical columns")
    if column_types["numerical"]:
        st.dataframe(eda.numerical_summary(df), alt="Mean, median, spread and range of each numerical column")
        st.caption("When the mean is far from the median, a few extreme values pull the mean.")

        st.subheader("Outliers (IQR rule)")
        st.dataframe(eda.count_outliers_iqr(df), hide_index=True, alt="Number of outliers in each numerical column")
        st.caption(
            "A value is counted as an outlier if it lies more than 1.5 × IQR below Q1 "
            "or above Q3. An outlier is not always an error: always check what it means."
        )
    else:
        st.info("The dataset has no numerical columns.")

    st.subheader("Categorical columns")
    if column_types["categorical"]:
        st.dataframe(eda.categorical_summary(df), hide_index=True, alt="Distinct values and most frequent value of each categorical column")
    else:
        st.info("The dataset has no categorical columns.")

# ---------- Distributions ----------
elif section == "Distributions":
    column = st.selectbox("Column", df.columns, key="eda_column")

    if column in column_types["numerical"]:
        median = df[column].median()
        st.plotly_chart(
            charts.histogram(df, column),
            alt=f"Distribution of {column}, median {median:,.2f}",
        )
        st.plotly_chart(
            charts.box_plot(df, column),
            alt=f"Spread of {column} with its outliers",
        )
    else:
        balance = eda.class_balance(df, column)
        top = balance.iloc[0]
        st.plotly_chart(
            charts.bar_chart(df, column),
            alt=f"Values of {column}, most frequent is {top['value']} ({top['percent']}%)",
        )
        st.dataframe(balance, hide_index=True, alt=f"Count and percentage of each value of {column}")

# ---------- Correlations ----------
elif section == "Correlations":
    correlations = eda.correlation_matrix(df)
    if correlations.empty:
        st.info("At least 2 numerical columns are needed to calculate correlations.")
    else:
        st.plotly_chart(
            charts.correlation_heatmap(correlations),
            alt="Correlation between each pair of numerical columns",
        )
        st.caption(
            "Red = the two columns rise together, blue = one rises while the other falls, "
            "gray = no linear relationship. Correlation does not mean causation."
        )
