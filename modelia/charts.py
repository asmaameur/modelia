"""Build Plotly charts for Exploratory Data Analysis.

Every function returns a Plotly Figure. The figure is only *built* here;
showing it is the job of the interface (st.plotly_chart in Streamlit).
"""

import pandas as pd
import plotly.graph_objects as go

# One color for single-series charts (every chart here shows one series).
SERIES_COLOR = "#257de0"

# Diverging scale for correlations: blue = negative, gray = 0, red = positive.
CORRELATION_COLORSCALE = [
    [0.0, "#1757ac"],
    [0.5, "#efefef"],
    [1.0, "#dc3c3d"],
]

# Sequential scale for counts: light = few rows, dark = many rows.
COUNT_COLORSCALE = [[0.0, "#cce3fd"], [1.0, "#0e3d7e"]]

MAX_CATEGORIES = 20  # a bar chart with more bars than this becomes unreadable


def _check_column(df: pd.DataFrame, column: str) -> None:
    """Raise a clear error if the column does not exist."""
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in the dataset.")


def histogram(df: pd.DataFrame, column: str, bins: int = 30) -> go.Figure:
    """Show the distribution of a numerical column.

    The values are grouped into `bins` intervals; each bar is the number of
    rows whose value falls in that interval.
    """
    _check_column(df, column)
    figure = go.Figure(go.Histogram(
        x=df[column],
        nbinsx=bins,
        marker_color=SERIES_COLOR,
        hovertemplate=f"{column}: %{{x}}<br>Rows: %{{y:,}}<extra></extra>",
    ))
    figure.update_layout(
        title=f"Distribution of {column}",
        xaxis_title=column,
        yaxis_title="Number of rows",
        bargap=0.05,  # thin gap so neighbouring bars stay distinct
    )
    return figure


def bar_chart(df: pd.DataFrame, column: str, max_categories: int = MAX_CATEGORIES) -> go.Figure:
    """Show how often each value of a (categorical) column appears.

    Bars are horizontal and sorted, most frequent on top. Only the
    `max_categories` most frequent values are shown.
    """
    _check_column(df, column)
    counts = df[column].value_counts().head(max_categories)

    title = f"Values of {column}"
    if df[column].nunique() > max_categories:
        title += f" (top {max_categories})"

    figure = go.Figure(go.Bar(
        x=counts.values,
        y=counts.index.astype(str),
        orientation="h",
        marker_color=SERIES_COLOR,
        text=counts.values,
        texttemplate="%{text:,}",
        textposition="outside",
        hovertemplate="%{y}: %{x:,} rows<extra></extra>",
    ))
    figure.update_layout(
        title=title,
        xaxis_title="Number of rows",
        yaxis_autorange="reversed",  # first (most frequent) value at the top
        barcornerradius=4,
        height=max(300, 28 * len(counts) + 120),  # grow with the number of bars
    )
    return figure


def box_plot(df: pd.DataFrame, column: str) -> go.Figure:
    """Show the spread of a numerical column and its outliers.

    The box goes from Q1 to Q3 (the middle 50% of the data), the line inside
    is the median, and the dots beyond the "whiskers" are outliers (IQR rule).
    """
    _check_column(df, column)
    figure = go.Figure(go.Box(
        x=df[column],
        name=column,
        marker_color=SERIES_COLOR,
        boxpoints="outliers",
    ))
    figure.update_layout(title=f"Spread of {column}", xaxis_title=column, showlegend=False)
    return figure


def confusion_matrix_heatmap(table: pd.DataFrame) -> go.Figure:
    """Show a confusion matrix (from evaluation.confusion_matrix_table) as a grid.

    Each cell shows its count. Darker = more rows.
    """
    figure = go.Figure(go.Heatmap(
        z=table.values,
        x=table.columns,
        y=table.index,
        colorscale=COUNT_COLORSCALE,
        text=table.values,
        texttemplate="%{text:,}",
        hovertemplate="%{y} · %{x}: %{z:,} rows<extra></extra>",
        showscale=False,  # the numbers are written in the cells
    ))
    figure.update_layout(
        title="Confusion matrix (test set)",
        yaxis_autorange="reversed",  # first class at the top, like a table
        height=max(300, 90 * len(table) + 120),
    )
    return figure


def correlation_heatmap(correlations: pd.DataFrame) -> go.Figure:
    """Show a correlation matrix (from eda.correlation_matrix) as a colored grid.

    The color scale is fixed from -1 to +1 so that gray always means
    "no linear relationship", whatever the dataset.
    """
    figure = go.Figure(go.Heatmap(
        z=correlations.values,
        x=correlations.columns,
        y=correlations.index,
        colorscale=CORRELATION_COLORSCALE,
        zmin=-1,
        zmax=1,
        text=correlations.values,
        texttemplate="%{text:.2f}",
        hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
        colorbar={"title": "Correlation"},
    ))
    figure.update_layout(
        title="Correlation between numerical columns",
        yaxis_autorange="reversed",  # same order as a table: first column at the top
        height=max(350, 45 * len(correlations) + 150),
    )
    return figure
