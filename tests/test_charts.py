"""Tests for modelia/charts.py.

We cannot look at a chart in a test, so we check what the figure contains:
its type, its data and its settings.
"""

import pandas as pd
import plotly.graph_objects as go
import pytest

from modelia.charts import (
    PUSH_DOWN_COLOR,
    PUSH_UP_COLOR,
    bar_chart,
    box_plot,
    confusion_matrix_heatmap,
    contribution_chart,
    correlation_heatmap,
    histogram,
    importance_bar_chart,
)
from modelia.eda import correlation_matrix
from modelia.evaluation import confusion_matrix_table


@pytest.fixture
def sample_df():
    """A small dataset shared by several tests."""
    return pd.DataFrame({
        "age": [25, 30, 35, 40, 45, 90],
        "balance": [100, 200, 300, 400, 500, 600],
        "job": ["nurse", "teacher", "nurse", "nurse", "teacher", "pilot"],
    })


def test_histogram_contains_the_column_values(sample_df):
    figure = histogram(sample_df, "age")
    assert isinstance(figure, go.Figure)
    assert figure.data[0].type == "histogram"
    assert list(figure.data[0].x) == [25, 30, 35, 40, 45, 90]
    assert "age" in figure.layout.title.text


def test_bar_chart_is_sorted_by_frequency(sample_df):
    figure = bar_chart(sample_df, "job")
    bars = figure.data[0]
    assert bars.type == "bar"
    assert list(bars.y) == ["nurse", "teacher", "pilot"]  # most frequent first
    assert list(bars.x) == [3, 2, 1]


def test_bar_chart_keeps_only_the_most_frequent_values(sample_df):
    figure = bar_chart(sample_df, "job", max_categories=2)
    assert list(figure.data[0].y) == ["nurse", "teacher"]
    assert "top 2" in figure.layout.title.text


def test_bar_chart_title_has_no_top_when_all_values_shown(sample_df):
    assert "top" not in bar_chart(sample_df, "job").layout.title.text


def test_box_plot(sample_df):
    figure = box_plot(sample_df, "balance")
    assert figure.data[0].type == "box"
    assert list(figure.data[0].x) == [100, 200, 300, 400, 500, 600]


def test_correlation_heatmap_uses_fixed_scale(sample_df):
    correlations = correlation_matrix(sample_df)
    figure = correlation_heatmap(correlations)
    heatmap = figure.data[0]
    assert heatmap.type == "heatmap"
    assert list(heatmap.x) == ["age", "balance"]
    # the scale must always go from -1 to +1, so that 0 is always the middle color
    assert (heatmap.zmin, heatmap.zmax) == (-1, 1)
    assert heatmap.z[0][0] == 1.0  # age with itself


def test_confusion_matrix_heatmap():
    table = confusion_matrix_table(["no", "yes", "no"], ["no", "no", "no"])
    heatmap = confusion_matrix_heatmap(table).data[0]
    assert heatmap.type == "heatmap"
    assert list(heatmap.y) == ["Real: no", "Real: yes"]
    assert heatmap.z.tolist() == [[2, 0], [1, 0]]


def test_importance_bar_chart_sorted_and_limited():
    table = pd.DataFrame({"column": [f"c{i}" for i in range(20)], "importance": range(20)})
    bars = importance_bar_chart(table, "importance", "Title", "Score drop").data[0]
    assert len(bars.y) == 15                     # only the 15 most important
    assert list(bars.y)[:2] == ["c19", "c18"]    # most important first


def test_contribution_chart_colors_and_other_columns():
    explanation = pd.DataFrame({
        "column": ["poutcome", "month", "age", "job"],
        "value": ["success", "may", 61, "nurse"],
        "contribution": [1.5, -0.4, 0.2, 0.1],
    })
    bars = contribution_chart(explanation, max_columns=2).data[0]
    assert list(bars.y) == ["poutcome = success", "month = may", "Other columns (2)"]
    assert list(bars.x) == pytest.approx([1.5, -0.4, 0.3])  # 0.2 + 0.1 added together
    assert list(bars.marker.color) == [PUSH_UP_COLOR, PUSH_DOWN_COLOR, PUSH_UP_COLOR]


@pytest.mark.parametrize("chart_function", [histogram, bar_chart, box_plot])
def test_unknown_column_raises_error(sample_df, chart_function):
    with pytest.raises(KeyError, match="salary"):
        chart_function(sample_df, "salary")
