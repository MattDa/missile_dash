"""
Iranian Missile Fire Count Dashboard
=====================================
Two Plotly charts (hourly & daily) with 14-day forecasts.
Filterable by missile type. Train/test split for metrics.
Auto-refreshes every 10 minutes; manual "Update Now" button.
"""

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, callback, dcc, html
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.genmod.families import Poisson

from data import (
    load_hourly_data, load_daily_data,
    COL_TIMESTAMP, COL_DATE, COL_COUNT, COL_MISSILE_TYPE, MISSILE_TYPES,
)

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------
ACTUAL_COLOR = "#1B3A5C"   # dark navy
FORECAST_COLOR = "#C0392B" # muted red
BG_COLOR = "#F7F8FA"       # light grey page background
CARD_BG = "#FFFFFF"        # white card
GRID_COLOR = "#E0E4EA"
DIVIDER_COLOR = "#C0392B"

# ---------------------------------------------------------------------------
# Forecasting helpers
# ---------------------------------------------------------------------------
FORECAST_DAYS = 14
TEST_HOURS = 24  # hold-out window


def _mae(actual, predicted):
    return np.mean(np.abs(np.array(actual) - np.array(predicted)))

def _rmse(actual, predicted):
    return np.sqrt(np.mean((np.array(actual) - np.array(predicted)) ** 2))

def _mape(actual, predicted):
    a, p = np.array(actual, dtype=float), np.array(predicted, dtype=float)
    mask = a != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100


def _filter_type(df, missile_type):
    """Filter dataframe by missile type; 'All' returns totals."""
    if missile_type and missile_type != "All":
        return df[df[COL_MISSILE_TYPE] == missile_type].copy()
    # Aggregate across all types
    time_col = COL_TIMESTAMP if COL_TIMESTAMP in df.columns else COL_DATE
    return df.groupby(time_col, as_index=False)[COL_COUNT].sum()


def forecast_hourly(train: pd.DataFrame, steps: int) -> pd.DataFrame:
    y = train.set_index(COL_TIMESTAMP)[COL_COUNT].asfreq("h")
    y = y.fillna(0).astype(float)
    model = ExponentialSmoothing(
        y, trend="add", seasonal="add", seasonal_periods=24,
    ).fit(optimized=True)
    pred = model.forecast(steps).clip(lower=0).round().astype(int)
    return pd.DataFrame({COL_TIMESTAMP: pred.index, COL_COUNT: pred.values})


def forecast_daily(train: pd.DataFrame, steps: int) -> pd.DataFrame:
    train = train.copy()
    train["t"] = np.arange(len(train))
    model = GLM(train[COL_COUNT],
                np.column_stack([np.ones(len(train)), train["t"]]),
                family=Poisson()).fit()
    future_t = np.arange(len(train), len(train) + steps)
    pred = model.predict(np.column_stack([np.ones(steps), future_t]))
    last_date = train[COL_DATE].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1),
                                 periods=steps, freq="D")
    return pd.DataFrame({COL_DATE: future_dates,
                          COL_COUNT: pred.round().astype(int)})


# ---------------------------------------------------------------------------
# Chart builders
# ---------------------------------------------------------------------------
_LAYOUT_COMMON = dict(
    plot_bgcolor=CARD_BG,
    paper_bgcolor=CARD_BG,
    font=dict(family="Inter, system-ui, sans-serif", color="#2C3E50"),
    margin=dict(l=50, r=30, t=50, b=50),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    xaxis=dict(gridcolor=GRID_COLOR, showline=True, linecolor=GRID_COLOR),
    yaxis=dict(gridcolor=GRID_COLOR, showline=True, linecolor=GRID_COLOR,
               title="Missiles Fired"),
)


def build_hourly_chart(missile_type="All"):
    raw = load_hourly_data()
    all_data = _filter_type(raw, missile_type)

    train = all_data.iloc[:-TEST_HOURS].copy()
    test = all_data.iloc[-TEST_HOURS:].copy()

    test_pred = forecast_hourly(train, TEST_HOURS)
    metrics = {
        "MAE": round(_mae(test[COL_COUNT], test_pred[COL_COUNT]), 2),
        "RMSE": round(_rmse(test[COL_COUNT], test_pred[COL_COUNT]), 2),
        "MAPE": round(_mape(test[COL_COUNT], test_pred[COL_COUNT]), 1),
    }

    fc = forecast_hourly(all_data, FORECAST_DAYS * 24)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=all_data[COL_TIMESTAMP], y=all_data[COL_COUNT],
        mode="lines", name="Actual",
        line=dict(color=ACTUAL_COLOR, width=2),
    ))
    bridge = pd.DataFrame({
        COL_TIMESTAMP: [all_data[COL_TIMESTAMP].iloc[-1], fc[COL_TIMESTAMP].iloc[0]],
        COL_COUNT: [all_data[COL_COUNT].iloc[-1], fc[COL_COUNT].iloc[0]],
    })
    fig.add_trace(go.Scatter(
        x=bridge[COL_TIMESTAMP], y=bridge[COL_COUNT],
        mode="lines", showlegend=False,
        line=dict(color=FORECAST_COLOR, width=2, dash="dash"),
    ))
    fig.add_trace(go.Scatter(
        x=fc[COL_TIMESTAMP], y=fc[COL_COUNT],
        mode="lines", name="Forecast (14-day)",
        line=dict(color=FORECAST_COLOR, width=2, dash="dash"),
        hovertemplate="Forecast : %{y}<extra></extra>",
    ))

    title = "Hourly Missile Fire Count"
    if missile_type and missile_type != "All":
        title += f" — {missile_type}"
    fig.update_layout(title=title, **_LAYOUT_COMMON)
    return fig, metrics


def build_daily_chart(missile_type="All"):
    raw = load_daily_data()
    all_daily = _filter_type(raw, missile_type)

    today = pd.Timestamp.now().normalize()
    daily = all_daily[all_daily[COL_DATE] < today].copy()

    if len(daily) > 1:
        train = daily.iloc[:-1].copy()
        test = daily.iloc[-1:].copy()
        test_pred = forecast_daily(train, 1)
        metrics = {
            "MAE": round(_mae(test[COL_COUNT], test_pred[COL_COUNT]), 2),
            "RMSE": round(_rmse(test[COL_COUNT], test_pred[COL_COUNT]), 2),
            "MAPE": round(_mape(test[COL_COUNT], test_pred[COL_COUNT]), 1),
        }
    else:
        metrics = {"MAE": "N/A", "RMSE": "N/A", "MAPE": "N/A"}

    fc = forecast_daily(daily, FORECAST_DAYS)

    last_actual = daily.iloc[-1:][[COL_DATE, COL_COUNT]]
    fc = pd.concat([last_actual, fc], ignore_index=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily[COL_DATE], y=daily[COL_COUNT],
        mode="lines+markers", name="Actual",
        line=dict(color=ACTUAL_COLOR, width=2.5),
        marker=dict(size=7),
    ))
    fig.add_trace(go.Scatter(
        x=fc[COL_DATE], y=fc[COL_COUNT],
        mode="lines+markers", name="Forecast (14-day)",
        line=dict(color=FORECAST_COLOR, width=2.5, dash="dash"),
        marker=dict(size=7, symbol="circle-open"),
        hovertemplate="Forecast : %{y}<extra></extra>",
    ))

    title = "Daily Missile Fire Count"
    if missile_type and missile_type != "All":
        title += f" — {missile_type}"
    fig.update_layout(title=title, **_LAYOUT_COMMON)
    return fig, metrics


# ---------------------------------------------------------------------------
# Metrics display helper
# ---------------------------------------------------------------------------
_METRIC_STYLE = {"color": "#A0A8B4", "fontSize": "11px", "fontFamily": "monospace",
                 "padding": "6px 12px 2px", "margin": "0"}

def _metrics_row(label, metrics):
    parts = "  ·  ".join(
        f"{k}: {v}{'%' if k == 'MAPE' and isinstance(v, (int, float)) else ''}"
        for k, v in metrics.items()
    )
    return html.P(f"{label}  —  {parts}", style=_METRIC_STYLE)


# ---------------------------------------------------------------------------
# Dash app
# ---------------------------------------------------------------------------
app = Dash(__name__)
app.title = "Iranian Missile Fire Count"

_DROPDOWN_OPTIONS = [{"label": "All Types", "value": "All"}] + [
    {"label": t, "value": t} for t in MISSILE_TYPES
]

app.layout = html.Div(
    style={"backgroundColor": BG_COLOR, "minHeight": "100vh",
           "fontFamily": "Inter, system-ui, sans-serif", "padding": "24px 32px"},
    children=[
        # Header
        html.Div(
            style={"display": "flex", "alignItems": "center",
                   "justifyContent": "space-between", "marginBottom": "24px",
                   "flexWrap": "wrap", "gap": "12px"},
            children=[
                html.H1("Iranian Missile Fire Count",
                         style={"margin": "0", "fontSize": "26px",
                                "color": "#1B3A5C", "fontWeight": "700"}),
                html.Div(style={"display": "flex", "alignItems": "center",
                                "gap": "16px"},
                         children=[
                             dcc.Dropdown(
                                 id="missile-type-filter",
                                 options=_DROPDOWN_OPTIONS,
                                 value="All",
                                 clearable=False,
                                 style={"width": "160px", "fontSize": "14px"},
                             ),
                             html.Span(id="last-updated",
                                       style={"color": "#7F8C8D",
                                              "fontSize": "13px"}),
                             html.Button(
                                 "⟳  Update Now", id="refresh-btn",
                                 style={
                                     "backgroundColor": DIVIDER_COLOR,
                                     "color": "#fff",
                                     "border": "none",
                                     "borderRadius": "6px",
                                     "padding": "8px 18px",
                                     "cursor": "pointer",
                                     "fontSize": "14px",
                                     "fontWeight": "600",
                                 },
                             ),
                         ]),
            ],
        ),

        # Charts
        html.Div(
            style={"display": "grid",
                   "gridTemplateColumns": "1fr 1fr",
                   "gap": "24px"},
            children=[
                html.Div(
                    style={"backgroundColor": CARD_BG, "borderRadius": "10px",
                           "boxShadow": "0 1px 4px rgba(0,0,0,0.06)",
                           "padding": "12px"},
                    children=[dcc.Graph(id="hourly-chart",
                                        config={"displayModeBar": False})],
                ),
                html.Div(
                    style={"backgroundColor": CARD_BG, "borderRadius": "10px",
                           "boxShadow": "0 1px 4px rgba(0,0,0,0.06)",
                           "padding": "12px"},
                    children=[dcc.Graph(id="daily-chart",
                                        config={"displayModeBar": False})],
                ),
            ],
        ),

        # Inconspicuous metrics row
        html.Div(id="metrics-row",
                 style={"marginTop": "8px", "display": "flex",
                        "justifyContent": "space-between"}),

        # Auto-refresh interval: 10 minutes
        dcc.Interval(id="auto-refresh", interval=600_000, n_intervals=0),
    ],
)


@callback(
    Output("hourly-chart", "figure"),
    Output("daily-chart", "figure"),
    Output("metrics-row", "children"),
    Output("last-updated", "children"),
    Input("missile-type-filter", "value"),
    Input("auto-refresh", "n_intervals"),
    Input("refresh-btn", "n_clicks"),
)
def update_charts(missile_type, _n_intervals, _n_clicks):
    h_fig, h_metrics = build_hourly_chart(missile_type)
    d_fig, d_metrics = build_daily_chart(missile_type)

    metrics_children = [
        _metrics_row("Hourly model", h_metrics),
        _metrics_row("Daily model", d_metrics),
    ]

    now = datetime.now().strftime("%b %d, %Y  %H:%M:%S")
    return h_fig, d_fig, metrics_children, f"Last updated: {now}"


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    app.run(debug=True)
