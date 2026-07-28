from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def make_force_chart(frame, title: str, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.68, 0.32],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    fig.add_trace(
        go.Candlestick(
            x=frame["timestamp"],
            open=frame["open"],
            high=frame["high"],
            low=frame["low"],
            close=frame["close"],
            name="K-line",
            increasing_line_color="#16a34a",
            decreasing_line_color="#dc2626",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=frame["timestamp"],
            y=frame["pred_up_force"],
            name="Upward force",
            marker_color="#16a34a",
            opacity=0.72,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Bar(
            x=frame["timestamp"],
            y=-frame["pred_down_force"],
            name="Downward force",
            marker_color="#dc2626",
            opacity=0.72,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=frame["timestamp"],
            y=frame["pred_balance"],
            name="Relative balance",
            mode="lines",
            line={"color": "#2563eb", "width": 1.5},
            hovertemplate="Balance: %{y:.3f}<extra></extra>",
        ),
        row=2,
        col=1,
        secondary_y=True,
    )
    fig.update_layout(
        title=title,
        template="plotly_white",
        barmode="relative",
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "y": 1.02, "x": 0},
        margin={"l": 65, "r": 65, "t": 80, "b": 45},
        height=860,
    )
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Force (notional/s)", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Balance", range=[-1.05, 1.05], row=2, col=1, secondary_y=True)
    fig.write_html(output_path, include_plotlyjs="cdn", full_html=True)
    return output_path
