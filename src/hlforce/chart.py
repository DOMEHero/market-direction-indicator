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


def write_dashboard_index(markets, intervals, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    market_options = "".join(f'<option value="{m}">{m}</option>' for m in markets)
    interval_options = "".join(f'<option value="{i}">{i}</option>' for i in intervals)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Hyperliquid Force Lab</title>
  <style>
    body {{ margin: 0; font-family: system-ui, sans-serif; background: #f8fafc; color: #0f172a; }}
    header {{ display: flex; gap: 16px; align-items: center; padding: 14px 20px; background: white; border-bottom: 1px solid #e2e8f0; }}
    h1 {{ font-size: 18px; margin: 0 20px 0 0; }}
    label {{ font-size: 13px; font-weight: 600; }}
    select {{ margin-left: 6px; padding: 6px 9px; }}
    iframe {{ width: 100%; height: calc(100vh - 66px); border: 0; }}
  </style>
</head>
<body>
  <header>
    <h1>Hyperliquid upward/downward force</h1>
    <label>Market <select id="market">{market_options}</select></label>
    <label>Interval <select id="interval">{interval_options}</select></label>
  </header>
  <iframe id="chart"></iframe>
  <script>
    const market = document.getElementById('market');
    const interval = document.getElementById('interval');
    const chart = document.getElementById('chart');
    function update() {{ chart.src = `${{interval.value}}/charts/${{market.value}}.html`; }}
    market.addEventListener('change', update);
    interval.addEventListener('change', update);
    update();
  </script>
</body>
</html>
"""
    path = output_dir / "index.html"
    path.write_text(html, encoding="utf-8")
    return path
