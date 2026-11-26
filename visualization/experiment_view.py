"""Plotly charts for Stage 5/6 report artifacts."""

import plotly.graph_objects as go

from .metrics import numeric


def comparison_figure(summaries: list[dict[str, object]], metric: str = "zero_sum_return_mean") -> go.Figure:
    if not summaries:
        return go.Figure().update_layout(title="No experiment summaries available")
    labels = [f"{row.get('scenario', '?')} — {row.get('attacker_policy', '?')} vs {row.get('defender_policy', '?')}" for row in summaries]
    values = [numeric(row.get(metric), 0.0) or 0.0 for row in summaries]
    figure = go.Figure(go.Bar(x=labels, y=values, marker_color="#1f4e79"))
    figure.update_layout(title=f"{metric} by scenario and policy pair", template="plotly_white", xaxis_tickangle=-45, yaxis_title=metric)
    return figure


def outcome_figure(summaries: list[dict[str, object]]) -> go.Figure:
    labels = [f"{row.get('scenario', '?')} — {row.get('attacker_policy', '?')} vs {row.get('defender_policy', '?')}" for row in summaries]
    figure = go.Figure()
    figure.add_bar(x=labels, y=[numeric(row.get("attacker_success_rate"), 0.0) or 0.0 for row in summaries], name="attacker success")
    figure.add_bar(x=labels, y=[numeric(row.get("containment_rate"), 0.0) or 0.0 for row in summaries], name="defender containment")
    figure.update_layout(barmode="group", yaxis_range=[0, 1], title="Outcome rates", template="plotly_white", xaxis_tickangle=-45)
    return figure
