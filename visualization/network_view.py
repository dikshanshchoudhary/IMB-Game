"""Plotly topology rendering for the abstract IMB environment."""

import networkx as nx
import plotly.graph_objects as go

from imb.environment import IMBEnv


def topology_figure(env: IMBEnv) -> go.Figure:
    """Render only the abstract graph and simulator state; no real network I/O."""
    if env.graph.number_of_nodes() == 0:
        raise ValueError("environment must be reset before plotting topology")
    positions = nx.spring_layout(env.graph, seed=17)
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    for left, right in env.graph.edges:
        edge_x.extend([float(positions[left][0]), float(positions[right][0]), None])
        edge_y.extend([float(positions[left][1]), float(positions[right][1]), None])
    edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines", line={"width": 1, "color": "#9aa4b2"}, hoverinfo="none", name="abstract links")
    node_x = [float(positions[node][0]) for node in env.graph.nodes]
    node_y = [float(positions[node][1]) for node in env.graph.nodes]
    colors: list[str] = []
    labels: list[str] = []
    for node in env.graph.nodes:
        if node == env.state.attacker_node:
            colors.append("#d62728")
            labels.append(f"Node {node} — attacker")
        elif node == env.state.defender_node:
            colors.append("#1f77b4")
            labels.append(f"Node {node} — defender")
        elif node == env.state.target_node:
            colors.append("#2ca02c")
            labels.append(f"Node {node} — target")
        else:
            colors.append("#c7ced8")
            labels.append(f"Node {node}")
    node_trace = go.Scatter(x=node_x, y=node_y, mode="markers+text", text=[str(node) for node in env.graph.nodes], textposition="top center", hovertext=labels, hoverinfo="text", marker={"size": 18, "color": colors, "line": {"width": 1, "color": "#273142"}}, name="abstract nodes")
    figure = go.Figure([edge_trace, node_trace])
    figure.update_layout(title="Abstract simulated network", showlegend=True, xaxis={"visible": False}, yaxis={"visible": False}, margin={"l": 10, "r": 10, "t": 45, "b": 10}, template="plotly_white")
    return figure
