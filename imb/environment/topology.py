"""Safe abstract network topology generation."""

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass(frozen=True, slots=True)
class NodeInfo:
    """Non-operational metadata used by the simulator."""

    risk: float
    target: bool = False


def generate_topology(num_nodes: int, edge_probability: float, rng: np.random.Generator) -> tuple[nx.Graph, dict[int, NodeInfo]]:
    """Generate a connected undirected graph with abstract node risk values."""
    graph = nx.erdos_renyi_graph(num_nodes, edge_probability, seed=rng)
    for component in nx.connected_components(graph):
        if len(component) == num_nodes:
            break
        components = list(nx.connected_components(graph))
        for left, right in zip(components, components[1:]):
            graph.add_edge(next(iter(left)), next(iter(right)))
        break
    nodes = {node: NodeInfo(risk=float(rng.uniform(0.1, 1.0))) for node in graph.nodes}
    target = int(rng.integers(0, num_nodes))
    nodes[target] = NodeInfo(risk=nodes[target].risk, target=True)
    return graph, nodes
