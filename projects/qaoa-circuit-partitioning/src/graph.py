from dataclasses import dataclass
@dataclass
class Node:
    id: int
    weight: float = 1.0
@dataclass
class Edge:
    source: int
    target: int
    weight: float = 1.0
class CircuitGraph:
    def __init__(self):
        self.nodes = {}
        self.edges = []

    def add_node(self, node_id, weight=1.0):
        if node_id in self.nodes:
            raise ValueError("node already there")

        self.nodes[node_id] = Node(node_id, weight)

    def add_edge(self, source, target, weight=1.0):
        if source not in self.nodes or target not in self.nodes:
            raise ValueError("Invalid node ID")

        self.edges.append(Edge(source, target, weight))

    @property
    def num_nodes(self):
        return len(self.nodes)

    @property
    def num_edges(self):
        return len(self.edges)