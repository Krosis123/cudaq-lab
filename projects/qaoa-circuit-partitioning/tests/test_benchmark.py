import cudaq

from src.graph import CircuitGraph
from src.benchmark import benchmark

cudaq.set_target("qpp-cpu")

graph = CircuitGraph()

for i in range(6):
    graph.add_node(i)

edges = [
    (0, 1),
    (0, 2),
    (1, 2),
    (2, 3),
    (3, 4),
    (3, 5),
    (4, 5)
]

for i, j in edges:
    graph.add_edge(i, j)

result = benchmark(
    graph,
    penalty=2.0,
    p=2,
    shots=2000,
    max_iterations=200
)

for key, value in result.items():
    print(f"{key}: {value}")