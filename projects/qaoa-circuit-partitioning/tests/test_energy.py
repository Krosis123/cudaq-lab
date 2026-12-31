from itertools import product
import numpy as np

from src.graph import CircuitGraph
from src.evaluation import total_cost
from src.qubo import build_qubo
from src.hamiltonian import qubo_to_ising

graph = CircuitGraph()

for i in range(4):
    graph.add_node(i)

graph.add_edge(0, 1)
graph.add_edge(1, 2)
graph.add_edge(2, 3)

penalty = 2.0

Q, constant, node_ids = build_qubo(graph, penalty)
h, J, offset = qubo_to_ising(Q, constant)

for bits in product([0, 1], repeat=graph.num_nodes):

    x = np.array(bits)
    z = 1 - 2 * x

    assignment = dict(zip(node_ids, bits))

    original = total_cost(graph, assignment, penalty)
    qubo = x @ Q @ x + constant
    ising = offset + h @ z + z @ J @ z

    assert np.allclose([qubo, ising], original)

print("All energy representations agree.")
