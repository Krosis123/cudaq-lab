from itertools import product

from .evaluation import total_cost


def solve_exact(graph, penalty=1.0, max_nodes=20):

    node_ids = list(graph.nodes)
    n = len(node_ids)

    if n > max_nodes:
        raise ValueError("Graph too large for exhaustive search")

    best_cost = float("inf")
    best_assignment = None

    for bits in product([0, 1], repeat=n):

        assignment = dict(zip(node_ids, bits))

        cost = total_cost(graph, assignment, penalty)

        if cost < best_cost:
            best_cost = cost
            best_assignment = assignment

    return {
        "assignment": best_assignment,
        "cost": best_cost,
        "evaluations": 2 ** n
    }