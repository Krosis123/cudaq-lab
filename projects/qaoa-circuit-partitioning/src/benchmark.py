import math
from time import perf_counter

from .classical import solve_exact
from .qaoa import solve_qaoa
from .evaluation import total_cost


def benchmark(graph, penalty=1.0, **qaoa_options):

    # Classical execution
    start = perf_counter()

    classical = solve_exact(graph, penalty)

    classical_time = perf_counter() - start

    # QAOA execution
    start = perf_counter()

    quantum = solve_qaoa(
        graph,
        penalty=penalty,
        **qaoa_options
    )

    quantum_time = perf_counter() - start

    optimal_cost = classical["cost"]

    # Calculate optimality gap
    gap = quantum["cost"] - optimal_cost

    # Calculate success probability
    node_ids = list(graph.nodes)

    optimal_shots = 0
    total_shots = sum(quantum["counts"].values())

    for bitstring, count in quantum["counts"].items():

        assignment = dict(
            zip(node_ids, map(int, bitstring))
        )

        cost = total_cost(graph, assignment, penalty)

        if math.isclose(cost, optimal_cost, abs_tol=1e-8):
            optimal_shots += count

    return {
        "nodes": graph.num_nodes,
        "edges": graph.num_edges,
        "classical_cost": optimal_cost,
        "qaoa_cost": quantum["cost"],
        "optimality_gap": gap,
        "success_probability": optimal_shots / total_shots,
        "classical_time": classical_time,
        "qaoa_time": quantum_time,
        "objective_evaluations": len(quantum["history"])
    }