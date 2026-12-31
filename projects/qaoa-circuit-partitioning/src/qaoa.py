import cudaq
import numpy as np

from typing import List
from cudaq import spin

from .qubo import build_qubo
from .hamiltonian import qubo_to_ising
from .evaluation import total_cost


@cudaq.kernel
def qaoa_kernel(
    n: int,
    p: int,
    fields: List[float],
    sources: List[int],
    targets: List[int],
    couplings: List[float],
    pair_count: int,
    params: List[float]
):

    q = cudaq.qvector(n)

    # Initial uniform superposition
    h(q)

    for layer in range(p):

        gamma = params[layer]
        beta = params[p + layer]

        # Individual Z terms
        for i in range(n):
            rz(2.0 * gamma * fields[i], q[i])

        # ZZ interaction terms
        for k in range(pair_count):

            i = sources[k]
            j = targets[k]

            x.ctrl(q[i], q[j])
            rz(2.0 * gamma * couplings[k], q[j])
            x.ctrl(q[i], q[j])

        # Mixer Hamiltonian
        for i in range(n):
            rx(2.0 * beta, q[i])


def solve_qaoa(
    graph,
    penalty=1.0,
    p=2,
    shots=1000,
    max_iterations=200,
    seed=42
):

    Q, constant, node_ids = build_qubo(graph, penalty)
    fields, J, offset = qubo_to_ising(Q, constant)

    n = len(node_ids)

    if n == 0 or p < 1 or shots < 1 or max_iterations < 1:
        raise ValueError("Invalid QAOA configuration")

    H = float(offset) * spin.i(0)

    sources = []
    targets = []
    couplings = []

    for i in range(n):

        H += float(fields[i]) * spin.z(i)

        for j in range(i + 1, n):

            if J[i, j] != 0:

                H += float(J[i, j]) * spin.z(i) * spin.z(j)

                sources.append(i)
                targets.append(j)
                couplings.append(float(J[i, j]))

    args = (
        n,
        p,
        fields.tolist(),
        sources,
        targets,
        couplings,
        len(couplings)
    )

    # Classical optimizer
    cudaq.set_random_seed(seed)
    rng = np.random.default_rng(seed)

    optimizer = cudaq.optimizers.COBYLA()
    optimizer.max_iterations = max_iterations

    optimizer.initial_parameters = rng.uniform(
        -np.pi / 8,
        np.pi / 8,
        2 * p
    ).tolist()

    history = []

    # Objective function
    def objective(params):

        energy = cudaq.observe(
            qaoa_kernel, H, *args, params
        ).expectation()

        history.append(float(energy))

        return energy

    # Optimize parameters
    energy, params = optimizer.optimize(
        dimensions=2 * p,
        function=objective
    )

    # Sample optimized circuit
    counts = cudaq.sample(
        qaoa_kernel,
        *args,
        params,
        shots_count=shots
    )

    best_assignment = None
    best_cost = float("inf")

    # Evaluate measured candidates
    for bitstring, count in counts.items():

        assignment = dict(
            zip(node_ids, map(int, bitstring))
        )

        cost = total_cost(graph, assignment, penalty)

        if cost < best_cost:
            best_cost = cost
            best_assignment = assignment

    return {
        "assignment": best_assignment,
        "cost": best_cost,
        "expected_energy": energy,
        "parameters": params,
        "counts": dict(counts.items()),
        "history": history
    }