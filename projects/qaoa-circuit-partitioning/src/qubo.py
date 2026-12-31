import numpy as np
def build_qubo(graph, penalty=1.0):

    node_ids = list(graph.nodes)
    n = len(node_ids)

    index = {
        node_id: i
        for i, node_id in enumerate(node_ids)
    }
    Q = np.zeros((n, n))
    # Communication cost
    for edge in graph.edges:
        i, j = sorted([
            index[edge.source],
            index[edge.target]
        ])
        if i == j:
            continue

        w = edge.weight

        Q[i, i] += w
        Q[j, j] += w
        Q[i, j] -= 2 * w

    # Workload balance meow
    weights = np.array([
        graph.nodes[node_id].weight
        for node_id in node_ids
    ])
    B = weights.sum() / 2
    for i in range(n):
        Q[i, i] += penalty * (
            weights[i] ** 2 - 2 * B * weights[i]
        )

        for j in range(i + 1, n):
            Q[i, j] += (
                2 * penalty * weights[i] * weights[j]
            )
    constant = penalty * B ** 2
    return Q, constant, node_ids