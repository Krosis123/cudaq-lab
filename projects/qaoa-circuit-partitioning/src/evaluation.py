def cut_cost(graph, assignment):
    cost = 0.0

    for edge in graph.edges:
        if assignment[edge.source] != assignment[edge.target]:
            cost += edge.weight

    return cost


def balance_cost(graph, assignment):
    total_weight = sum(
        node.weight for node in graph.nodes.values()
    )

    partition_weight = sum(
        node.weight * assignment[node.id]
        for node in graph.nodes.values()
    )

    return (partition_weight - total_weight / 2) ** 2


def total_cost(graph, assignment, penalty=1.0):
    return (
        cut_cost(graph, assignment)
        + penalty * balance_cost(graph, assignment)
    )