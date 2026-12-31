import numpy as np


def qubo_to_ising(Q, constant=0.0):

    n = Q.shape[0]
    h = np.zeros(n)
    J = np.zeros((n, n))
    offset = constant
    for i in range(n):
        offset += Q[i, i] / 2
        h[i] -= Q[i, i] / 2
    for i in range(n):
        for j in range(i + 1, n):

            coefficient = Q[i, j] / 4

            offset += coefficient

            h[i] -= coefficient
            h[j] -= coefficient
            J[i, j] += coefficient
    return h, J, offset