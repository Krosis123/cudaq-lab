import cudaq
import numpy as np

from cudaq import spin
from src.qaoa import qaoa_kernel


cudaq.set_target("qpp-cpu")
cudaq.set_random_seed(42)

# Two-qubit test Hamiltonian
H = 1.5 * spin.i(0) + 0.5 * spin.z(0) * spin.z(1)

args = (
    2,       # Number of qubits
    1,       # QAOA depth
    [0.0, 0.0],  # Individual Z coefficients
    [0],     # Source qubits
    [1],     # Target qubits
    [0.5],   # Interaction coefficients
    1        # Number of interactions
)

# Verify initial expected energy
initial_energy = cudaq.observe(
    qaoa_kernel, H, *args, [0.0, 0.0]
).expectation()

print("Initial energy:", initial_energy)

# Parameters derived mathematically
params = [np.pi / 2, -np.pi / 8]

final_energy = cudaq.observe(
    qaoa_kernel, H, *args, params
).expectation()

print("Final energy:", final_energy)

counts = cudaq.sample(
    qaoa_kernel,
    *args,
    params,
    shots_count=1000
)

print("Measurement counts:", counts)

assert np.isclose(initial_energy, 1.5)
assert np.isclose(final_energy, 1.0)

print("QAOA circuit verified.")