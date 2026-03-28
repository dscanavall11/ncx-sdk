"""
Example: Solve MaxCut on a small graph using NCX.

This demonstrates the full NCX pipeline:
1. Encode a combinatorial problem as a Pauli Hamiltonian
2. Optimize using the algebraic backend
3. Compare with brute-force solution
"""

from ncx import NCXOptimizer
import time

# Define a graph (8-node ring)
edges = [(0,1), (1,2), (2,3), (3,4), (4,5), (5,6), (6,7), (7,0)]
n = 8

print(f"MaxCut on {n}-node ring graph")
print(f"Edges: {edges}")
print()

# Create optimizer
opt = NCXOptimizer(n_qubits=n)
opt.set_maxcut_problem(edges)

# Brute force (for comparison)
t0 = time.perf_counter()
bf_bs, bf_cost = opt.brute_force()
t_bf = time.perf_counter() - t0
print(f"Brute force: {bf_bs} = {bf_cost:.4f} ({t_bf:.4f}s)")

# NCX optimization
t0 = time.perf_counter()
result = opt.optimize(depth=3, n_iterations=100)
t_ncx = time.perf_counter() - t0
print(f"NCX QAOA:    {result['optimal_bitstring']} = {result['optimal_cost']:.4f} ({t_ncx:.4f}s)")
print(f"NCX found optimal: {'✓ YES' if abs(result['optimal_cost'] - bf_cost) < 0.01 else '✗ NO'}")
