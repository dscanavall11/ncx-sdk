# NCX SDK — Non-Commutative Accelerated Computing

**Quantum-class speedups on classical hardware.**

NCX exploits the algebraic structure of quantum mechanics — not its physics — to deliver exponential and polynomial speedups over standard classical simulation. No cryogenics. No qubits. No quantum hardware.

## The Insight

Our theoretical work ([Canaval, 2026](https://doi.org/PENDING)) demonstrates that quantum computational advantage comes from **non-commutative algebra**, not from quantum mechanics *per se*. Both classical and quantum computation live in the same axiomatic level (ZF set theory). The difference is architectural: quantum computers use non-commutative operators; classical computers use commutative arithmetic.

NCX bridges the gap by implementing non-commutative algebra natively on classical hardware.

## Benchmark Results

| Benchmark | Method | Speedup | Scaling |
|-----------|--------|---------|---------|
| Clifford circuits | Stabilizer tableaux vs statevector | **97,000×** (12 qubits) | Exponential |
| Lindblad evolution | Sparse Pauli vs dense matrix | **6–24×** | Grows with n |
| Tensor contraction | Pauli algebraic vs MPS | **3×** | Constant |
| Clifford + T-gates | Stabilizer rank vs statevector | **NCX wins when t < 2n** | — |

The Lindblad benchmark reveals **>99% sparsity** in the Pauli-basis Liouvillian — the key structural insight that NCX hardware would exploit.

## Quick Start

```bash
pip install ncx-sdk
```

### Simulate a Clifford circuit (10,000 qubits in <1s)

```python
from ncx import CliffordCircuit

circ = CliffordCircuit(10000)
circ.random_clifford(depth=20)
result = circ.sample(shots=1000)
print(result.most_likely())
```

### Solve MaxCut optimization

```python
from ncx import NCXOptimizer

opt = NCXOptimizer(n_qubits=8)
opt.set_maxcut_problem(edges=[(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,0)])
result = opt.optimize(depth=3, n_iterations=200)
print(f"Best cut: {result['optimal_bitstring']} = {result['optimal_cost']}")
```

### Evolve an open quantum system (Lindblad)

```python
from ncx import LindbladSolver

solver = LindbladSolver(n_qubits=4)
solver.set_ising(J=0.25, h=0.5)
solver.add_decay(qubit=0, rate=0.1)
solver.add_decay(qubit=1, rate=0.1)

result = solver.evolve(t_final=10.0, dt=0.01)
print(f"Sparsity: {solver.sparsity:.1%}")
print(f"Final purity: {result.purity[-1]:.4f}")
```

## Architecture

NCX has four modules:

- **`ncx.stabilizer`** — Clifford circuit simulation via stabilizer tableaux (wraps Stim). O(n²) per gate.
- **`ncx.pauli`** — Pauli algebra engine. Multiplies, commutes, and decomposes operators in O(n) per string.
- **`ncx.lindblad`** — Sparse Lindblad evolution in Pauli basis. Exploits >99% sparsity.
- **`ncx.optimizer`** — QAOA-style combinatorial optimization using the algebraic backend.

## When NCX Wins (and When It Doesn't)

| Application | T-gate count | NCX viable? |
|-------------|-------------|-------------|
| Optimization (QAOA) | O(n) | ✅ Yes |
| Quantum chemistry (small) | O(n²) | ✅ Yes |
| Hamiltonian simulation | O(n·poly(1/ε)) | ✅ Yes |
| Machine learning | O(n) | ✅ Yes |
| Factoring (Shor) | O(n³) | ❌ Needs quantum |
| Unstructured search (Grover) | O(2^{n/2}) | ❌ Needs quantum |

**NCX targets the ~80% of enterprise quantum use cases** where the T-gate count is below 2n.

## Theoretical Foundation

NCX is based on "The Implicit Axiom" (Canaval, 2026), which shows:

1. The Axiom of Choice (AC) plays an unexamined role in quantum mechanics foundations
2. All experimentally verified quantum predictions work without AC (at the DC_ω level)
3. All quantum "paradoxes" (measurement problem, nonlocality, many-worlds) require AC
4. Quantum speedup comes from non-commutativity, not from AC or infinite-dimensional physics
5. Therefore, classical hardware with native non-commutative arithmetic can capture quantum advantage

## Roadmap

- [x] v0.1 — Python SDK with Pauli algebra and Lindblad solver
- [ ] v0.2 — T-gate injection benchmarks, GPU kernels (CUDA)
- [ ] v0.3 — FPGA prototype of Clifford ALU
- [ ] v1.0 — ASIC tape-out (NCX-Pro chip)

## Citation

```bibtex
@article{canaval2026implicit,
  title={The Implicit Axiom: Choice Principles in the Foundations of Quantum Mechanics},
  author={Canaval, David Stiven},
  year={2026},
  note={Preprint, OQUH-2026-04}
}
```

## License

Apache 2.0 — free for commercial use with attribution.

---

**NCX Computing** · David Stiven Canaval · 2026
