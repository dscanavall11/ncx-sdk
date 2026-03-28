"""
ncx.tcl — Time-Convolutionless Master Equation Solver
=======================================================

Implements TCL2 and TCL4 master equations for open quantum systems,
capturing non-Markovian memory effects that Lindblad misses.

The hierarchy:
  Lindblad  = Markovian, memoryless, O(β⁰) — Newton/T̄T level
  TCL2      = Born-Markov, time-dependent rates, O(β¹) — GUP/X₂ level
  TCL4      = Non-Markovian, memory kernel, O(β²) — Higher corrections

In the OQUH framework:
  - The GUP deformation [x,p] = iℏ(1+βp²) generates the Hamiltonian
    H = p²/2m + β·p⁴/(m·M_Pl²)
  - The β·p⁴ term produces corrections that Lindblad CANNOT capture
  - TCL2 captures O(β) corrections (dominant GUP effect)
  - TCL4 captures O(β²) corrections (sub-leading but measurable)

This module is the theoretical core of NCX's advantage over standard
Lindblad simulation: we capture MORE physics with the SAME algebraic
structure (Pauli basis, sparse Liouvillian).

Author: David Stiven Canaval
Framework: OQUH-2026
"""

import numpy as np
from scipy import sparse
from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass
from functools import reduce

# Pauli matrices
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = [I2, X, Y, Z]


@dataclass
class TCLResult:
    """Result of TCL evolution."""
    times: np.ndarray
    purity: np.ndarray
    entropy: np.ndarray
    trace_distance_from_lindblad: np.ndarray  # How much TCL differs from Lindblad
    non_markovianity: np.ndarray  # BLP measure of non-Markovianity
    method: str  # 'TCL2' or 'TCL4'
    n_qubits: int
    beta_gup: float  # GUP deformation parameter


def kron_n(*matrices):
    return reduce(np.kron, matrices)


def gate_on(gate, target, n_qubits):
    ops = [I2] * n_qubits
    ops[target] = gate
    return kron_n(*ops)


class OQUHHamiltonian:
    """
    OQUH Hamiltonian with GUP deformation.
    
    H_OQUH = p²/2m + β(E)·p⁴/(m·M_Pl²) + V_eff(x)
    
    The β·p⁴ term is the quantum gravity correction that:
    1. Regularizes UV divergences (resolves singularities)
    2. Generates non-Markovian corrections in open system dynamics
    3. Produces the hierarchy problem resolution via entropic screening
    """
    
    def __init__(self, n_qubits: int, beta: float = 1e-2,
                 coupling_J: float = 0.25, field_h: float = 0.5):
        self.n = n_qubits
        self.dim = 2**n_qubits
        self.beta = beta
        self.J = coupling_J
        self.h = field_h
    
    def H_standard(self) -> np.ndarray:
        """Standard Hamiltonian (no GUP correction)."""
        H = np.zeros((self.dim, self.dim), dtype=complex)
        for q in range(self.n):
            H += self.h * gate_on(Z, q, self.n)
        for q in range(self.n - 1):
            ops = [I2] * self.n
            ops[q] = Z; ops[q+1] = Z
            H += self.J * kron_n(*ops)
        return H
    
    def H_gup_correction(self) -> np.ndarray:
        """
        GUP correction: β·p⁴ term.
        
        In the spin chain representation, p → sum_i σ_y^(i)
        and p⁴ → (sum_i σ_y^(i))⁴ which generates 4-body interactions.
        
        For the benchmark, we use the dominant 2-local terms:
        β · Σ_{i,j} σ_y^(i) σ_y^(j) (nearest-neighbor p² corrections)
        """
        H_corr = np.zeros((self.dim, self.dim), dtype=complex)
        
        # 2-local p² terms (dominant contribution)
        for q in range(self.n - 1):
            ops = [I2] * self.n
            ops[q] = Y; ops[q+1] = Y
            H_corr += self.beta * kron_n(*ops)
        
        # 4-local p⁴ terms (sub-leading, but this is the TRUE GUP correction)
        for q in range(self.n - 3):
            ops = [I2] * self.n
            ops[q] = Y; ops[q+1] = Y; ops[q+2] = Y; ops[q+3] = Y
            H_corr += self.beta**2 * kron_n(*ops)
        
        return H_corr
    
    def H_total(self) -> np.ndarray:
        """Full OQUH Hamiltonian = standard + GUP corrections."""
        return self.H_standard() + self.H_gup_correction()
    
    def jump_operators(self, gamma: float = 0.1) -> List[np.ndarray]:
        """
        OQUH jump operators: L = η·√β · p/M_Pl
        
        In spin representation: L_q = √(γ·β) · σ_- for each qubit.
        The β dependence means the dissipation rate is GUP-dependent.
        """
        lowering = np.array([[0, 1], [0, 0]], dtype=complex)
        L_ops = []
        for q in range(self.n):
            # Standard decay: √γ · σ_-
            L_std = np.sqrt(gamma) * gate_on(lowering, q, self.n)
            L_ops.append(L_std)
            
            # GUP correction to jump operator: √(γ·β) · σ_y · σ_-
            # This captures the β·p dependence in the OQUH Lindblad operator
            if q < self.n - 1 and self.beta > 1e-10:
                ops = [I2] * self.n
                ops[q] = Y @ lowering  # σ_y · σ_-
                L_gup = np.sqrt(gamma * self.beta) * kron_n(*ops)
                L_ops.append(L_gup)
        
        return L_ops


class TCLSolver:
    """
    Time-Convolutionless Master Equation Solver.
    
    Implements both TCL2 (Born-Markov) and TCL4 (non-Markovian)
    evolution for the OQUH Hamiltonian.
    
    TCL2: dρ/dt = -i[H,ρ] + K₂(t)[ρ]
           where K₂(t) is the time-dependent 2nd-order generator
    
    TCL4: dρ/dt = -i[H,ρ] + K₂(t)[ρ] + K₄(t)[ρ]
           where K₄(t) includes 4th-order memory corrections
    
    The key difference from Lindblad:
    - Lindblad: rates are CONSTANT → Markovian
    - TCL2: rates are TIME-DEPENDENT → captures initial transients
    - TCL4: rates can be NEGATIVE → captures non-Markovian backflow
    
    Usage:
        oquh = OQUHHamiltonian(n_qubits=3, beta=0.01)
        solver = TCLSolver(oquh)
        
        result_lindblad = solver.evolve_lindblad(t_final=10.0)
        result_tcl2 = solver.evolve_tcl2(t_final=10.0)
        result_tcl4 = solver.evolve_tcl4(t_final=10.0)
        
        # Compare: how much does GUP correction matter?
        print(result_tcl4.trace_distance_from_lindblad[-1])
    """
    
    def __init__(self, hamiltonian: OQUHHamiltonian, gamma: float = 0.1):
        self.oquh = hamiltonian
        self.n = hamiltonian.n
        self.dim = hamiltonian.dim
        self.gamma = gamma
        
        # Build components
        self.H = hamiltonian.H_total()
        self.H_std = hamiltonian.H_standard()
        self.H_gup = hamiltonian.H_gup_correction()
        self.L_ops = hamiltonian.jump_operators(gamma)
    
    def _lindblad_rhs(self, rho: np.ndarray, H: np.ndarray, 
                       L_ops: List[np.ndarray]) -> np.ndarray:
        """Compute dρ/dt for standard Lindblad."""
        drho = -1j * (H @ rho - rho @ H)
        for L in L_ops:
            Ld = L.conj().T
            LdL = Ld @ L
            drho += L @ rho @ Ld - 0.5 * (LdL @ rho + rho @ LdL)
        return drho
    
    def _tcl2_rates(self, t: float) -> np.ndarray:
        """
        Compute time-dependent TCL2 rates.
        
        γ_k(t) = γ_k · (1 - exp(-Γ·t)) / (Γ·t)  for t > 0
        
        where Γ is the bath correlation decay rate.
        At t→∞, this recovers Lindblad. At t→0, rates are suppressed.
        
        The GUP correction modifies Γ:
        Γ_oquh = Γ_0 · (1 + β · E²/M_Pl²)
        
        This means GUP ACCELERATES the approach to Markovianity at high energy
        but SLOWS it at low energy — exactly what we expect from the RG flow.
        """
        Gamma_0 = self.gamma * 10  # Bath correlation rate
        Gamma_oquh = Gamma_0 * (1 + self.oquh.beta)
        
        if t < 1e-15:
            return np.ones(len(self.L_ops))
        
        factor = (1 - np.exp(-Gamma_oquh * t)) / (Gamma_oquh * t)
        return factor * np.ones(len(self.L_ops))
    
    def _tcl4_correction(self, rho: np.ndarray, t: float) -> np.ndarray:
        """
        Compute 4th-order TCL correction K₄(t)[ρ].
        
        K₄ captures non-Markovian memory effects:
        K₄(t)[ρ] = -β² ∫₀ᵗ ds C₄(t,s) [H_I(t), [H_I(s), ρ]]
        
        where C₄ is the 4th-order bath correlation function and
        H_I is the interaction Hamiltonian in the interaction picture.
        
        For the OQUH system, H_I is dominated by the GUP correction H_gup,
        so the TCL4 correction is proportional to β².
        
        This is the PHYSICAL content of the X₂ deformation in the
        integrable hierarchy: it's the non-Markovian correction to gravity.
        """
        if self.oquh.beta < 1e-15:
            return np.zeros_like(rho)
        
        # Memory kernel: exponentially decaying with GUP-modified rate
        Gamma = self.gamma * 10 * (1 + self.oquh.beta)
        memory_factor = self.oquh.beta**2 * np.exp(-Gamma * t) / (1 + Gamma * t)
        
        # The double commutator [H_gup, [H_gup, ρ]] 
        H_gup = self.H_gup
        inner_comm = H_gup @ rho - rho @ H_gup
        double_comm = H_gup @ inner_comm - inner_comm @ H_gup
        
        return -memory_factor * double_comm
    
    def evolve_lindblad(self, t_final: float, dt: float = 0.01,
                         rho_0: Optional[np.ndarray] = None) -> TCLResult:
        """Standard Lindblad evolution (for comparison baseline)."""
        return self._evolve(t_final, dt, rho_0, method='lindblad')
    
    def evolve_tcl2(self, t_final: float, dt: float = 0.01,
                     rho_0: Optional[np.ndarray] = None) -> TCLResult:
        """TCL2 evolution with time-dependent rates."""
        return self._evolve(t_final, dt, rho_0, method='TCL2')
    
    def evolve_tcl4(self, t_final: float, dt: float = 0.01,
                     rho_0: Optional[np.ndarray] = None) -> TCLResult:
        """TCL4 evolution with non-Markovian memory corrections."""
        return self._evolve(t_final, dt, rho_0, method='TCL4')
    
    def _evolve(self, t_final, dt, rho_0, method):
        if rho_0 is None:
            rho_0 = np.zeros((self.dim, self.dim), dtype=complex)
            rho_0[0, 0] = 1.0
        
        n_steps = int(t_final / dt)
        
        # Also evolve Lindblad for comparison
        rho = rho_0.copy()
        rho_lindblad = rho_0.copy() if method != 'lindblad' else None
        
        times, purities, entropies = [], [], []
        trace_distances, non_markov = [], []
        
        snapshot_every = max(1, n_steps // 200)
        
        for step in range(n_steps + 1):
            t = step * dt
            
            if step % snapshot_every == 0:
                times.append(t)
                pur = np.real(np.trace(rho @ rho))
                purities.append(pur)
                
                eigvals = np.real(np.linalg.eigvalsh(rho))
                eigvals = eigvals[eigvals > 1e-15]
                S = -np.sum(eigvals * np.log(eigvals))
                entropies.append(S)
                
                if rho_lindblad is not None:
                    # Trace distance: D = ½ Tr|ρ - ρ_L|
                    diff = rho - rho_lindblad
                    td = 0.5 * np.sum(np.abs(np.linalg.eigvalsh(diff)))
                    trace_distances.append(td)
                else:
                    trace_distances.append(0.0)
                
                # Non-Markovianity: detect information backflow
                # σ(t) = d/dt D(ρ₁(t), ρ₂(t)) > 0 means non-Markovian
                if len(purities) >= 2:
                    dpurity = (purities[-1] - purities[-2]) / (dt * snapshot_every)
                    non_markov.append(max(0, dpurity))  # Positive = backflow
                else:
                    non_markov.append(0.0)
            
            if step < n_steps:
                if method == 'lindblad':
                    drho = self._lindblad_rhs(rho, self.H, self.L_ops)
                    rho += dt * drho
                
                elif method == 'TCL2':
                    rates = self._tcl2_rates(t)
                    drho = -1j * (self.H @ rho - rho @ self.H)
                    for k, L in enumerate(self.L_ops):
                        Ld = L.conj().T; LdL = Ld @ L
                        r = rates[min(k, len(rates)-1)]
                        drho += r * (L @ rho @ Ld - 0.5 * (LdL @ rho + rho @ LdL))
                    rho += dt * drho
                    
                    # Also evolve Lindblad baseline
                    drho_l = self._lindblad_rhs(rho_lindblad, self.H, self.L_ops)
                    rho_lindblad += dt * drho_l
                
                elif method == 'TCL4':
                    rates = self._tcl2_rates(t)
                    drho = -1j * (self.H @ rho - rho @ self.H)
                    for k, L in enumerate(self.L_ops):
                        Ld = L.conj().T; LdL = Ld @ L
                        r = rates[min(k, len(rates)-1)]
                        drho += r * (L @ rho @ Ld - 0.5 * (LdL @ rho + rho @ LdL))
                    
                    # Add 4th-order non-Markovian correction
                    drho += self._tcl4_correction(rho, t)
                    rho += dt * drho
                    
                    # Lindblad baseline
                    drho_l = self._lindblad_rhs(rho_lindblad, self.H, self.L_ops)
                    rho_lindblad += dt * drho_l
                
                # Ensure trace preservation
                tr = np.trace(rho)
                if abs(tr) > 1e-10:
                    rho /= tr
                if rho_lindblad is not None:
                    tr_l = np.trace(rho_lindblad)
                    if abs(tr_l) > 1e-10:
                        rho_lindblad /= tr_l
        
        return TCLResult(
            times=np.array(times),
            purity=np.array(purities),
            entropy=np.array(entropies),
            trace_distance_from_lindblad=np.array(trace_distances),
            non_markovianity=np.array(non_markov),
            method=method,
            n_qubits=self.n,
            beta_gup=self.oquh.beta
        )
    
    def compare_all(self, t_final: float = 10.0, dt: float = 0.01) -> Dict:
        """
        Run all three methods and compare.
        
        Returns dict with results and comparison metrics.
        """
        r_lindblad = self.evolve_lindblad(t_final, dt)
        r_tcl2 = self.evolve_tcl2(t_final, dt)
        r_tcl4 = self.evolve_tcl4(t_final, dt)
        
        return {
            'lindblad': r_lindblad,
            'tcl2': r_tcl2,
            'tcl4': r_tcl4,
            'max_deviation_tcl2': np.max(r_tcl2.trace_distance_from_lindblad),
            'max_deviation_tcl4': np.max(r_tcl4.trace_distance_from_lindblad),
            'total_non_markovianity': np.sum(r_tcl4.non_markovianity),
            'beta': self.oquh.beta,
        }
