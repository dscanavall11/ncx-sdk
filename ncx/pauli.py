"""
ncx.pauli — Pauli Algebra Engine
=================================

Implements efficient Pauli string algebra for n-qubit systems.
The key insight: operations in the Pauli basis have O(1) structure
per string, compared to O(2^n) for matrix representation.

Multiplication rules (Pauli group):
  I·I=I  I·X=X  I·Y=Y  I·Z=Z
  X·X=I  X·Y=iZ X·Z=-iY
  Y·X=-iZ Y·Y=I  Y·Z=iX
  Z·X=iY  Z·Y=-iX Z·Z=I
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass

# Pauli matrices (2x2)
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = [I2, X, Y, Z]
PAULI_LABELS = ['I', 'X', 'Y', 'Z']

# Multiplication table: pauli[a] @ pauli[b] = phase[a,b] * pauli[prod[a,b]]
# Encoding: I=0, X=1, Y=2, Z=3
PROD_TABLE = np.array([
    [0, 1, 2, 3],  # I·{I,X,Y,Z}
    [1, 0, 3, 2],  # X·{I,X,Y,Z}
    [2, 3, 0, 1],  # Y·{I,X,Y,Z}
    [3, 2, 1, 0],  # Z·{I,X,Y,Z}
], dtype=np.int8)

PHASE_TABLE = np.array([
    [1,  1,  1,  1 ],  # I·{I,X,Y,Z}
    [1,  1,  1j, -1j],  # X·{I,X,Y,Z}
    [1, -1j, 1,  1j ],  # Y·{I,X,Y,Z}
    [1,  1j, -1j, 1 ],  # Z·{I,X,Y,Z}
], dtype=complex)


@dataclass
class PauliOperator:
    """
    Represents a weighted sum of Pauli strings:
      O = sum_k coeff[k] * (sigma_{i0} ⊗ sigma_{i1} ⊗ ... ⊗ sigma_{in-1})
    
    Each Pauli string is stored as a tuple of indices (0=I, 1=X, 2=Y, 3=Z).
    This is exponentially more compact than matrix representation.
    
    Memory: O(n_terms × n_qubits) vs O(4^n) for full matrix.
    """
    n_qubits: int
    strings: List[Tuple[int, ...]]  # Each is (i0, i1, ..., i_{n-1})
    coeffs: np.ndarray  # Complex coefficients
    
    @classmethod
    def identity(cls, n: int) -> 'PauliOperator':
        """Create the identity operator."""
        return cls(n, [(0,)*n], np.array([1.0+0j]))
    
    @classmethod
    def single_qubit(cls, n: int, qubit: int, pauli: int) -> 'PauliOperator':
        """Create a single Pauli on one qubit (others = I)."""
        s = [0]*n
        s[qubit] = pauli
        return cls(n, [tuple(s)], np.array([1.0+0j]))
    
    @classmethod
    def from_string(cls, label: str) -> 'PauliOperator':
        """Create from string like 'XYZII'."""
        mapping = {'I': 0, 'X': 1, 'Y': 2, 'Z': 3}
        indices = tuple(mapping[c] for c in label.upper())
        return cls(len(indices), [indices], np.array([1.0+0j]))
    
    def __repr__(self):
        terms = []
        for s, c in zip(self.strings, self.coeffs):
            label = ''.join(PAULI_LABELS[i] for i in s)
            if abs(c.imag) < 1e-10:
                terms.append(f"{c.real:+.4f}·{label}")
            else:
                terms.append(f"({c:.4f})·{label}")
        return ' '.join(terms[:5]) + (f' ... ({len(self.strings)} terms)' if len(self.strings) > 5 else '')
    
    @property
    def n_terms(self) -> int:
        return len(self.strings)
    
    def __mul__(self, other: 'PauliOperator') -> 'PauliOperator':
        """Multiply two Pauli operators using algebraic rules. O(n_terms1 × n_terms2 × n_qubits)."""
        assert self.n_qubits == other.n_qubits
        n = self.n_qubits
        
        new_strings = []
        new_coeffs = []
        
        for s1, c1 in zip(self.strings, self.coeffs):
            for s2, c2 in zip(other.strings, other.coeffs):
                # Multiply string by string using Pauli multiplication rules
                result_string = []
                phase = c1 * c2
                for q in range(n):
                    a, b = s1[q], s2[q]
                    result_string.append(PROD_TABLE[a, b])
                    phase *= PHASE_TABLE[a, b]
                
                new_strings.append(tuple(result_string))
                new_coeffs.append(phase)
        
        result = PauliOperator(n, new_strings, np.array(new_coeffs))
        result.simplify()
        return result
    
    def __add__(self, other: 'PauliOperator') -> 'PauliOperator':
        """Add two Pauli operators."""
        assert self.n_qubits == other.n_qubits
        result = PauliOperator(
            self.n_qubits,
            self.strings + other.strings,
            np.concatenate([self.coeffs, other.coeffs])
        )
        result.simplify()
        return result
    
    def __rmul__(self, scalar) -> 'PauliOperator':
        """Scalar multiplication."""
        return PauliOperator(self.n_qubits, list(self.strings), self.coeffs * scalar)
    
    def simplify(self):
        """Combine like terms and remove zeros."""
        term_dict: Dict[Tuple[int,...], complex] = {}
        for s, c in zip(self.strings, self.coeffs):
            if s in term_dict:
                term_dict[s] += c
            else:
                term_dict[s] = c
        
        # Remove near-zero terms
        self.strings = []
        coeffs = []
        for s, c in term_dict.items():
            if abs(c) > 1e-14:
                self.strings.append(s)
                coeffs.append(c)
        self.coeffs = np.array(coeffs) if coeffs else np.array([], dtype=complex)
    
    def trace(self) -> complex:
        """Compute Tr[O]. Only the identity string contributes: Tr[sigma_a] = 2^n * delta_{a,0}."""
        dim = 2**self.n_qubits
        identity = (0,) * self.n_qubits
        for s, c in zip(self.strings, self.coeffs):
            if s == identity:
                return c * dim
        return 0.0 + 0j
    
    def commutator(self, other: 'PauliOperator') -> 'PauliOperator':
        """Compute [self, other] = self*other - other*self."""
        return self * other + (-1.0) * (other * self)
    
    def to_matrix(self) -> np.ndarray:
        """Convert to dense matrix (for verification only — expensive!)."""
        from functools import reduce
        dim = 2**self.n_qubits
        result = np.zeros((dim, dim), dtype=complex)
        for s, c in zip(self.strings, self.coeffs):
            mat = reduce(np.kron, [PAULIS[i] for i in s])
            result += c * mat
        return result


class PauliAlgebra:
    """
    Engine for efficient Pauli algebra computations on n qubits.
    
    Key operations:
    - Multiply Pauli strings in O(n) per pair (not O(4^n))
    - Compute commutators algebraically
    - Build sparse Liouvillians for Lindblad evolution
    - Decompose arbitrary operators into Pauli basis
    """
    
    def __init__(self, n_qubits: int):
        self.n = n_qubits
        self.dim = 2**n_qubits
        self.n_paulis = 4**n_qubits
    
    def ising_hamiltonian(self, J: float = 0.25, h: float = 0.5) -> PauliOperator:
        """
        Create transverse-field Ising Hamiltonian:
        H = J * sum_{i} Z_i Z_{i+1} + h * sum_{i} Z_i
        """
        strings = []
        coeffs = []
        
        # ZZ interactions
        for q in range(self.n - 1):
            s = [0]*self.n
            s[q] = 3  # Z
            s[q+1] = 3  # Z
            strings.append(tuple(s))
            coeffs.append(J)
        
        # Z field
        for q in range(self.n):
            s = [0]*self.n
            s[q] = 3  # Z
            strings.append(tuple(s))
            coeffs.append(h)
        
        return PauliOperator(self.n, strings, np.array(coeffs))
    
    def decompose(self, matrix: np.ndarray) -> PauliOperator:
        """
        Decompose a 2^n × 2^n matrix into Pauli basis.
        O = (1/2^n) * sum_a Tr[sigma_a · O] * sigma_a
        """
        from functools import reduce
        
        strings = []
        coeffs = []
        
        for idx in range(self.n_paulis):
            # Convert linear index to Pauli string
            s = []
            tmp = idx
            for _ in range(self.n):
                s.append(tmp % 4)
                tmp //= 4
            s = tuple(reversed(s))
            
            # Compute coefficient: c_a = Tr[sigma_a · matrix] / 2^n
            pauli_mat = reduce(np.kron, [PAULIS[i] for i in s])
            c = np.trace(pauli_mat @ matrix) / self.dim
            
            if abs(c) > 1e-14:
                strings.append(s)
                coeffs.append(c)
        
        return PauliOperator(self.n, strings, np.array(coeffs))
    
    def build_sparse_liouvillian(self, H: PauliOperator, 
                                  L_ops: List[PauliOperator]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build the Liouvillian superoperator in Pauli basis as sparse (COO format).
        
        L[a,b] = Tr[sigma_a · L(sigma_b)] / 2^n
        where L(rho) = -i[H,rho] + sum_k (L_k rho L_k† - ½{L_k†L_k, rho})
        
        Returns: (rows, cols, vals) for sparse matrix construction.
        """
        from functools import reduce
        
        # Precompute Pauli matrices
        pauli_mats = []
        pauli_strings = []
        for idx in range(self.n_paulis):
            s = []
            tmp = idx
            for _ in range(self.n):
                s.append(tmp % 4)
                tmp //= 4
            s = tuple(reversed(s))
            pauli_strings.append(s)
            pauli_mats.append(reduce(np.kron, [PAULIS[i] for i in s]))
        
        H_mat = H.to_matrix()
        L_mats = [L.to_matrix() for L in L_ops]
        
        rows, cols, vals = [], [], []
        
        for b in range(self.n_paulis):
            pb = pauli_mats[b]
            
            # Coherent part: -i[H, sigma_b]
            result = -1j * (H_mat @ pb - pb @ H_mat)
            
            # Dissipative part
            for L_mat in L_mats:
                Ld = L_mat.conj().T
                LdL = Ld @ L_mat
                result += L_mat @ pb @ Ld - 0.5 * (LdL @ pb + pb @ LdL)
            
            # Project onto Pauli basis
            for a in range(self.n_paulis):
                v = np.trace(pauli_mats[a] @ result) / self.dim
                if abs(v) > 1e-14:
                    rows.append(a)
                    cols.append(b)
                    vals.append(v)
        
        return np.array(rows), np.array(cols), np.array(vals)
