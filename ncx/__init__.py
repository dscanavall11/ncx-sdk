"""
NCX SDK — Non-Commutative Accelerated Computing
================================================

Classical computing with non-commutative algebra that captures
quantum speedups without quantum hardware.

Based on the theoretical framework:
  "The Implicit Axiom" (Canaval, 2026)
  OQUH-2026 Framework

Core modules:
  ncx.stabilizer  — Clifford circuit simulation via stabilizer tableaux
  ncx.pauli       — Pauli algebra engine for sparse Liouvillian evolution
  ncx.lindblad    — Open quantum system evolution (Lindblad equation)
  ncx.optimizer   — QAOA-style optimization on NCX backend

Author: David Stiven Canaval
License: Apache 2.0
"""

__version__ = "0.1.0"
__author__ = "David Stiven Canaval"

from ncx.pauli import PauliAlgebra, PauliOperator
from ncx.lindblad import LindbladSolver
from ncx.stabilizer import StabilizerState, CliffordCircuit
from ncx.optimizer import NCXOptimizer
from ncx.tcl import TCLSolver, OQUHHamiltonian
