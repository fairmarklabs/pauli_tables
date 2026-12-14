"""pauli_tables: anticommutation counts, per-term anticommutation degrees and the first-order
Trotter commutator sum for long lists of low-weight Pauli strings, in time m log m for m terms
(a sort and binary searches), with numpy only.

The counting method (labeled sub-pattern tables queried by a subset zeta identity) is from
H. Cha and J. Lee, "Counting anticommuting Pauli pairs in linear time", arXiv:2605.11016 (2026).
This package adds the coefficient weights that turn the count into the Trotter commutator sum,
the per-term degrees, and exact 128-bit pattern keys for wider terms or more qubits.

Public functions:
    anticommuting_pair_count(qubits, letters)
    first_order_trotter_bound(qubits, letters, coeffs)
    anticommutation_degrees(qubits, letters, coeffs=None)
    plan(qubits, letters)                 -> how an input will be processed (key width, memory)
    max_distinct_qubits(weight, key_bits) -> the supported range
    parse_pauli_text(text), read_pauli_file(path), from_terms(terms)  -> build the input arrays
"""
from .core import (anticommutation_degrees, anticommuting_pair_count, first_order_trotter_bound,
                   plan, max_distinct_qubits, MAX_WEIGHT)
from .reader import parse_pauli_text, read_pauli_file, from_terms

__version__ = "0.1.0"
__all__ = ["anticommutation_degrees", "anticommuting_pair_count", "first_order_trotter_bound",
           "plan", "max_distinct_qubits", "MAX_WEIGHT", "parse_pauli_text", "read_pauli_file",
           "from_terms", "__version__"]
