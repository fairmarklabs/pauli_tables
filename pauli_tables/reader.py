"""Reader for the common text form of a qubit Hamiltonian, one term per line:

    0.5 [X0 Z3 Y7] +
    -0.25 [Z1] +
    (0.1+0j) [] +
    1e-3 [X2 X5]

Rules: a coefficient (float, or a complex number such as (0.5+0j) or 0.5-1j), then a bracket with
tokens <letter><qubit>, letter X, Y or Z (upper or lower case), qubit a non-negative integer.
Tokens 'I<q>' are ignored. An empty bracket is the identity term. A trailing or leading '+' is
ignored, so the printed form of a sum of terms reads as is. Blank lines and text after '#' are
skipped. Terms are NOT merged: a string that appears twice stays two terms.
"""
import re
import numpy as np

__all__ = ["parse_pauli_text", "read_pauli_file", "from_terms"]

_LINE = re.compile(r"^\s*\+?\s*(?P<c>[^\[\]]*?)\s*\[(?P<s>[^\]]*)\]\s*\+?\s*$")
_TOK = re.compile(r"^([XYZIxyzi])(\d+)$")
_LET = {"X": 1, "Y": 2, "Z": 3}


def _coef(text, lineno):
    t = text.replace(" ", "")
    if t in ("", "+"):
        return 1.0
    if t == "-":
        return -1.0
    if t.startswith("+"):
        t = t[1:]
    try:
        return float(t)
    except ValueError:
        pass
    try:
        z = complex(t)
    except ValueError:
        raise ValueError(f"line {lineno}: cannot read coefficient {text!r}") from None
    return z


def from_terms(terms):
    """Build the package arrays from a list of (coefficient, pauli) pairs.

    pauli is either a string like 'X0 Z3 Y7' (whitespace separated tokens) or a sequence of
    (qubit, letter) pairs with letter in 'XYZ' or 1/2/3. Returns (qubits, letters, coeffs):
    qubits int64 (m, k) padded with -1, letters int8 (m, k) padded with 0, coeffs float64
    (or complex128 when any coefficient has a non-zero imaginary part).
    """
    rows, cs = [], []
    for idx, (c, s) in enumerate(terms):
        if isinstance(s, str):
            row = []
            for tok in s.replace(",", " ").split():
                mt = _TOK.match(tok)
                if not mt:
                    raise ValueError(f"term {idx}: bad token {tok!r} (expected e.g. X0, Z13)")
                if mt.group(1).upper() != "I":
                    row.append((int(mt.group(2)), _LET[mt.group(1).upper()]))
        else:
            row = []
            for qb, l in s:
                l = _LET[l.upper()] if isinstance(l, str) else int(l)
                if l not in (0, 1, 2, 3):
                    raise ValueError(f"term {idx}: bad letter {l!r}")
                if l:
                    row.append((int(qb), l))
        seen = set()
        for qb, _ in row:
            if qb < 0:
                raise ValueError(f"term {idx}: negative qubit {qb}")
            if qb > 2 ** 63 - 1:
                raise ValueError(f"term {idx}: qubit {qb} is not below 2^63 (labels must fit in int64)")
            if qb in seen:
                raise ValueError(f"term {idx}: qubit {qb} appears twice; multiply the letters out first")
            seen.add(qb)
        rows.append(sorted(row))
        cs.append(c)
    m = len(rows)
    k = max([len(r) for r in rows] + [0])
    qubits = np.full((m, k), -1, np.int64)
    letters = np.zeros((m, k), np.int8)
    for i, r in enumerate(rows):
        for t, (qb, l) in enumerate(r):
            qubits[i, t] = qb
            letters[i, t] = l
    coeffs = np.array(cs, dtype=np.complex128) if m else np.zeros(0)
    if m and np.all(coeffs.imag == 0):
        coeffs = coeffs.real.astype(np.float64)
    return qubits, letters, coeffs


def parse_pauli_text(text):
    """Parse the text form described in the module docstring.

    Returns (qubits, letters, coeffs) in the package format (see from_terms). Raises ValueError
    with the line number on any line it cannot read.
    """
    terms = []
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line or line == "+":
            continue
        mt = _LINE.match(line)
        if not mt:
            raise ValueError(f"line {lineno}: expected '<coefficient> [<letter><qubit> ...]', got {line!r}")
        c = _coef(mt.group("c"), lineno)
        try:
            terms.append((c, mt.group("s")))
            from_terms([terms[-1]])            # validate this line now, to report its line number
        except ValueError as e:
            raise ValueError(f"line {lineno}: {e}") from None
    return from_terms(terms)


def read_pauli_file(path, encoding="utf-8"):
    """Read a text file in the form described in the module docstring; see parse_pauli_text."""
    with open(path, "r", encoding=encoding) as f:
        return parse_pauli_text(f.read())
