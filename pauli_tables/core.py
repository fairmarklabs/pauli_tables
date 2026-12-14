"""Pattern-table kernels: anticommutation counts, weighted degrees and the first-order Trotter
commutator bound for a list of sparse Pauli strings.

Input format (the only one; see README.md):
    qubits  : integer array, shape (m, k). Row i lists the qubits on which term i acts.
    letters : integer array, shape (m, k). 1 = X, 2 = Y, 3 = Z, 0 = padding (identity).
              Where letters[i, t] == 0 the value of qubits[i, t] is ignored.
    coeffs  : real or complex array, shape (m,). Only |coeffs| is used.
Rows need not be sorted. A qubit may appear at most once per row. A row with no letters is the
identity term. k (the number of columns) may be larger than the largest weight; extra columns
must be padding.
"""
import numpy as np

__all__ = ["anticommutation_degrees", "anticommuting_pair_count", "first_order_trotter_bound",
           "plan", "max_distinct_qubits", "MAX_WEIGHT"]

MAX_WEIGHT = 8          # largest term weight accepted (3^8 - 1 = 6560 lookups per term)
_OTHER = np.array([[0, 0], [2, 3], [1, 3], [1, 2]], dtype=np.uint64)   # the two letters that differ from l
_I64MAX = np.iinfo(np.int64).max
_CHUNK = 100_000        # terms per query chunk
# Peak bytes per table entry, rounded up from measurements of this code (73 bytes at k = 4 with 64-bit
# keys, m = 3e5; 78 bytes at k = 6 with 128-bit keys, m = 1e5; see README, "Limits").
_BYTES_PER_ENTRY = {64: 80, 128: 100}


def _nb(n):
    """Bits per (qubit << 2 | letter) code for qubit labels 0..n-1."""
    return max(1, int(n - 1).bit_length()) + 2


def max_distinct_qubits(weight, key_bits=128):
    """Largest number of distinct qubit labels supported for terms of the given weight.

    Parameters
    ----------
    weight : int
        Largest number of non-identity letters in one term (1..MAX_WEIGHT).
    key_bits : {64, 128}
        64: the fast one-word key. 128: the two-word key (the automatic fallback).

    Returns
    -------
    int
        Number of distinct qubits N such that labels 0..N-1 fit. Labels larger than this are
        accepted as long as the number of DISTINCT labels in use fits: they are renumbered.

    Examples: weight 4 -> 2**14 (64-bit) / 2**30 (128-bit); weight 5 or 6 -> 2**10 or 2**8
    (64-bit) / 2**19 (128-bit); weight 7 or 8 -> 2**7 or 2**6 (64-bit) / 2**14 (128-bit).
    """
    if not 1 <= int(weight) <= MAX_WEIGHT:
        raise ValueError(f"weight must be between 1 and {MAX_WEIGHT}, got {weight}")
    weight = int(weight)
    if key_bits == 64:
        nb = 64 // weight
    elif key_bits == 128:
        nb = 64 // -(-weight // 2)          # c = 64 // nb positions per word, need 2c >= weight
    else:
        raise ValueError("key_bits must be 64 or 128")
    return 2 ** (min(nb, 64) - 2)


def _fits(n, k, key_bits):
    return n <= max_distinct_qubits(k, key_bits)


class _Prepared:
    __slots__ = ("q", "p", "m", "k", "n", "key_bits", "relabelled", "entries", "distinct")


def _prepare(qubits, letters, key_bits="auto"):
    q = np.asarray(qubits)
    p = np.asarray(letters)
    if q.ndim != 2 or p.ndim != 2:
        raise ValueError(f"qubits and letters must be 2-D arrays of shape (m, k); got {q.shape} and {p.shape}")
    if q.shape != p.shape:
        raise ValueError(f"qubits and letters must have the same shape; got {q.shape} and {p.shape}")
    if q.size and not np.issubdtype(q.dtype, np.integer):
        raise TypeError(f"qubits must be an integer array, got dtype {q.dtype}")
    if p.size and not np.issubdtype(p.dtype, np.integer):
        raise TypeError(f"letters must be an integer array (1=X, 2=Y, 3=Z, 0=pad), got dtype {p.dtype}")
    if key_bits not in ("auto", 64, 128):
        raise ValueError("key_bits must be 'auto', 64 or 128")
    m = q.shape[0]
    P = _Prepared()
    P.m = m
    if p.size and (p.min() < 0 or p.max() > 3):
        raise ValueError("letters must be 0 (pad), 1 (X), 2 (Y) or 3 (Z)")
    valid = p > 0
    if valid.any() and q.dtype.kind == "u" and int(q[valid].max()) > _I64MAX:
        raise ValueError("qubit labels must be below 2^63")
    if valid.any() and q[valid].min() < 0:
        r = int(np.argmax((valid & (q < 0)).any(1)))
        raise ValueError(f"term {r}: negative qubit index on a non-identity letter")
    # Padding cells get the value 2^63 - 1 here, which is also a valid label. The sort below therefore
    # orders by (is padding, label), never by the value alone: a real letter on label 2^63 - 1 must stay
    # in front of every padding cell, or the cut to the first k columns would drop it.
    qq = np.where(valid, q.astype(np.int64, copy=False), _I64MAX)
    canonical = q.shape[1] < 2 or bool(np.all(valid[:, 1:] <= valid[:, :-1]) and
                                       np.all((qq[:, 1:] > qq[:, :-1]) | ~valid[:, 1:]))
    if canonical:                       # rows already sorted, padding at the end: skip the sort
        pp = p.astype(np.int8, copy=False)
    else:
        o = np.lexsort((qq, ~valid), axis=1)        # last key first: padding last, then by label
        qq = np.take_along_axis(qq, o, 1)
        pp = np.take_along_axis(p.astype(np.int8, copy=False), o, 1)
    w = valid.sum(1)
    k = int(w.max()) if m and q.shape[1] else 0
    qq = qq[:, :k]
    pp = pp[:, :k]
    if k > 1 and not canonical:
        dup = (qq[:, 1:] == qq[:, :-1]) & (pp[:, 1:] > 0)
        if dup.any():
            r = int(np.argmax(dup.any(1)))
            raise ValueError(f"term {r}: qubit {int(qq[r][1:][dup[r]][0])} appears twice in one term; "
                             "multiply the letters out first (the phase does not change |coefficient|)")
    if k > MAX_WEIGHT:
        raise ValueError(f"largest term weight is {k}; supported weights are 1..{MAX_WEIGHT} "
                         f"(the method does 3^k - 1 lookups per term; already at k = 6 a sparse matrix "
                         f"product was faster in our measurements)")
    P.k = k
    P.p = pp
    P.relabelled = False
    P.entries = int(((np.int64(1) << w.astype(np.int64)) - 1).sum()) if m else 0
    if k == 0:
        P.q = qq
        P.n = 1
        P.key_bits = 64
        P.distinct = 0
        return P
    vmask = pp > 0
    n = int(qq[vmask].max()) + 1
    P.distinct = None
    # Preference: 64-bit as given, 64-bit after renumbering the labels in use to 0..N-1 (the 64-bit
    # path is 1.5-2x faster), 128-bit as given, 128-bit after renumbering.
    order = (64, 128) if key_bits == "auto" else (key_bits,)
    chosen = None
    uq = inv = None
    for kb in order:
        if _fits(n, k, kb):
            chosen, relabel = kb, False
            break
        if uq is None:
            uq, inv = np.unique(qq[vmask], return_inverse=True)
            P.distinct = int(uq.size)
        if _fits(uq.size, k, kb):
            chosen, relabel = kb, True
            break
    if chosen is None:
        lim = max_distinct_qubits(k, order[-1])
        raise ValueError(f"terms of weight {k} with {order[-1]}-bit keys support at most {lim} distinct "
                         f"qubits; this input uses {uq.size}")
    if relabel:
        qq = qq.copy()
        qq[vmask] = inv
        n = int(uq.size)
        P.relabelled = True
    qq = np.where(vmask, qq, -1)
    P.q = qq
    P.n = n
    P.key_bits = chosen
    return P


def plan(qubits, letters, key_bits="auto"):
    """Describe how the input would be processed, without building the table.

    Returns a dict with: m (terms), weight (largest term weight k), key_bits (64 or 128),
    relabelled (True when qubit labels were renumbered to fit the key), table_entries
    (sum over terms of 2^w - 1, before merging equal patterns), lookups_per_term_max (3^k - 1),
    est_peak_mb (rough peak memory of the table build). Raises ValueError for inputs outside
    the supported range, with the limit in the message.
    """
    P = _prepare(qubits, letters, key_bits)
    return dict(m=P.m, weight=P.k, key_bits=P.key_bits, relabelled=P.relabelled,
                table_entries=P.entries, lookups_per_term_max=3 ** P.k - 1,
                est_peak_mb=_est_mb(P))


def _est_mb(P):
    return round((P.entries * _BYTES_PER_ENTRY[P.key_bits] + P.m * max(P.k, 1) * 24) / 2 ** 20, 1)


def _coeffs(coeffs, m):
    a = np.asarray(coeffs)
    if a.ndim != 1 or a.shape[0] != m:
        raise ValueError(f"coeffs must have shape ({m},), got {a.shape}")
    if a.size and not (np.issubdtype(a.dtype, np.number)):
        raise TypeError(f"coeffs must be numeric, got dtype {a.dtype}")
    w = np.abs(a).astype(np.float64)
    if not np.all(np.isfinite(w)):
        raise ValueError("coeffs contain NaN or infinity")
    return w


def _check_memory(P, max_memory_mb):
    if max_memory_mb is not None:
        est = _est_mb(P)
        if est > max_memory_mb:
            raise MemoryError(f"estimated peak {est} MB for {P.entries} table entries exceeds max_memory_mb="
                              f"{max_memory_mb}; pass a larger max_memory_mb (or None) to run anyway")


# ----------------------------------------------------------------------------- 64-bit keys
def _table64(q, p, w, nb):
    m, k = q.shape
    wt = (p > 0).sum(1)
    code = (q.clip(0).astype(np.uint64) << np.uint64(2)) | p.astype(np.uint64)
    keys, rows = [], []
    for s in range(1, 1 << k):
        slots = [t for t in range(k) if s >> t & 1]
        r = np.nonzero(wt > slots[-1])[0]
        if r.size == 0:
            continue
        key = np.zeros(r.size, np.uint64)
        for pos, t in enumerate(slots):
            key |= code[r, t] << np.uint64(nb * pos)
        keys.append(key)
        rows.append(r)
    keys = np.concatenate(keys)
    rows = np.concatenate(rows)
    U, inv = np.unique(keys, return_inverse=True)
    del keys
    vals = np.bincount(inv, minlength=U.size) if w is None else np.bincount(inv, w[rows], U.size)
    return U, vals


def _anti64(q, p, w, n):
    m, k = q.shape
    nb = _nb(n)
    U, vals = _table64(q, p, w, nb)
    out = np.zeros(m, np.int64 if w is None else np.float64)
    for c0 in range(0, m, _CHUNK):
        qq = q[c0:c0 + _CHUNK]
        pp = p[c0:c0 + _CHUNK]
        acc = np.zeros(len(qq), out.dtype)
        wt = (pp > 0).sum(1)
        qc = qq.clip(0).astype(np.uint64) << np.uint64(2)
        pl = pp.astype(np.int64)
        for s in range(1, 1 << k):
            slots = [t for t in range(k) if s >> t & 1]
            r = np.nonzero(wt > slots[-1])[0]
            if r.size == 0:
                continue
            coef = (-1) ** (len(slots) + 1) * 2 ** (len(slots) - 1)
            alts = [(qc[r, t], _OTHER[pl[r, t]]) for t in slots]
            for ch in range(1 << len(slots)):
                key = np.zeros(r.size, np.uint64)
                for pos, (qv, ot) in enumerate(alts):
                    key |= (qv | ot[:, ch >> pos & 1]) << np.uint64(nb * pos)
                pos_ = np.searchsorted(U, key)
                pos_[pos_ == U.size] = 0
                acc[r] += coef * np.where(U[pos_] == key, vals[pos_], 0)
        out[c0:c0 + _CHUNK] = acc
    return out


# ----------------------------------------------------------------------------- 128-bit keys
def _table128(q, p, w, nb, c):
    k = q.shape[1]
    wt = (p > 0).sum(1)
    code = (q.clip(0).astype(np.uint64) << np.uint64(2)) | p.astype(np.uint64)
    K0, K1, R = [], [], []
    for s in range(1, 1 << k):
        slots = [t for t in range(k) if s >> t & 1]
        r = np.nonzero(wt > slots[-1])[0]
        if r.size == 0:
            continue
        k0 = np.zeros(r.size, np.uint64)
        k1 = np.zeros(r.size, np.uint64)
        for pos, t in enumerate(slots):
            if pos < c:
                k0 |= code[r, t] << np.uint64(nb * pos)
            else:
                k1 |= code[r, t] << np.uint64(nb * (pos - c))
        K0.append(k0)
        K1.append(k1)
        R.append(r)
    K0 = np.concatenate(K0)
    K1 = np.concatenate(K1)
    R = np.concatenate(R)
    U0, r0 = np.unique(K0, return_inverse=True)
    del K0
    U1, r1 = np.unique(K1, return_inverse=True)
    del K1
    comb = r0.astype(np.int64) * U1.size + r1     # exact: |U0| * |U1| < 2^63 for any table that fits in memory
    del r0, r1
    U, inv = np.unique(comb, return_inverse=True)
    del comb
    vals = np.bincount(inv, minlength=U.size) if w is None else np.bincount(inv, w[R], U.size)
    return U0, U1, U, vals


def _rank(Ux, key):
    pos = np.searchsorted(Ux, key)
    pos[pos == Ux.size] = 0
    return pos, Ux[pos] == key


def _anti128(q, p, w, n):
    m, k = q.shape
    nb = _nb(n)
    c = 64 // nb
    U0, U1, U, vals = _table128(q, p, w, nb, c)
    out = np.zeros(m, np.int64 if w is None else np.float64)
    for c0 in range(0, m, _CHUNK):
        qq = q[c0:c0 + _CHUNK]
        pp = p[c0:c0 + _CHUNK]
        acc = np.zeros(len(qq), out.dtype)
        wt = (pp > 0).sum(1)
        qc = qq.clip(0).astype(np.uint64) << np.uint64(2)
        pl = pp.astype(np.int64)
        for s in range(1, 1 << k):
            slots = [t for t in range(k) if s >> t & 1]
            r = np.nonzero(wt > slots[-1])[0]
            if r.size == 0:
                continue
            coef = (-1) ** (len(slots) + 1) * 2 ** (len(slots) - 1)
            alts = [(qc[r, t], _OTHER[pl[r, t]]) for t in slots]
            for ch in range(1 << len(slots)):
                k0 = np.zeros(r.size, np.uint64)
                k1 = np.zeros(r.size, np.uint64)
                for pos, (qv, ot) in enumerate(alts):
                    v = qv | ot[:, ch >> pos & 1]
                    if pos < c:
                        k0 |= v << np.uint64(nb * pos)
                    else:
                        k1 |= v << np.uint64(nb * (pos - c))
                i0, h0 = _rank(U0, k0)
                i1, h1 = _rank(U1, k1)
                key = i0.astype(np.int64) * U1.size + i1
                pos_, h = _rank(U, key)
                h &= h0 & h1
                acc[r] += coef * np.where(h, vals[pos_], 0)
        out[c0:c0 + _CHUNK] = acc
    return out


def _degrees(P, w):
    if P.m == 0:
        return np.zeros(0, np.int64 if w is None else np.float64)
    if P.k == 0:
        return np.zeros(P.m, np.int64 if w is None else np.float64)
    if P.key_bits == 64:
        return _anti64(P.q, P.p, w, P.n)
    return _anti128(P.q, P.p, w, P.n)


# ----------------------------------------------------------------------------- public functions
def anticommutation_degrees(qubits, letters, coeffs=None, *, key_bits="auto", max_memory_mb=4000):
    """Per-term anticommutation degree.

    Parameters
    ----------
    qubits, letters : integer arrays of shape (m, k)
        Sparse Pauli strings in the package format (module docstring / README).
    coeffs : array of shape (m,), optional
        If None, return counts: deg[i] = number of terms j that anticommute with term i.
        If given, return weights: deg[i] = sum of |coeffs[j]| over terms j that anticommute
        with term i.
    key_bits : 'auto', 64 or 128
        'auto' uses 64-bit keys when they fit and switches to 128-bit keys otherwise.
    max_memory_mb : float or None
        Refuse (MemoryError) when the estimated peak memory of the table is larger. None = no check.

    Returns
    -------
    numpy array of shape (m,): int64 (exact) for counts, float64 for weights. Weighted degrees
    come from a signed sum, so they carry floating-point rounding (relative to the largest
    partial sums, about 1e-15 in our tests; wrong when weights differ by a factor near 1e16,
    see README, "Limits"); counts are exact integers.
    """
    P = _prepare(qubits, letters, key_bits)
    w = None if coeffs is None else _coeffs(coeffs, P.m)
    _check_memory(P, max_memory_mb)
    return _degrees(P, w)


def anticommuting_pair_count(qubits, letters, *, key_bits="auto", max_memory_mb=4000):
    """Exact number of unordered pairs i < j whose Pauli strings anticommute.

    A count of 0 certifies that all terms commute pairwise. Identity terms and repeated
    strings commute with themselves and are handled. Arguments as in anticommutation_degrees.
    Returns a Python int.
    """
    d = anticommutation_degrees(qubits, letters, None, key_bits=key_bits, max_memory_mb=max_memory_mb)
    tot = int(d.sum())
    if tot % 2:
        raise AssertionError("internal error: odd degree sum")
    return tot // 2


def first_order_trotter_bound(qubits, letters, coeffs, *, key_bits="auto", max_memory_mb=4000):
    """First-order Trotter commutator sum for H = sum_i coeffs[i] P_i.

    Returns alpha = sum over pairs i < j of || [c_i P_i, c_j P_j] || = sum over anticommuting
    pairs of 2 |c_i| |c_j| (commuting pairs contribute 0). With the standard first-order
    product-formula bound, one Trotter step of length t has error at most (t^2 / 2) * alpha
    in operator norm. Computed exactly (up to float rounding; see README, "Limits": it fails
    when weights differ by a factor near 1e16) in time m log m for bounded weight; no pair is
    enumerated. Arguments as in anticommutation_degrees.
    Returns a Python float.
    """
    P = _prepare(qubits, letters, key_bits)
    w = _coeffs(coeffs, P.m)
    _check_memory(P, max_memory_mb)
    return float(np.dot(w, _degrees(P, w)))
