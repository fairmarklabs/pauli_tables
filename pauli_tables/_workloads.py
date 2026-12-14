"""Benchmark instances, generated from fixed seeds (the same instances as in the README tables).
Layout: q int32 (m, k) padded -1, p int8 (m, k) 1=X 2=Y 3=Z 0=pad, a float64 (m,).
  W1      2-D Heisenberg (XX, YY, ZZ on every edge of an L x L lattice), n = L^2, m = 6 L (L-1)
  W2      all-to-all XX, YY, ZZ on n qubits, m = 3 n (n-1) / 2
  W3n200  random 4-local terms (weight 1..4) on n = 200 qubits
  W3n48   random 4-local terms on n = 48 qubits
  W6n1000 random 6-local terms (weight 1..6) on n = 1000 qubits (needs 128-bit keys)
"""
import numpy as np


def gen_random_klocal(m, n, k, rng, wmin=1):
    w = rng.integers(wmin, k + 1, m)
    qs = np.argsort(rng.random((m, n)), axis=1)[:, :k].astype(np.int32) if m * n <= 20_000_000 else \
        _distinct_rows(m, n, k, rng)
    qs.sort(axis=1)
    p = rng.integers(1, 4, (m, k)).astype(np.int8)
    keep = np.arange(k)[None, :] < w[:, None]
    perm = np.argsort(rng.random((m, k)), axis=1)
    qs = np.take_along_axis(qs, perm, 1)
    qs = np.where(keep, qs, np.iinfo(np.int32).max)
    o = np.argsort(qs, axis=1)
    qs = np.take_along_axis(qs, o, 1)
    p = np.take_along_axis(p, o, 1)
    p = np.where(qs == np.iinfo(np.int32).max, 0, p).astype(np.int8)
    qs = np.where(qs == np.iinfo(np.int32).max, -1, qs).astype(np.int32)
    a = rng.normal(size=m)
    return qs, p, a


def _distinct_rows(m, n, k, rng):
    out = rng.integers(0, n, (m, k)).astype(np.int32)
    while True:
        s = np.sort(out, axis=1)
        bad = np.any(s[:, 1:] == s[:, :-1], axis=1)
        if not bad.any():
            return out
        out[bad] = rng.integers(0, n, (int(bad.sum()), k))


def _pairs_xyz(e, rng):
    E = len(e)
    q = np.repeat(e.astype(np.int32), 3, axis=0)
    p = np.tile(np.array([[1, 1], [2, 2], [3, 3]], np.int8), (E, 1))
    a = rng.normal(size=3 * E)
    return q, p, a


def gen_heisenberg_2d(L, rng):
    idx = np.arange(L * L).reshape(L, L)
    e = np.concatenate([np.stack([idx[:, :-1].ravel(), idx[:, 1:].ravel()], 1),
                        np.stack([idx[:-1, :].ravel(), idx[1:, :].ravel()], 1)])
    return _pairs_xyz(e, rng)


def gen_all_to_all(n, rng):
    i, j = np.triu_indices(n, 1)
    return _pairs_xyz(np.stack([i, j], 1), rng)


def workload(W, size):
    """Returns q, p, a, n. size = L (W1), n (W2) or m (W3*, W6n1000)."""
    if W == "W6n1000":
        rng = np.random.default_rng(99 + size)
        q, p, a = gen_random_klocal(size, 1000, 6, rng)
        return q, p, a, 1000
    rng = np.random.default_rng(1234 + size)
    if W == "W1":
        q, p, a = gen_heisenberg_2d(size, rng)
        return q, p, a, size * size
    if W == "W2":
        q, p, a = gen_all_to_all(size, rng)
        return q, p, a, size
    if W == "W3n48":
        q, p, a = gen_random_klocal(size, 48, 4, rng)
        return q, p, a, 48
    if W == "W3n200":
        q, p, a = gen_random_klocal(size, 200, 4, rng)
        return q, p, a, 200
    raise ValueError(f"unknown workload {W}")
