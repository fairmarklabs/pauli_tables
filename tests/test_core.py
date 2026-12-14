"""Equality with a brute-force pair loop, plus the supported range and the error messages.
Run from the repository root:  python -I -m unittest discover -s tests"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                                   # noqa: E402
import pauli_tables as pt                            # noqa: E402


# ----------------------------------------------------------------------------- brute force
def brute(qubits, letters, coeffs):
    """Pair loop: returns (pair count, bound, count degrees, weighted degrees)."""
    m = len(coeffs)
    maps = [{int(x): int(l) for x, l in zip(qubits[i], letters[i]) if l} for i in range(m)]
    w = np.abs(np.asarray(coeffs)).astype(float)
    cnt = 0
    bound = 0.0
    dc = np.zeros(m, np.int64)
    dw = np.zeros(m)
    for i in range(m):
        for j in range(i + 1, m):
            par = 0
            for x, l in maps[i].items():
                lj = maps[j].get(x)
                if lj is not None and lj != l:
                    par ^= 1
            if par:
                cnt += 1
                bound += 2 * w[i] * w[j]
                dc[i] += 1
                dc[j] += 1
                dw[i] += w[j]
                dw[j] += w[i]
    return cnt, bound, dc, dw


def random_instance(rng, m, n, k, labels=None):
    """Random terms of weight 0..k on qubits 0..n-1 (or on the given label set), with repeated
    strings, identity terms, zero, negative and sometimes complex coefficients, unsorted rows and
    garbage qubit values under padding letters."""
    q = np.full((m, k + 1), -1, np.int64)            # one spare padding column
    p = np.zeros((m, k + 1), np.int8)
    for i in range(m):
        w = int(rng.integers(0, k + 1)) if rng.random() < 0.15 else int(rng.integers(max(1, k - 1), k + 1))
        w = min(w, n)
        qs = rng.choice(n, w, replace=False)
        q[i, :w] = qs if labels is None else labels[qs]
        p[i, :w] = rng.integers(1, 4, w)
        perm = rng.permutation(k + 1)                 # unsorted rows, padding in the middle
        q[i] = q[i, perm]
        p[i] = p[i, perm]
    pad = p == 0
    q[pad] = rng.integers(-5, 1000, pad.sum())        # ignored under letter 0
    nd = int(rng.integers(0, max(1, m // 4)))         # repeated strings
    if nd and m > 1:
        src = rng.integers(0, m, nd)
        dst = rng.integers(0, m, nd)
        q[dst] = q[src]
        p[dst] = p[src]
    a = rng.normal(size=m)
    a[rng.random(m) < 0.1] = 0.0
    if rng.random() < 0.2:
        a = a + 1j * rng.normal(size=m)
    return q, p, a


def canonical(q, p):
    """Rows sorted by qubit, padding (-1, 0) at the end: the layout that skips the internal sort."""
    big = np.iinfo(np.int64).max
    qq = np.where(p > 0, q, big)
    o = np.argsort(qq, axis=1, kind="stable")
    qq = np.take_along_axis(qq, o, 1)
    pp = np.take_along_axis(p, o, 1)
    return np.where(pp > 0, qq, -1), pp


class BruteForceEquality(unittest.TestCase):
    def check(self, q, p, a, key_bits="auto"):
        cnt, bound, dc, dw = brute(q, p, a)
        self.assertEqual(pt.anticommuting_pair_count(q, p, key_bits=key_bits), cnt)
        b = pt.first_order_trotter_bound(q, p, a, key_bits=key_bits)
        self.assertLessEqual(abs(b - bound), 1e-12 * max(1.0, bound))
        np.testing.assert_array_equal(pt.anticommutation_degrees(q, p, key_bits=key_bits), dc)
        gw = pt.anticommutation_degrees(q, p, a, key_bits=key_bits)
        self.assertLessEqual(float(np.max(np.abs(gw - dw), initial=0.0)),
                             1e-12 * max(1.0, float(np.abs(a).sum())))

    def test_random_k1_to_k6_both_key_widths(self):
        rng = np.random.default_rng(20261206)
        cases = 0
        for k in range(1, 7):
            for _ in range(25):
                m = int(rng.integers(1, 50))
                n = int(rng.integers(max(1, k), 3 * k + 3))
                q, p, a = random_instance(rng, m, n, k)
                with self.subTest(k=k, m=m, n=n):
                    self.check(q, p, a, "auto")
                    self.check(*canonical(q, p), a, "auto")      # already-sorted fast path
                    self.check(q, p, a, 128)
                    if pt.plan(q, p)["key_bits"] == 64:
                        self.check(q, p, a, 64)
                cases += 1
        self.assertEqual(cases, 150)

    def test_random_k7_k8(self):
        rng = np.random.default_rng(7)
        for k in (7, 8):
            for _ in range(4):
                q, p, a = random_instance(rng, int(rng.integers(2, 25)), 12, k)
                self.check(q, p, a)

    def test_dense_overlap_and_maximal_anticommuting_set(self):
        # X0 X1 .. style sets on 2 qubits: many anticommuting pairs
        rng = np.random.default_rng(11)
        q, p, a = random_instance(rng, 60, 2, 2)
        self.check(q, p, a)
        # {X0, Z0, Y0}: every pair anticommutes
        q = np.array([[0], [0], [0]])
        p = np.array([[1], [3], [2]])
        self.assertEqual(pt.anticommuting_pair_count(q, p), 3)
        self.assertAlmostEqual(pt.first_order_trotter_bound(q, p, [1.0, -2.0, 0.5]), 2 * (2 + 0.5 + 1.0))

    def test_identity_only_empty_and_single(self):
        q = np.full((4, 3), -1)
        p = np.zeros((4, 3), np.int8)
        self.assertEqual(pt.anticommuting_pair_count(q, p), 0)
        self.assertEqual(pt.first_order_trotter_bound(q, p, np.ones(4)), 0.0)
        e = np.zeros((0, 2), np.int64)
        self.assertEqual(pt.anticommuting_pair_count(e, e), 0)
        self.assertEqual(pt.first_order_trotter_bound(e, e, np.zeros(0)), 0.0)
        self.assertEqual(pt.anticommutation_degrees(e, e).shape, (0,))
        one = np.array([[3, 5]])
        self.assertEqual(pt.anticommuting_pair_count(one, np.array([[1, 2]])), 0)

    def test_largest_supported_index_without_renumbering(self):
        rng = np.random.default_rng(5)
        for k in range(1, 9):
            for kb in (64, 128):
                top = pt.max_distinct_qubits(k, kb)
                ne = min(top, 3 * k)
                labels = np.arange(top - ne, top, dtype=np.int64)   # the highest labels in range
                q, p, a = random_instance(rng, 30, ne, k, labels=labels)
                pl = pt.plan(q, p, key_bits=kb)
                with self.subTest(k=k, key_bits=kb, top=top):
                    if pl["weight"] == k:
                        self.assertFalse(pl["relabelled"])
                        self.assertEqual(pl["key_bits"], kb)
                    self.check(q, p, a, kb)

    def test_auto_switch_to_128_bits(self):
        # weight 6 with 300 distinct qubits: 64-bit keys hold at most 256 -> automatic 128-bit keys
        rng = np.random.default_rng(3)
        labels = np.arange(300) * 3 + 1
        q, p, a = random_instance(rng, 70, 300, 6, labels=labels)
        q[:50, :6] = labels.reshape(50, 6)                # rows 0..49 cover all 300 labels
        p[:50, :6] = rng.integers(1, 4, (50, 6))
        q[:50, 6:] = -1
        p[:50, 6:] = 0
        pl = pt.plan(q, p)
        self.assertEqual(pl["key_bits"], 128)
        self.check(q, p, a)
        with self.assertRaises(ValueError):
            pt.anticommuting_pair_count(q, p, key_bits=64)
        # 200 distinct labels spread up to 900: renumbered so the faster 64-bit keys fit
        q2, p2, a2 = random_instance(rng, 40, 200, 6, labels=labels[:200] * 3)
        pl2 = pt.plan(q2, p2)
        self.assertEqual((pl2["key_bits"], pl2["relabelled"]), (64, True))
        self.check(q2, p2, a2)

    def test_sparse_large_labels_are_renumbered(self):
        rng = np.random.default_rng(9)
        labels = (np.arange(40, dtype=np.int64) << 40) + 7     # labels near 2^45
        q, p, a = random_instance(rng, 40, 40, 4, labels=labels)
        pl = pt.plan(q, p)
        self.assertTrue(pl["relabelled"])
        self.assertEqual(pl["key_bits"], 64)
        self.check(q, p, a)

    def test_top_label_after_padding_is_kept(self):
        # Regression: label 2^63 - 1 equals the internal padding value. Placed after a padding
        # column in an unsorted row it used to be dropped (count 0 instead of 1).
        top = 2 ** 63 - 1
        q = np.array([[5, -1, top], [top, -1, -1]], np.int64)
        p = np.array([[1, 0, 3], [1, 0, 0]], np.int8)
        self.check(q, p, [1.0, 1.0])
        self.assertEqual(pt.anticommuting_pair_count(q, p), 1)
        q = np.array([[5, -1, top], [top, -1, -1], [5, -1, -1]], np.int64)
        p = np.array([[1, 0, 3], [1, 0, 0], [3, 0, 0]], np.int8)
        self.assertEqual(pt.anticommuting_pair_count(q, p), 2)
        self.assertAlmostEqual(pt.first_order_trotter_bound(q, p, [1.0, 2.0, 3.0]), 10.0)
        for kb in ("auto", 128):
            self.check(q, p, [1.0, 2.0, 3.0], kb)
        self.check(np.where(p > 0, q, 0).astype(np.uint64), p, [1.0, 2.0, 3.0])   # unsigned input

    def test_random_labels_at_top_of_int64_range(self):
        # Random unsorted rows with padding in the middle, labels drawn from the top of the int64
        # range including 2^63 - 1 itself; signed and unsigned input dtypes.
        rng = np.random.default_rng(6363)
        top = 2 ** 63 - 1
        for k in (1, 2, 3, 4, 6):
            labels = np.array([top - i for i in range(3 * k + 3)], dtype=np.int64)
            for _ in range(6):
                q, p, a = random_instance(rng, int(rng.integers(2, 40)), labels.size, k, labels=labels)
                self.check(q, p, a)
                self.check(q, p, a, 128)
                self.check(np.where(p > 0, q, 0).astype(np.uint64), p, a)

    def test_medium_instance_against_brute(self):
        rng = np.random.default_rng(42)
        q, p, a = random_instance(rng, 400, 30, 4)
        self.check(q, p, a)


class Limits(unittest.TestCase):
    def test_limit_table(self):
        self.assertEqual(pt.max_distinct_qubits(4, 64), 2 ** 14)
        self.assertEqual(pt.max_distinct_qubits(4, 128), 2 ** 30)
        self.assertEqual(pt.max_distinct_qubits(5, 128), 2 ** 19)
        self.assertEqual(pt.max_distinct_qubits(6, 128), 2 ** 19)
        self.assertEqual(pt.max_distinct_qubits(6, 64), 2 ** 8)
        self.assertEqual(pt.max_distinct_qubits(8, 128), 2 ** 14)
        with self.assertRaises(ValueError):
            pt.max_distinct_qubits(9)

    def test_k5_above_2_19_distinct_qubits_is_refused(self):
        nq = 2 ** 19 + 1
        m = -(-nq // 5)
        q = np.arange(m * 5, dtype=np.int64).reshape(m, 5)
        p = np.ones((m, 5), np.int8)
        with self.assertRaises(ValueError) as cm:
            pt.plan(q, p)
        self.assertIn(str(2 ** 19), str(cm.exception))

    def test_weight_9_refused(self):
        q = np.arange(9).reshape(1, 9)
        with self.assertRaises(ValueError):
            pt.anticommuting_pair_count(q, np.ones((1, 9), np.int8))

    def test_bad_inputs(self):
        q = np.array([[0, 1]])
        with self.assertRaises(ValueError):
            pt.anticommuting_pair_count(q, np.array([[1, 4]]))          # letter 4
        with self.assertRaises(ValueError):
            pt.anticommuting_pair_count(np.array([[0, -1]]), np.array([[1, 2]]))   # negative qubit
        with self.assertRaises(ValueError):
            pt.anticommuting_pair_count(np.array([[2, 2]]), np.array([[1, 3]]))    # repeated qubit
        with self.assertRaises(ValueError):
            pt.anticommuting_pair_count(q, np.array([[1, 2, 3]]))       # shape
        with self.assertRaises(TypeError):
            pt.anticommuting_pair_count(q.astype(float), np.array([[1, 2]]))
        with self.assertRaises(ValueError):
            pt.first_order_trotter_bound(q, np.array([[1, 2]]), [np.nan])
        with self.assertRaises(ValueError):
            pt.first_order_trotter_bound(q, np.array([[1, 2]]), [1.0, 2.0])
        with self.assertRaises(ValueError):
            pt.anticommuting_pair_count(q, np.array([[1, 2]]), key_bits=32)
        with self.assertRaises(ValueError):
            pt.anticommuting_pair_count(np.array([[0, 2 ** 63]], np.uint64), np.array([[1, 2]]))

    def test_memory_guard(self):
        rng = np.random.default_rng(1)
        q, p, a = random_instance(rng, 200, 20, 4)
        with self.assertRaises(MemoryError):
            pt.first_order_trotter_bound(q, p, a, max_memory_mb=0.001)
        self.assertGreater(pt.plan(q, p)["est_peak_mb"], 0)


if __name__ == "__main__":
    unittest.main()
