"""The counts and limits README.md states are recomputed here from the package, so a number that went stale fails
a test. (Timings cannot be guarded this way; they are measurements.) numpy only; scipy is not needed."""
import inspect
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np                                   # noqa: E402
import pauli_tables as pt                            # noqa: E402
from pauli_tables import bench                       # noqa: E402
from pauli_tables._workloads import workload, gen_heisenberg_2d, gen_all_to_all   # noqa: E402

with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as _f:
    TEXT = re.sub(r"\s+", " ", _f.read())            # one line: sentences may wrap anywhere


def num(s):
    return int(s.replace(",", ""))


def find(pattern):
    m = re.search(pattern, TEXT)
    assert m is not None, f"README no longer contains {pattern!r}"
    return m.groups()


def two_sig(x):
    return float(f"{x:.1e}")


class ReadmeCounts(unittest.TestCase):
    def test_number_of_tests(self):
        n, = find(r"# (\d+) tests, ")
        here = os.path.join(ROOT, "tests")
        suite = unittest.TestLoader().discover(here, top_level_dir=here)
        self.assertEqual(int(n), suite.countTestCases())

    def test_weight_limits(self):
        lo, hi, nine = find(r"Terms of weight (\d+) to (\d+) are accepted\. Weight (\d+) or more raises ValueError")
        self.assertEqual((int(lo), int(hi), int(nine)), (1, pt.MAX_WEIGHT, pt.MAX_WEIGHT + 1))
        k4, k6 = find(r"\((\d+) at k = 4, (\d+) at k = 6\)")
        self.assertEqual((int(k4), int(k6)), (3 ** 4 - 1, 3 ** 6 - 1))
        q = np.arange(8).reshape(2, 4)
        self.assertEqual(pt.plan(q, np.ones((2, 4), np.int8))["lookups_per_term_max"], int(k4))

    def test_distinct_qubit_table(self):
        rows = re.findall(r"\| (\d) \| 2\^(\d+) \| 2\^(\d+) \|", TEXT)
        self.assertEqual([int(r[0]) for r in rows], list(range(1, pt.MAX_WEIGHT + 1)))
        for k, e64, e128 in rows:
            with self.subTest(k=k):
                self.assertEqual(pt.max_distinct_qubits(int(k), 64), 2 ** int(e64))
                self.assertEqual(pt.max_distinct_qubits(int(k), 128), 2 ** int(e128))
        v, = find(r"more than 2\^19 = ([\d,]+) distinct qubits")
        self.assertEqual(num(v), 2 ** 19)
        self.assertEqual(pt.max_distinct_qubits(5, 128), 2 ** 19)
        self.assertEqual(pt.max_distinct_qubits(6, 128), 2 ** 19)

    def test_memory_default_and_example(self):
        mb, = find(r"refuse \(MemoryError\) when the estimate is above ([\d,]+) MB")
        for f in (pt.anticommutation_degrees, pt.anticommuting_pair_count, pt.first_order_trotter_bound):
            self.assertEqual(inspect.signature(f).parameters["max_memory_mb"].default, num(mb))
        entries, = find(r"m = 10\^6 terms of weight exactly 6 is ([\d.e]+) entries")
        self.assertEqual(float(entries), 10 ** 6 * (2 ** 6 - 1))
        q = np.arange(600).reshape(100, 6)                   # 100 terms of weight exactly 6
        self.assertEqual(pt.plan(q, np.ones((100, 6), np.int8))["table_entries"], 100 * (2 ** 6 - 1))

    def test_heisenberg_and_all_to_all_sizes(self):
        a, b, nq, m = find(r"(\d+) x (\d+) lattice \(([\d,]+) qubits, ([\d.e]+) terms\)")
        L = int(a)
        self.assertEqual(int(b), L)
        self.assertEqual(num(nq), L * L)
        self.assertEqual(float(m), two_sig(6 * L * (L - 1)))
        q, p, c = gen_heisenberg_2d(7, np.random.default_rng(0))
        self.assertEqual(len(c), 6 * 7 * 6)                  # m = 6 L (L-1), as the workload file says
        n, m2 = find(r"all-to-all XX, YY, ZZ on (\d+) qubits \(m = ([\d.e]+)\)")
        self.assertEqual(float(m2), two_sig(3 * int(n) * (int(n) - 1) / 2))
        q, p, c = gen_all_to_all(10, np.random.default_rng(0))
        self.assertEqual(len(c), 3 * 10 * 9 // 2)

    def test_heisenberg_edge_term_neighbours(self):
        share, anti = find(r"shares a qubit with (\d+) other terms and anticommutes with (\d+) of them")
        q, p, c = gen_heisenberg_2d(7, np.random.default_rng(0))
        deg = pt.anticommutation_degrees(q, p)
        sets = [set(r.tolist()) for r in q]
        for i in range(len(c)):
            touching = sum(1 for j in range(len(c)) if j != i and sets[i] & sets[j])
            interior = all(1 <= x // 7 <= 5 and 1 <= x % 7 <= 5 for x in sets[i])
            if interior:
                self.assertEqual(touching, int(share))
                self.assertEqual(int(deg[i]), int(anti))
        self.assertEqual(int(deg.max()), int(anti))

    def test_rounding_example(self):
        q = np.array([[0, 1], [0, 1], [0, -1]])
        p = np.array([[1, 1], [3, 3], [2, 0]])
        for W in (1e4, 1e8, 1e12):
            self.assertEqual(pt.first_order_trotter_bound(q, p, [W, W, 1.0]), 4 * W)
            np.testing.assert_array_equal(pt.anticommutation_degrees(q, p, [W, W, 1.0]), [1.0, 1.0, 2 * W])
        got, right = find(r"alpha is off by 50% \((\S+) instead of (\S+)\)")
        self.assertEqual(pt.first_order_trotter_bound(q, p, [1e16, 1e16, 1.0]), float(got))
        self.assertEqual(float(right), 4e16)
        d = pt.anticommutation_degrees(q, p, [1e16, 1e16, 1.0])
        self.assertEqual(int(np.sum(d[:2] == 0.0)), 2)       # "two weighted degrees read 0 instead of 1"
        self.assertEqual(pt.anticommuting_pair_count(q, p), 2)   # "Counts are not affected"

    def test_headline_instance(self):
        m, k1, k2, n = find(r"On m = ([\d,]+) random (\d)-local Pauli terms \(weight 1 to (\d)\) on (\d+) qubits")
        self.assertEqual((num(m), int(n)), (bench.DEFAULT_M, bench.N_QUBITS))
        q, p, a, nn = workload("W3n200", 1000)
        self.assertEqual((nn, q.shape[1], int((p > 0).sum(1).min())), (int(n), int(k2), 1))
        self.assertEqual(int(k1), int(k2))
        pairs, = find(r"same pair count on both sides, ([\d,]+),")
        q, p, a, nn = workload("W3n200", bench.DEFAULT_M)
        self.assertEqual(pt.anticommuting_pair_count(q, p), num(pairs))

    def test_benchmark_rules(self):
        lim, = find(r"refuses sizes above m = ([\d,]+) unless `--large`")
        self.assertEqual(num(lim), bench.MAX_DEFAULT_M)
        tol, = find(r"float results within a relative ([\d.e-]+)\)")
        self.assertEqual(float(tol), bench.REL_TOL)
        reps, budget = find(r"median of up to (\d+) runs, stopping once the runs took more than (\d+) s")
        sig = inspect.signature(bench.timed).parameters
        self.assertEqual((int(reps), float(budget)), (sig["reps"].default, sig["budget_s"].default))
        b, cc = find(r"Rows go in blocks of ([\d,]+) against column chunks of ([\d,]+)")
        with open(os.path.join(ROOT, "pauli_tables", "_spgemm_baseline.py"), encoding="utf-8") as f:
            src = f.read()
        self.assertEqual(src.count(f"B={num(b)}, CC={num(cc)}"), 2)   # first_order and degrees
        # every bench command the README shows is accepted by the parser (nothing is run)
        cmds = re.findall(r"python -m pauli_tables\.bench((?: --?[a-z]+(?: \d+| quick| full)?)*)", TEXT)
        self.assertGreaterEqual(len(cmds), 6)
        for c in cmds:
            with self.subTest(cmd=c):
                bench.parse_args(c.split())
        self.assertIn(" --large --m 300000 --n 200", cmds)
        self.assertIn(" --large --m 200000 --n 48", cmds)
        self.assertEqual(len(bench.CASES), 7)
        self.assertEqual(len(bench.QUICK), 3)


if __name__ == "__main__":
    unittest.main()
