"""The one-command benchmark (python -m pauli_tables.bench) at a small size: it agrees with the baseline, and it
exits non-zero when the two disagree. Needs scipy; skipped without it."""
import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pauli_tables import bench                       # noqa: E402

try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def run(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        code = bench.main(argv)
    return code, buf.getvalue()


class Arguments(unittest.TestCase):
    def test_large_sizes_need_the_flag(self):
        code, out = run(["--m", str(bench.MAX_DEFAULT_M + 1)])
        self.assertEqual(code, 2)
        self.assertIn("--large", out)

    def test_documented_large_rows_parse_without_running(self):
        # the two commands the README gives for the large rows; parse_args only reads them, nothing is computed
        self.assertEqual(bench.parse_args(["--large", "--m", "300000", "--n", "200"]),
                         dict(m=300_000, n=200, suite=None, large=True, degrees=False))
        self.assertEqual(bench.parse_args(["--large", "--m", "200000", "--n", "48"])["n"], 48)
        self.assertEqual(bench.HEADLINE_WORKLOADS[48], "W3n48")
        with self.assertRaises(ValueError):
            bench.parse_args(["--m", "300000", "--n", "200"])          # --large missing
        with self.assertRaises(ValueError):
            bench.parse_args(["--n", "100"])                            # no seeded family for n = 100
        with self.assertRaises(ValueError):
            bench.parse_args(["--n"])                                   # value missing

    def test_bad_arguments(self):
        self.assertEqual(run(["--suite", "huge"])[0], 2)
        self.assertEqual(run(["--nope"])[0], 2)
        self.assertEqual(run(["--degrees"])[0], 2)


@unittest.skipUnless(HAVE_SCIPY, "the benchmark baseline needs scipy")
class SmallBenchmark(unittest.TestCase):
    def test_agrees_and_exits_zero(self):
        code, out = run(["--m", "3000"])
        self.assertEqual(code, 0, out)
        self.assertIn("RESULT: tables", out)
        self.assertIn("(equal)", out)

    def test_exits_one_when_the_pair_counts_differ(self):
        from pauli_tables import _spgemm_baseline as sg
        orig = sg.first_order

        def wrong(*a, **k):
            cnt, s, nnz = orig(*a, **k)
            return cnt + 1, s, nnz
        sg.first_order = wrong
        try:
            code, out = run(["--m", "3000"])
        finally:
            sg.first_order = orig
        self.assertEqual(code, 1, out)
        self.assertIn("RESULT: FAIL", out)

    def test_exits_one_when_alpha_differs(self):
        from pauli_tables import _spgemm_baseline as sg
        orig = sg.first_order

        def wrong(*a, **k):
            cnt, s, nnz = orig(*a, **k)
            return cnt, s * (1 + 1e-6), nnz
        sg.first_order = wrong
        try:
            code, out = run(["--m", "3000"])
        finally:
            sg.first_order = orig
        self.assertEqual(code, 1, out)

    def test_degree_rows_agree(self):
        from pauli_tables._workloads import workload
        from pauli_tables import _spgemm_baseline as sg
        import pauli_tables as pt
        r = bench.run_case("W3n200", 2000, "degrees", pt, sg, workload)
        self.assertTrue(r["agree"], r)


if __name__ == "__main__":
    unittest.main()
