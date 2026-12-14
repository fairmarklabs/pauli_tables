"""Tests for the text reader. Run from the repository root:  python -I -m unittest discover -s tests"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np                                   # noqa: E402
import pauli_tables as pt                            # noqa: E402

TEXT = """# a small Hamiltonian
0.5 [X0 Z3 Y7] +
-0.25 [Z1] +
(0.1+0j) [] +
1e-3 [x2 X5]

+0.75 [Y0 I4 Z3]
"""


class Reader(unittest.TestCase):
    def test_parse(self):
        q, p, a = pt.parse_pauli_text(TEXT)
        self.assertEqual(q.shape, (5, 3))
        np.testing.assert_array_equal(q[0], [0, 3, 7])
        np.testing.assert_array_equal(p[0], [1, 3, 2])
        np.testing.assert_array_equal(p[2], [0, 0, 0])            # identity
        np.testing.assert_array_equal(q[4][:2], [0, 3])            # I4 dropped
        np.testing.assert_array_equal(p[4][:2], [2, 3])
        np.testing.assert_allclose(a, [0.5, -0.25, 0.1, 1e-3, 0.75])
        self.assertEqual(a.dtype, np.float64)
        # Y0 Z3 vs X0 Z3 Y7: differ on qubit 0 only -> anticommute; Z1 commutes with all
        self.assertEqual(pt.anticommuting_pair_count(q, p), 1)
        self.assertAlmostEqual(pt.first_order_trotter_bound(q, p, a), 2 * 0.5 * 0.75)

    def test_complex_and_signs(self):
        q, p, a = pt.parse_pauli_text("(0.5-1j) [X0]\n- 2 [Z0]\n0.5j [Y0]")
        self.assertEqual(a.dtype, np.complex128)
        np.testing.assert_allclose(a, [0.5 - 1j, -2, 0.5j])
        self.assertEqual(pt.anticommuting_pair_count(q, p), 3)

    def test_errors_report_line(self):
        with self.assertRaises(ValueError) as cm:
            pt.parse_pauli_text("0.5 [X0]\n0.3 [Q1]")
        self.assertIn("line 2", str(cm.exception))
        with self.assertRaises(ValueError) as cm:
            pt.parse_pauli_text("0.5 [X0 Z0]")
        self.assertIn("twice", str(cm.exception))
        with self.assertRaises(ValueError):
            pt.parse_pauli_text("abc [X0]")
        with self.assertRaises(ValueError):
            pt.parse_pauli_text("0.5 X0")

    def test_file_and_from_terms(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "h.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(TEXT)
            q, p, a = pt.read_pauli_file(path)
        q2, p2, a2 = pt.from_terms([(0.5, "X0 Z3 Y7"), (-0.25, [(1, "Z")]), (0.1, ""),
                                    (1e-3, [(2, 1), (5, "x")]), (0.75, "Y0 Z3")])
        np.testing.assert_array_equal(q, q2)
        np.testing.assert_array_equal(p, p2)
        np.testing.assert_allclose(a, a2)

    def test_repeated_terms_are_kept(self):
        q, p, a = pt.parse_pauli_text("1 [X0]\n1 [X0]\n1 [Z0]")
        self.assertEqual(len(a), 3)
        self.assertEqual(pt.anticommuting_pair_count(q, p), 2)

    def test_label_2_63_minus_1_kept_and_2_63_refused(self):
        top = 2 ** 63 - 1
        q, p, a = pt.from_terms([(1.0, f"X5 Z{top}"), (1.0, f"X{top}")])
        self.assertEqual(pt.anticommuting_pair_count(q, p), 1)
        with self.assertRaises(ValueError):
            pt.from_terms([(1.0, f"X{2 ** 63}")])


if __name__ == "__main__":
    unittest.main()
