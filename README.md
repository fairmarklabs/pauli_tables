# pauli_tables

pauli_tables computes, exactly, the first-order Trotter commutator sum, the number of anticommuting pairs and the
per-term anticommutation degrees of a long list of low-weight Pauli strings, in time m log m for m terms, with
numpy only.

**20.3x to 24.4x faster than a tuned scipy sparse-matrix-product baseline, with the same exact result.** On
m = 100,000 random 4-local Pauli terms (weight 1 to 4) on 200 qubits, thirteen separate runs gave these ratios of
median times (baseline / tables) for the commutator sum; every run gave the same pair count on both sides,
103,022,377, and the same sum to a relative difference of 3.4e-16. Over the thirteen runs the tables took
0.206 to 0.418 s and the baseline 4.67 to 8.76 s; absolute times move with the load on the machine, the ratio
much less. Conditions: one Windows laptop, Python 3.13, numpy 2.5, scipy 1.18, single-threaded, same process and
same input layout for both sides; building the baseline's sparse matrices is not timed. The gain depends on how
much the terms overlap: on 2-local lattice models there is none (see "Where it does not help").

Larger rows under the same conditions (in each run the tables are timed 5 times, the baseline once): m = 300,000
terms on 200 qubits, 49.5x in one run (tables 1.122 s, baseline 55.54 s); m = 200,000 terms on 48 qubits, 194.3x
and 181.8x in two runs (tables 0.562 s and 0.445 s, baseline 109.29 s and 80.85 s); exact pair counts equal on
both sides in every run. Reproduce them with
`python -m pauli_tables.bench --large --m 300000 --n 200` (about 1 minute) and
`python -m pauli_tables.bench --large --m 200000 --n 48` (about 2 minutes).

    python -m pauli_tables.bench     # about 20 s, about 355 MB here; prints both times; exits 1 if the results differ

Install (scipy is needed only for the benchmark):

    pip install git+https://github.com/fairmarklabs/pauli_tables
    pip install scipy

## What it computes

Take a qubit Hamiltonian H = sum_i c_i P_i, where each P_i is a Pauli string on at most k qubits (its weight).
The package returns three things, exactly:

1. **The number of anticommuting pairs** i < j. A count of 0 proves that all terms commute.
2. **The first-order Trotter commutator sum**
   alpha = sum over i < j of ||[c_i P_i, c_j P_j]|| = sum over anticommuting pairs of 2 |c_i| |c_j|.
   With the standard first-order bound, one Trotter step of length t has error at most (t^2 / 2) * alpha.
   So r steps for total time t need r >= t^2 * alpha / (2 * eps) for error eps.
3. **Per-term anticommutation degrees**: for each term, how many terms anticommute with it, or the sum of
   |c_j| over those terms.

## Why anyone needs it

The plain way to get these numbers looks at every pair of terms that share a qubit. When terms overlap a lot
(many terms on few qubits), that is close to m^2 / 2 pair tests. At m = 10^5 to 10^6 terms this takes seconds
to tens of minutes even with a good sparse matrix kernel. Earlier measurements of the baseline below gave 6.5 s at
m = 10^5 and 73 s at m = 3 x 10^5 (random 4-local terms on 200 qubits), and about 14 and 49 minutes at m = 10^6
(200 and 48 qubits; times scaled up from a sample of the work). The table method here does at most 3^k - 1
lookups per term, whatever the overlap.

It is not a gain everywhere. On 2-local lattice models each term meets only a small, fixed number of others,
and the plain method is just as fast (see "Where it does not help").

## Method (about ten lines)

Two Pauli strings anticommute exactly when the number of shared qubits where their letters differ is odd.

- Build a table: for every term j and every non-empty subset of its (qubit, letter) pairs, add |c_j|
  (or 1 for counts) under that sub-pattern. That is 2^w - 1 entries per term of weight w.
- For a term i, the parity of "differing positions" with every other term follows from the identity
  [d is odd] = -(1/2) * sum over non-empty subsets B of the d differing positions of (-2)^|B|.
- Summed over all terms j, this becomes a signed sum of table values over the subsets B of term i's support,
  with each position in B given one of the two other letters: 3^w - 1 lookups for term i.
- The result is the degree of term i (count or weighted). Half the sum of count degrees is the pair count.
  The sum of |c_i| times the weighted degree of term i is alpha.
- Lookups are a sort and binary searches, hence m log m; the paper's hashed version is linear in expectation.

Credit: the sub-pattern table and the subset zeta identity for counting anticommuting pairs are from
H. Cha and J. Lee, "Counting anticommuting Pauli pairs in linear time", arXiv:2605.11016 (2026).

What this package adds to that idea:

- **Weights.** Table entries carry |c_j|, which turns the pair count into the Trotter commutator sum alpha,
  exactly (the identity is linear in the table values). NOTE.md gives the derivation.
- **Per-term degrees**, in count and weighted form.
- **Wide keys.** Each sub-pattern is stored under an exact integer key (no hashing). 64-bit keys are used
  when they fit; otherwise the package switches to exact two-word (128-bit) keys, and renumbers sparse qubit
  labels when that is what makes a key fit.
- Input checks with clear errors, a text reader, tests and a benchmark.

## Install and test

Python 3.10 or newer with numpy is all the package needs; the benchmark also needs scipy. Every figure in this
README is from Python 3.13, numpy 2.5 and scipy 1.18 on one Windows laptop. The tests and the benchmark command
were also run in two Linux containers (Python 3.12 with numpy 2.5 and scipy 1.18; Python 3.11 with numpy 2.4 and
scipy 1.17): all tests passed and the command ended with equal pair counts. Nothing was run on macOS. The workflow
in `.github/workflows/ci.yml` is set up to run the tests on Linux, macOS and Windows with Python 3.10 to 3.13; it
has never run.

    pip install git+https://github.com/fairmarklabs/pauli_tables

From a clone of the repository, the tests (the benchmark tests are skipped when scipy is missing):

    python -I -m unittest discover -s tests      # 39 tests, 13 to 36 s on the laptop above

## Usage

Input format, the only one: `qubits` and `letters` are integer arrays of shape (m, k). Row i lists the qubits of
term i and its letters, 1 = X, 2 = Y, 3 = Z, 0 = padding. `coeffs` has shape (m,), real or complex (only
|c| is used). Rows need not be sorted. A qubit may appear only once per row. A row of padding is the identity.

```python
import numpy as np
import pauli_tables as pt

text = """0.5 [X0 Z3 Y7] +
-0.25 [Z1] +
0.75 [Y0 Z3] +
0.1 [X1 X3]"""
q, p, a = pt.parse_pauli_text(text)                 # or pt.read_pauli_file("h.txt")

print(pt.anticommuting_pair_count(q, p))            # 4
print(pt.first_order_trotter_bound(q, p, a))        # 1.05 (up to float rounding)
print(pt.anticommutation_degrees(q, p))             # [2 1 2 3]
print(pt.anticommutation_degrees(q, p, a))          # [0.85 0.1 0.6 1.5]
print(pt.plan(q, p))                                # key width, table size, memory estimate

# the same input built directly as arrays
q = np.array([[0, 3, 7], [1, -1, -1], [0, 3, -1], [1, 3, -1]])
p = np.array([[1, 3, 2], [3, 0, 0], [2, 3, 0], [1, 1, 0]])
print(pt.first_order_trotter_bound(q, p, [0.5, -0.25, 0.75, 0.1]))   # 1.05 (up to float rounding)
```

The reader takes one term per line: a coefficient (`0.5`, `-1e-3`, `(0.5+0j)`, `0.5-1j`), then a bracket of
tokens like `X0 Z3 Y7`. `[]` is the identity, `I` tokens are skipped, a leading or trailing `+` is ignored,
`#` starts a comment. Repeated strings are kept as separate terms (merge them yourself if you want
|c_1 + c_2| instead of |c_1| + |c_2|).

## Limits (stated plainly)

- **Weight.** Terms of weight 1 to 8 are accepted. Weight 9 or more raises ValueError. Cost per term is
  3^k - 1 lookups (80 at k = 4, 728 at k = 6), so k = 6 is already slower than the baseline (below).
- **Qubits.** What matters is the number of distinct qubit labels in use. Labels themselves can be any
  integer from 0 to 2^63 - 1; a label of 2^63 or more raises ValueError. `pt.max_distinct_qubits(k, key_bits)`
  gives the limit:

  | weight k | 64-bit keys | 128-bit keys (automatic fallback) |
  |---|---|---|
  | 1 | 2^62 | 2^62 |
  | 2 | 2^30 | 2^62 |
  | 3 | 2^19 | 2^30 |
  | 4 | 2^14 | 2^30 |
  | 5 | 2^10 | 2^19 |
  | 6 | 2^8 | 2^19 |
  | 7 | 2^7 | 2^14 |
  | 8 | 2^6 | 2^14 |

  Above the 128-bit limit (for example k = 5 or 6 with more than 2^19 = 524,288 distinct qubits) the package
  raises ValueError with the limit in the message. 128-bit keys are 1.5 to 1.9 times slower than 64-bit keys.
- **Memory.** The table has sum over terms of (2^w - 1) entries, at most m (2^k - 1). Measured peak: about
  73 bytes per entry (k = 4, 64-bit) and 78 bytes per entry (k = 6, 128-bit). `pt.plan()` gives an
  estimate. By default the functions refuse (MemoryError) when the estimate is above 4,000 MB; pass
  `max_memory_mb=None` to turn that off. Example: m = 10^6 terms of weight exactly 6 is 6.3e7 entries,
  about 5 GB.
- **Rounding.** Counts are exact integers. Weighted results (weighted degrees and alpha) come from a signed
  sum of table values, so they carry float rounding: about 1e-15 to 1e-14 in the tests, relative to the
  largest partial sums, not always relative to the answer.
- **Rounding fails at an extreme weight ratio.** Large weights on commuting terms can swamp small weights on
  anticommuting terms. Example: XX and ZZ on qubits 0 and 1 with weight W, plus Y on qubit 0
  with weight 1. For W = 1e4, 1e8 and 1e12 the results are exact. At W = 1e16, alpha is off by 50% (2e16
  instead of 4e16) and two weighted degrees read 0 instead of 1. A chemistry-like mix (large commuting Z and
  ZZ weights, small 4-local X and Y weights) stayed at 1e-16 to 1e-15 up to a weight ratio of 1e14. Ratios between
  1e14 and 1e16 were not tested. At a largest-to-smallest weight ratio near 1e16 or above, do not trust the
  weighted results. Counts are not affected.
- No witness pair is returned. To find one, take a term with non-zero degree and test it against all others.

## Measured speed

The baseline is a scipy sparse matrix product (SpGEMM): with L = [X | Z] and R = [Z | X] as sparse 0/1
matrices, entry (i, j) of L R^T counts the differing positions of terms i and j. Rows go in blocks of 1,000
against column chunks of 32,768, upper triangle only. It was written as a deliberately strong same-runtime
competitor to the table method, and ships as `pauli_tables/_spgemm_baseline.py`.
Both sides: same instance, same layout, same process, single-threaded numpy/scipy, Python 3.13 on one Windows
laptop shared with other jobs. Building the sparse matrices is not timed (this favours the baseline). Both
sides return the same value (relative difference 1e-16 to 2e-15).

### Measured for this release

`python -m pauli_tables.bench` with the arguments shown, on the laptop above (Python 3.13.15, numpy 2.5.3,
scipy 1.18.1; other load on the machine was not controlled and changed between runs). Each run times the tables
5 times and the baseline 1 to 4 times (the timing rule below) and reports medians:

| instance | terms m | arguments | runs | tables s | baseline s | tables faster by |
|---|---|---|---|---|---|---|
| random 4-local terms (weight 1-4), n = 200 qubits | 1e5 | (none) | 13 | 0.206 to 0.418 | 4.67 to 8.76 | 20.3x to 24.4x |
| random 4-local terms, n = 200 qubits | 3e5 | `--large --m 300000 --n 200` | 1 | 1.122 | 55.54 | 49.5x |
| random 4-local terms, n = 48 qubits | 2e5 | `--large --m 200000 --n 48` | 1 | 0.562 | 109.29 | 194.3x |

Peak memory of the benchmark process: about 355 MB for the first row, 215 MB and 201 MB for the other two.

One run of `python -m pauli_tables.bench --suite quick` on the same day printed 21.5x for this row, 41.4x for
all-to-all XX, YY, ZZ on 400 qubits (m = 2.4e5) and 1.26x for the 2-D Heisenberg model 300 x 300 (m = 5.4e5);
all three rows gave equal exact results.

These figures differ from the earlier ones below: the earlier measurement of the same row gave 17-22x with the
baseline at 6.5 s; the earlier runs of the shipped benchmark gave 23-40x with the baseline at 9.1 s and the
tables at 0.31 s. Here the baseline took 4.67 to 8.76 s and the tables 0.206 to 0.418 s, and the ratio stayed
between 20.3x and 24.4x. For the larger rows: 49.5x here against 71x in one earlier run and 50-56x in the earlier
benchmark runs (baseline 55.54 s here, 73-74 s earlier); 194.3x here against 196x in one earlier run and 159-187x
in the earlier benchmark runs.

### Earlier measurements (carried over, not re-measured for this release)

Earlier measurements on the same laptop (full, unsampled runs unless marked):

| instance | terms m | tables faster by |
|---|---|---|
| random 4-local terms (weight 1-4), n = 200 qubits | 3e5 | 71x (one run) |
| random 4-local terms, n = 48 qubits | 2e5 | 196x (one run) |
| all-to-all XX, YY, ZZ, n = 400 qubits | 2.4e5 | 45-58x |
| random 4-local terms, n = 200 qubits | 1e5 | 17-22x |
| random 4-local terms, n = 200, baseline time scaled up from a sample of its row blocks | 1e6 | about 185x |
| per-term degrees (count and weighted), random 4-local, n = 200 | 3e5 | about 42x |

The gain grows with m on these instances, because the baseline's work grows with the number of overlapping
pairs (close to m^2 for the random terms, about m^1.5 for all-to-all) and the table method's work grows with m.

The shipped benchmark, run from a copy of the package in an empty directory on the same laptop (about half
of its CPU busy with other jobs), printed (the same seven rows as `--suite full`, 340 s):

| instance | m | tables s | SpGEMM s | ratio | earlier measurement |
|---|---|---|---|---|---|
| random 4-local, n = 200 | 1e5 | 0.31 | 9.1 | 30x | 17-22x |
| all-to-all 2-local, n = 400 | 2.4e5 | 0.29 | 12.3 | 42x | 45-58x |
| 2-D Heisenberg 300 x 300 | 5.4e5 | 0.71 | 0.95 | 1.3x | 0.83x |
| random 6-local, n = 1000 (128-bit keys) | 1e5 | 4.8 | 3.9 | 0.81x (tables lose) | 0.81x (one run) |
| random 4-local, n = 200 | 3e5 | 1.32 | 74 | 56x | 71x (one run) |
| random 4-local, n = 48 | 2e5 | 0.77 | 133 | 174x | 196x (one run) |
| degrees, random 4-local, n = 200 | 1e5 | 0.76 | 12.8 | 17x | not measured separately |
| degrees, random 4-local, n = 200 (`--degrees`) | 3e5 | 2.6 | 104 | 40x | about 42x |

Over five runs of that suite the ratios moved: 30-40x, 24-42x, 1.18-1.34x, 0.77-0.81x, 50-56x,
159-187x, 14-17x for the first seven rows, in order. Peak memory of the benchmark process: 356 MB.
A second series of runs of this benchmark from an empty folder printed, in the same order: 23-32x, 36-46x,
1.2-1.4x, 0.77x, 52x, 175x, 20x, and 43x for the degrees at m = 3e5. Load on the machine moved the same row
by up to about 40% between runs.
Rows that printed outside the earlier measurements:
- random 4-local, n = 200, m = 1e5: above them (23-40x against 17-22x), because the baseline ran slower on the
  loaded machine (9.1 s against 6.5 s earlier);
- all-to-all, n = 400: below them (24-46x against 45-58x);
- random 4-local, n = 200, m = 3e5: below the one earlier run (50-56x against 71x);
- random 4-local, n = 48, m = 2e5: below the one earlier run (159-187x against 196x);
- 2-D Heisenberg: 1.2-1.4x here against 0.83x earlier. Either way, about even.
Treat the first table of this section as the claim, and this one as what a loaded laptop prints.

## Where it does not help

- **2-local lattices.** 2-D Heisenberg model, 300 x 300 lattice (90,000 qubits, 5.4e5 terms): no gain.
  An earlier measurement gave 0.83x (the baseline was faster); the shipped benchmark printed 1.2-1.4x earlier
  and 1.26x for this release. Each XX, YY or ZZ edge term shares a qubit with 20 other terms and anticommutes
  with 12 of them, a small fixed number, so the plain method already does little work per term.
- **Few overlaps.** Random 4-local terms on 16,000 qubits, m = 1e6: only 2.9x.
- **Weight 6.** Random 6-local terms on 1,000 qubits, m = 1e5: the tables lose (0.81x in an earlier
  measurement, 0.77-0.81x in the shipped benchmark). 728 lookups per term cost more than the pair work at this
  overlap.
- **Second-order Trotter bounds** are not in the package. An experimental table version was only 2.6-2.9x
  faster than a triangle-counting sparse baseline, and it still needed every anticommuting pair. **Updating
  the sum after moving terms between layers** is not in the package either. Experimental results against a
  layer-restricted index: 2-5x faster at m = 1e6, a tie at m = 1e5 (0.9-1.3x), and slower at m = 2e4 (0.7-0.8x).
  Neither earned a public interface.
- Speed was measured on one machine, in Python only. A compiled pair loop or a GPU kernel was not tried.

## Related work

- The counting method is from arXiv:2605.11016 (credited above). We found no public code for that paper and no
  public implementation of its table method, weighted or unweighted (searched December 2026).
- OpenFermion's `error_bound` in `circuits/trotter/trotter_error.py` loops over all pairs of terms.
- NWQLib's `error_budget.py` (PNNL) computes weighted first- and second-order Trotter bounds over anticommuting
  pairs; its `pair_rows` docstring states p(p-1)/2 pair tests and O(p^2 w) work.

These are exact and quadratic in the number of terms. This package gives the same first-order sum without testing
pairs, and its gain depends on how much the terms overlap (see "Where it does not help").

## Reproduce

    python -I -m unittest discover -s tests            # correctness: brute-force pair loop, k = 1 to 8
    python -m pauli_tables.bench                       # the headline row, about 20 s here
    python -m pauli_tables.bench --large --m 300000 --n 200   # larger row, about 1 minute
    python -m pauli_tables.bench --large --m 200000 --n 48    # larger row, about 2 minutes
    python -m pauli_tables.bench --suite quick         # 3 rows, about 1 minute
    python -m pauli_tables.bench --suite full          # 7 rows, about 6 minutes
    python -m pauli_tables.bench --suite quick --degrees   # quick rows + per-term degrees at m = 3e5, about 3 minutes

Every form exits with code 1 if the two methods disagree (exact pair counts must be equal, float results within
a relative 1e-9) and 2 if scipy is missing. The headline row refuses sizes above m = 100,000 unless `--large` is
given: the baseline's memory and time grow with the number of overlapping pairs.

Timing rule (same for both sides): median of up to 5 runs, stopping once the runs took more than 15 s in
total. Peak memory of the benchmark process was 356 MB earlier (whole suite) and about 355 MB for the default
command in this release.

All instances come from fixed seeds (`pauli_tables/_workloads.py`). Nothing is downloaded or written to disk.

Files: `pauli_tables/` (the package; `bench.py`, `_spgemm_baseline.py` and `_workloads.py` are the benchmark and
are not imported by `import pauli_tables`), `tests/`, `NOTE.md` (derivation of the weighted sum), `LICENSE`.

License: Apache-2.0 (see LICENSE).
