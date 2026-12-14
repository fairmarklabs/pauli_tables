"""Reproduce the README's headline number: pattern tables (this package) against a tuned scipy sparse
matrix product baseline (SpGEMM, pauli_tables/_spgemm_baseline.py). Needs scipy (pip install scipy).

    python -m pauli_tables.bench                   # the headline row: m = 100,000 random 4-local terms, n = 200
    python -m pauli_tables.bench --m 20000         # the same instance family at another size (m <= 100,000)
    python -m pauli_tables.bench --large --m 300000 --n 200   # a larger row, one at a time (README, large rows)
    python -m pauli_tables.bench --large --m 200000 --n 48    # random 4-local terms on 48 qubits
    python -m pauli_tables.bench --suite quick     # the three quick rows of the README table, about 1 minute
    python -m pauli_tables.bench --suite full      # all seven rows, about 6 minutes (includes m = 3e5 rows)
    python -m pauli_tables.bench --suite full --degrees   # adds per-term degrees at m = 3e5

Sizes above m = 100,000 for the headline row need --large: the baseline's memory and time grow with the number of
overlapping pairs (close to m^2 here). The --suite rows are the fixed instances of the README table.

Exit code: 0 when both methods give the same exact pair count (and, for degree rows, the same count degrees) and
the same alpha or weighted degrees up to a relative difference of 1e-9 on every row; 1 when they disagree;
2 for bad arguments or when scipy is missing.

Both sides get the same instance in the same layout and run in the same process, one after the other.
Timed region, tables: input checks + table build + all queries (one package call). Timed region, SpGEMM: all
sparse products and the reduction; building the sparse matrices is NOT timed (this favours the baseline).
Timing rule, the same for both sides: median of up to 5 runs, stopping once the runs so far took more than
15 s. The exact checks (pair counts) are computed outside the timed region. Nothing is written to disk.
"""
import platform
import sys
import time

import numpy as np

DEFAULT_M = 100_000        # headline row: random 4-local terms (weight 1-4) on N_QUBITS qubits
N_QUBITS = 200
MAX_DEFAULT_M = 100_000    # larger headline sizes only with --large
HEADLINE_WORKLOADS = {200: "W3n200", 48: "W3n48"}   # --n: random 4-local terms on 200 or 48 qubits (fixed seeds)
REL_TOL = 1e-9             # allowed relative difference of the float results (observed: 1e-16 to 2e-15)

# (label, workload, size, what, earlier measurement for this exact instance; see README, "Measured speed")
CASES = [
    ("random 4-local, n=200", "W3n200", 100_000, "bound", "17-22x"),
    ("all-to-all 2-local, n=400", "W2", 400, "bound", "45-58x"),
    ("2-D Heisenberg 300x300", "W1", 300, "bound", "0.83x (tables lose)"),
    ("random 6-local, n=1000", "W6n1000", 100_000, "bound", "0.81x, one run (tables lose)"),
    ("random 4-local, n=200", "W3n200", 300_000, "bound", "71x, one run"),
    ("random 4-local, n=48", "W3n48", 200_000, "bound", "196x, one run"),
    ("random 4-local, n=200", "W3n200", 100_000, "degrees", "not measured separately"),
]
QUICK = [0, 1, 2]
DEG3E5 = ("random 4-local, n=200", "W3n200", 300_000, "degrees", "about 42x")


def timed(f, reps=5, budget_s=15.0):
    """Same rule for both sides: repeat up to `reps` times, stop once the runs so far took more than
    `budget_s` seconds in total. Returns (last result, median seconds, list of run seconds)."""
    ts = []
    out = None
    for _ in range(reps):
        t = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t)
        if sum(ts) > budget_s:
            break
    return out, float(np.median(ts)), ts


def run_case(W, size, what, pt, sg, workload):
    q, p, a, n = workload(W, size)
    m = len(a)
    w = np.abs(a)
    pl = pt.plan(q, p)
    L, RT = sg.sparse_LR(q, p, n)                       # untimed
    r = dict(m=m, n=n, k=pl["weight"], key_bits=pl["key_bits"])
    if what == "bound":
        vt, tt, rt = timed(lambda: pt.first_order_trotter_bound(q, p, a))
        (cnt_s, vs, _), ts, rs = timed(lambda: sg.first_order(L, RT, w))
        cnt_t = pt.anticommuting_pair_count(q, p)       # untimed exact check
        rel = abs(vt - vs) / max(abs(vs), 1e-300)
        exact_ok = cnt_t == cnt_s
        r.update(alpha_tables=vt, alpha_spgemm=vs, pairs_tables=cnt_t, pairs_spgemm=cnt_s)
    else:
        (dc, dw), tt, rt = timed(lambda: (pt.anticommutation_degrees(q, p), pt.anticommutation_degrees(q, p, a)))
        (sc, sw), ts, rs = timed(lambda: sg.degrees(L, RT, w))
        exact_ok = bool(np.array_equal(dc, sc))
        rel = float(np.max(np.abs(dw - sw), initial=0.0) / max(float(np.max(np.abs(sw), initial=0.0)), 1e-300))
        r.update(pairs_tables=int(dc.sum()) // 2, pairs_spgemm=int(sc.sum()) // 2)
    r.update(tables_s=tt, spgemm_s=ts, tables_runs=rt, spgemm_runs=rs, rel=rel,
             agree=bool(exact_ok and rel <= REL_TOL))
    return r


def _peak_mb():
    try:                                   # optional: psutil is not required
        import psutil
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None) or getattr(mi, "peak_pagefile", None)
        return peak / 2 ** 20 if peak else None
    except ImportError:
        return None


def _runs(ts):
    return ", ".join(f"{t:.3f}" for t in ts)


def _headline(m, n, pt, sg, workload):
    print(f"instance: random 4-local Pauli terms (weight 1-4), m = {m} terms, n = {n} qubits, fixed seed")
    print("computing: exact first-order Trotter commutator sum alpha and the anticommuting pair count")
    r = run_case(HEADLINE_WORKLOADS[n], m, "bound", pt, sg, workload)
    print(f"tables  : {r['tables_s']:.3f} s median of {len(r['tables_runs'])} runs [{_runs(r['tables_runs'])}]")
    print(f"baseline: {r['spgemm_s']:.3f} s median of {len(r['spgemm_runs'])} runs [{_runs(r['spgemm_runs'])}] "
          "(scipy sparse products; building the matrices not timed)")
    print(f"pairs   : tables {r['pairs_tables']}, baseline {r['pairs_spgemm']} "
          f"({'equal' if r['pairs_tables'] == r['pairs_spgemm'] else 'DIFFERENT'})")
    print(f"alpha   : tables {r['alpha_tables']!r}, baseline {r['alpha_spgemm']!r} (relative difference {r['rel']:.1e})")
    return [r]


def _suite(cases, pt, sg, workload):
    hdr = f"{'instance':28} {'what':8} {'m':>9} {'k':>2} {'key':>4} {'tables s':>9} {'SpGEMM s':>9} " \
          f"{'ratio':>8} {'rel diff':>8} {'exact':>5}  earlier measurement"
    print(hdr)
    print("-" * len(hdr))
    out = []
    for label, W, size, what, conf in cases:
        r = run_case(W, size, what, pt, sg, workload)
        ratio = r["spgemm_s"] / r["tables_s"]
        print(f"{label:28} {what:8} {r['m']:>9} {r['k']:>2} {r['key_bits']:>4} {r['tables_s']:>9.3f} "
              f"{r['spgemm_s']:>9.2f} {ratio:>7.2f}x {r['rel']:>8.1e} {'yes' if r['agree'] else 'NO':>5}  {conf}",
              flush=True)
        out.append(r)
    return out


def parse_args(argv):
    """Returns dict(m, n, suite, large, degrees). Raises ValueError with the message to print."""
    m, n, suite, large, degrees = DEFAULT_M, N_QUBITS, None, False, False
    i = 0
    try:
        while i < len(argv):
            a = argv[i]
            if a == "--m":
                m = int(argv[i + 1])
                i += 1
            elif a == "--n":
                n = int(argv[i + 1])
                i += 1
            elif a == "--suite":
                suite = argv[i + 1]
                i += 1
                if suite not in ("quick", "full"):
                    raise ValueError("--suite takes quick or full")
            elif a == "--large":
                large = True
            elif a == "--degrees":
                degrees = True
            else:
                raise ValueError(f"unknown argument {a!r}")
            i += 1
    except IndexError:
        raise ValueError(f"{argv[-1]} needs a value") from None
    if m < 2:
        raise ValueError("--m must be at least 2")
    if n not in HEADLINE_WORKLOADS:
        raise ValueError(f"--n takes {' or '.join(str(x) for x in HEADLINE_WORKLOADS)} (the seeded instance families)")
    if m > MAX_DEFAULT_M and not large:
        raise ValueError(f"m = {m} is above {MAX_DEFAULT_M}; the baseline's memory and time grow with the number of "
                         "overlapping pairs. Add --large to run it anyway")
    if degrees and suite is None:
        raise ValueError("--degrees adds a row to --suite quick or --suite full")
    return dict(m=m, n=n, suite=suite, large=large, degrees=degrees)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "-h" in argv or "--help" in argv:
        print(__doc__)
        return 0
    try:
        args = parse_args(argv)
    except ValueError as e:
        print(f"error: {e}. See python -m pauli_tables.bench --help", file=sys.stderr)
        return 2
    m, n, suite, degrees = args["m"], args["n"], args["suite"], args["degrees"]
    try:
        import scipy
        from . import _spgemm_baseline as sg
    except ImportError:
        print("error: the benchmark baseline needs scipy (pip install scipy); the package itself does not",
              file=sys.stderr)
        return 2
    import pauli_tables as pt
    from ._workloads import workload

    print(f"pauli_tables {pt.__version__}: pattern tables vs scipy SpGEMM baseline. Python {platform.python_version()}, "
          f"numpy {np.__version__}, scipy {scipy.__version__}, {platform.system()} {platform.machine()}")
    t0 = time.perf_counter()
    if suite is None:
        rows = _headline(m, n, pt, sg, workload)
    else:
        cases = list(CASES) if suite == "full" else [CASES[j] for j in QUICK]
        if degrees:
            cases.append(DEG3E5)
        rows = _suite(cases, pt, sg, workload)
    peak = _peak_mb()
    print(f"total wall time {time.perf_counter() - t0:.0f} s"
          + (f"; peak memory of this process {peak:.0f} MB" if peak else ""))
    bad = [r for r in rows if not r["agree"]]
    if bad:
        print(f"RESULT: FAIL, the two methods disagree on {len(bad)} of {len(rows)} rows "
              f"(exact counts must be equal, float results within {REL_TOL:g})")
        return 1
    if suite is None:
        r = rows[0]
        print(f"RESULT: tables {r['spgemm_s'] / r['tables_s']:.1f}x faster than the baseline "
              f"(median baseline s / median tables s); exact pair counts equal, alpha within {REL_TOL:g}")
    else:
        print(f"RESULT: all {len(rows)} rows agree; ratio = SpGEMM s / tables s (above 1: tables faster)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
