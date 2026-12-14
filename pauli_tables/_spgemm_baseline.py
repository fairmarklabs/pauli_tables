"""The benchmark baseline: exact first-order sum and per-term degrees by sparse matrix products (scipy SpGEMM).

Used only by pauli_tables.bench; needs scipy. It was written as a deliberately strong same-runtime competitor to
the table method: the fastest exact scipy formulation that was found for these sums.

Idea: with L = [X | Z] and R = [Z | X] (sparse 0/1 matrices, m x 2n), C = L R^T counts, for each
pair (i, j), the positions where the two strings carry different non-identity letters; the pair
anticommutes iff C_ij is odd. Rows in blocks of B = 1000 against pre-split column chunks of 32,768,
only chunks with j > i. Cost grows with the number of pairs that share a qubit.
"""
import numpy as np
import scipy.sparse as sp


def sparse_LR(q, p, n):
    """Build L = [X|Z] (CSR, m x 2n) and R^T = [Z|X]^T (CSR, 2n x m). Untimed in the benchmark."""
    m, k = q.shape
    v = p > 0
    rows = np.nonzero(v)[0]
    qq = q[v].astype(np.int64)
    l = p[v]
    xm = (l == 1) | (l == 2)
    zm = (l == 2) | (l == 3)
    Lr = np.concatenate([rows[xm], rows[zm]])
    Lc = np.concatenate([qq[xm], n + qq[zm]])
    Rr = np.concatenate([rows[zm], rows[xm]])
    Rc = np.concatenate([qq[zm], n + qq[xm]])
    L = sp.csr_matrix((np.ones(Lr.size, np.int32), (Lr, Lc)), shape=(m, 2 * n))
    RT = sp.csc_matrix((np.ones(Rr.size, np.int32), (Rc, Rr)), shape=(2 * n, m)).tocsr()
    return L, RT


def first_order(L, RT, w, B=1000, CC=32768):
    """Returns (pair count, sum over anticommuting i<j of 2 w_i w_j, candidate nonzeros)."""
    m = L.shape[0]
    s = 0.0
    cnt = 0
    nnz = 0
    RTc = RT.tocsc()
    chunks = [(j0, RTc[:, j0:min(m, j0 + CC)].tocsr()) for j0 in range(0, m, CC)]
    for i0 in range(0, m, B):
        i1 = min(m, i0 + B)
        Lb = L[i0:i1]
        for j0, R in chunks:
            if j0 + R.shape[1] <= i0 + 1:
                continue
            C = Lb @ R
            rr = np.repeat(np.arange(i0, i1), np.diff(C.indptr))
            cj = C.indices + j0
            odd = ((C.data & 1) == 1) & (cj > rr)
            cnt += int(odd.sum())
            s += float(np.dot(w[rr[odd]], w[cj[odd]]))
            nnz += C.nnz
    return cnt, 2.0 * s, nnz


def degrees(L, RT, w, B=1000, CC=32768):
    """Per-term count and weighted anticommutation degrees, same blocking as first_order."""
    m = L.shape[0]
    RTc = RT.tocsc()
    chunks = [(j0, RTc[:, j0:min(m, j0 + CC)].tocsr()) for j0 in range(0, m, CC)]
    dc = np.zeros(m, np.int64)
    dw = np.zeros(m)
    for i0 in range(0, m, B):
        i1 = min(m, i0 + B)
        Lb = L[i0:i1]
        nb = i1 - i0
        for j0, R in chunks:
            if j0 + R.shape[1] <= i0 + 1:
                continue
            C = Lb @ R
            nc = R.shape[1]
            rl = np.repeat(np.arange(nb), np.diff(C.indptr))
            cl = C.indices
            odd = ((C.data & 1) == 1) & (cl + j0 > rl + i0)
            r1 = rl[odd]
            c1 = cl[odd]
            dc[i0:i1] += np.bincount(r1, minlength=nb)
            dc[j0:j0 + nc] += np.bincount(c1, minlength=nc)
            dw[i0:i1] += np.bincount(r1, w[j0 + c1], nb)
            dw[j0:j0 + nc] += np.bincount(c1, w[i0 + r1], nc)
    return dc, dw
