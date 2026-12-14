# Why the pattern tables give the weighted sum exactly

Setting. Terms P_1..P_m; term i has support S_i (|S_i| = w_i <= k) and letter l_i(x) in {X, Y, Z} on each
x in S_i. Weights v_j >= 0 (v_j = |c_j| for the Trotter sum, v_j = 1 for counts). Two strings anticommute
iff the number of qubits where both are non-identity and the letters differ is odd.

**1. Parity identity.** Let D_ij = {x in S_i ∩ S_j : l_j(x) != l_i(x)}. For any finite set D,
sum over B ⊆ D of (-2)^|B| = (1 - 2)^|D| = (-1)^|D|. Hence

    [|D| odd] = (1 - (-1)^|D|) / 2 = -(1/2) * sum over non-empty B ⊆ D of (-2)^|B|.        (1)

The empty set contributes 1 - 1 = 0 and is dropped analytically, so no large cancelling term appears.

**2. Swap the sums.** Let a_i = sum_j v_j [P_i, P_j anticommute]. By (1), and since every B ⊆ D_ij is a
subset of S_i,

    a_i = sum over non-empty B ⊆ S_i of (-1)^(|B|+1) 2^(|B|-1) * sum_j v_j [B ⊆ D_ij].                (2)

**3. The inner sum is a table lookup.** "B ⊆ D_ij" means: on every x in B, P_j has one of the two letters
other than l_i(x). This splits into 2^|B| disjoint events, one per assignment sigma on B with
sigma(x) != l_i(x):

    sum_j v_j [B ⊆ D_ij] = sum_sigma F(B, sigma),   F(A) = sum_j v_j [P_j contains the labeled pattern A].   (3)

F is the table: each term j adds v_j under each of its 2^{w_j} - 1 non-empty labeled sub-patterns.
Absent patterns read as 0. Term i needs sum_B 2^|B| = 3^{w_i} - 1 lookups.

**4. Weights pass through unchanged.** (1) holds for each pair (i, j) separately, and (2)-(3) are linear in
v. Nothing uses v_j = 1: the paper's count and the weighted sum are the same linear map applied to
different v. So a_i is exact for any real weights, up to floating-point rounding in the signed sum (2).
With v_j = 1 all arithmetic is int64 and exact.

**5. Degenerate terms.** j = i and repeated strings (P_j = P_i) give D_ij = ∅, so they contribute 0, as
equal strings commute. Identity terms have S_i = ∅ (a_i = 0, empty sum) and add nothing to F.

**6. Degrees to the Trotter sum.** For anticommuting P, Q, [cP, dQ] = 2cd PQ has norm 2|c||d|; commuting
pairs give 0. With v = |c|,

    alpha = sum_{i<j} ||[c_i P_i, c_j P_j]|| = sum_{i<j, anti} 2|c_i||c_j| = sum_i |c_i| a_i,

since the last sum counts each anticommuting unordered pair twice. With v = 1, the pair count is
(sum_i a_i) / 2.

**7. Keys are exact.** A sub-pattern lists its (qubit, letter) pairs in increasing qubit order; each pair
becomes the code (qubit << 2) | letter, never 0 since letter is in {1, 2, 3}. With qubit labels 0..N-1
(renumbered when needed; renumbering preserves which qubits are equal), codes take
nb = max(1, bits(N-1)) + 2 bits, and position t goes to bits [t nb, (t+1) nb). Distinct patterns give
distinct integers; zero padding cannot collide with a code.
- 64-bit keys: valid while k nb <= 64.
- 128-bit keys: c = floor(64 / nb) positions per word, valid while k <= 2c. Each word is replaced by its rank
  among the table's distinct words, and (r0, r1) becomes r0 |U1| + r1, an exact int64 as long as
  |U0| |U1| < 2^63 (true for any table that fits in memory). A query whose word 0 or word 1 is absent
  misses, which is correct: no stored pattern can equal it.
Lookups are binary searches in sorted distinct keys: build O(sum_i 2^{w_i} log m), query
O(sum_i 3^{w_i} log m), so O(m log m) for fixed k.

**8. Credit.** Identity (1), the sub-pattern table and the 3^w - 1 query are the counting method of Cha
and Lee, arXiv:2605.11016. Their main algorithm is online (query, then insert) with hashing, linear in
expectation; this package uses the offline variant (insert all, then query all) with sorting. This note adds steps 4
and 6 (weights, Trotter sum), per-term degrees as the output of (2), and the 128-bit keys of step 7.
Checked against a brute-force pair loop in `tests/` (k = 1 to 8; repeated and identity terms; zero,
negative and complex coefficients).
