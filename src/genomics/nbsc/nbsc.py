"""Nonbacktracking Hypergraph Spectral Clustering (NBHSC).

Implementation of Algorithm 3.1 of

    P. S. Chodrow, N. Eikmeier, J. Haddock. "Nonbacktracking Spectral Clustering of
    Nonuniform Hypergraphs." SIAM J. Math. Data Sci. (2023), arXiv:2204.13586.

for hypergraphs stored as a sparse (n_nodes x n_edges) incidence matrix. Equation and
definition numbers in comments refer to that paper.

Notation (paper -> code)
------------------------
    N, n                    nodes = rows of the incidence matrix H
    E, m                    edges = columns of H (only edges of size >= 2 are kept)
    K = {k : m_k > 0}       distinct edge sizes present, kappa = |K|
    E-> (pointed edges iQ)  nonzeros of H; pointed edge p <-> (node rows[p], edge cols[p])
    B   (Def. 2.2)          nonbacktracking operator on pointed edges
    A_k, D_k (Def. 3.2)     size-k adjacency / degree operators
    B'  (Eq. 3.2)           Ihara-Bass reduced operator on V(2K x N)
    x_bar (Eq. 3.4)         sum_k x_{2;k}, the node-level aggregate of an eigenvector

Edge weights
------------
The paper treats unweighted (multi-)hypergraphs. An integer weight w_Q is interpreted as
the multiplicity of edge Q, i.e. w_Q identical copies of Q. The Ihara-Bass derivation
treats every edge as a distinct object, so it holds verbatim for multi-hypergraphs, giving

    A_k = sum_{R in E_k} w_R (1_R 1_R^T - diag(1_R)),     D_k = diag(sum_{R in E_k} w_R 1_R).

For B, eigenvectors whose eigenvalue is not in {1, 1-k} are identical on all copies of an
edge (differences between copies only see the trivial block -(J - I) of each edge), so B
can be applied on the unique edges with the copies summed in. See `NonbacktrackingOperator`.
Pass ``weights=None`` to ignore multiplicities.

Two places where the paper text and its own proofs disagree
-----------------------------------------------------------
Both were checked numerically against the explicit B (tests/test_nbsc.py).

1.  Block layout of A and D in B' (Def. 3.2 / Eq. 3.2). The printed matrices have every
    *block row* equal to [A_2 ... A_kbar], i.e. block (k, k') = A_{k'}. The derivation of
    Lemma 3.5 (Eqs. A.19-A.23) needs block (k, k') = A_k, i.e. block row k is
    [A_k ... A_k]. The determinant in Theorem 3.3 is the same for both (transposes), but
    only the second gives the eigenvector relation of Lemma 3.5, which NBHSC relies on.
    We use the second.

2.  Definition of x_1 (Eq. 3.3). The printed x_{1;k,i} = sum_{Q in d_k i} sum_{j in Q\\i} u_jQ
    does not satisfy B'x = beta x. The proof (A.2) uses x_{1;k} = T_k W^{-1} u, i.e.
    x_{1;k,i} = sum_{Q in d_k i} ( (1/(k-1)) sum_{j in Q} u_jQ - u_iQ ). This only affects
    the unused half of the B' eigenvector, since NBHSC only uses x_2. The definition of
    x_2 (Eq. 3.3) is correct as printed.

Also, Def. 3.2 read literally gives A_k a nonzero diagonal ({i} is a subset of R). The
proof (Eq. A.1, T_k S_k) gives a zero diagonal, which is what makes Theorem 3.3 true. We
use the zero diagonal.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from sklearn.cluster import KMeans

__all__ = [
    "Hypergraph",
    "prepare_hypergraph",
    "BPrimeOperator",
    "NonbacktrackingOperator",
    "b_prime_matrix",
    "nonbacktracking_matrix",
    "real_leading_eigenpairs",
    "NBHSCResult",
    "nbhsc",
]


# --------------------------------------------------------------------------------------
# Hypergraph preprocessing
# --------------------------------------------------------------------------------------


@dataclass
class Hypergraph:
    """Binary incidence structure with edge multiplicities, restricted to edges of size >= 2."""

    H: sp.csc_array  # (n, m) binary incidence, columns sorted by nothing in particular
    w: np.ndarray  # (m,) edge multiplicities (float64)
    sizes: np.ndarray  # (m,) |Q| for each edge
    K: np.ndarray  # (kappa,) sorted distinct edge sizes present
    dropped_edges: int  # number of input edges dropped because |Q| < 2

    @property
    def n(self) -> int:
        return self.H.shape[0]

    @property
    def m(self) -> int:
        return self.H.shape[1]

    @property
    def kappa(self) -> int:
        return len(self.K)

    @property
    def n_pointed(self) -> int:
        return self.H.nnz

    def m_k(self, weighted: bool = True) -> np.ndarray:
        """Number of edges of each size in K (counting multiplicity if ``weighted``)."""
        idx = np.searchsorted(self.K, self.sizes)
        return np.bincount(idx, weights=self.w if weighted else None, minlength=self.kappa)

    def degrees(self) -> np.ndarray:
        """(kappa, n) array whose row k is the diagonal of D_k (Def. 3.2)."""
        k_of_edge = np.searchsorted(self.K, self.sizes)
        H = self.H.tocoo()
        out = np.zeros((self.kappa, self.n))
        np.add.at(out, (k_of_edge[H.col], H.row), self.w[H.col])
        return out

    def summary(self) -> str:
        return (
            f"Hypergraph(n={self.n}, m={self.m} unique edges "
            f"({self.w.sum():.0f} with multiplicity), |E->|={self.n_pointed} pointed edges, "
            f"kappa={self.kappa} sizes in [{self.K.min()}, {self.K.max()}], "
            f"dropped {self.dropped_edges} edges of size < 2)"
        )


def prepare_hypergraph(H, weights=None) -> Hypergraph:
    """Binarize an (n_nodes x n_edges) incidence matrix and drop edges of size < 2.

    Size-1 edges carry no nonbacktracking walks: a pointed edge iQ with Q = {i} has no
    successors (Q \\ i is empty), so it is identically 0 in every eigenvector of B with a
    nonzero eigenvalue. Dropping them leaves the nonzero spectrum unchanged. The paper also
    assumes K is a subset of {2, 3, ...}.

    Parameters
    ----------
    H : sparse array/matrix, shape (n, m)
        Incidence matrix. Any nonzero entry means "node i is in edge Q".
    weights : array-like of shape (m,), sparse (m,) / (1, m) / (m, 1), or None
        Edge multiplicities. None means all ones.
    """
    H = sp.csc_array(H, copy=True)
    H.sum_duplicates()
    H.eliminate_zeros()
    H.data = np.ones_like(H.data, dtype=np.float64)
    m = H.shape[1]

    if weights is None:
        w = np.ones(m)
    else:
        if sp.issparse(weights):
            weights = weights.toarray()
        w = np.asarray(weights, dtype=np.float64).ravel()
        if w.shape[0] != m:
            raise ValueError(f"weights has {w.shape[0]} entries but H has {m} edges")
        if np.any(w < 0):
            raise ValueError("weights must be nonnegative")

    sizes = np.diff(H.indptr)
    keep = (sizes >= 2) & (w > 0)
    H = H[:, keep]
    H.sort_indices()
    return Hypergraph(
        H=H,
        w=w[keep],
        sizes=sizes[keep],
        K=np.unique(sizes[keep]),
        dropped_edges=int((~keep).sum()),
    )


# --------------------------------------------------------------------------------------
# B' (Corollary 3.4, Eq. 3.2)
# --------------------------------------------------------------------------------------


class BPrimeOperator(spla.LinearOperator):
    r"""Matrix-free B' in L(2K x N), Eq. (3.2):

        B' = [ 0_{kn}               D - I_{kn}            ]
             [ (I_k - K) (x) I_n    A + (2 I_k - K) (x) I_n ]

    acting on x = (x_1, x_2), each x_h stored as kappa stacked blocks of length n
    (block order = ``hg.K``). Block (k, k') of A is A_k and of D is D_k (see module
    docstring, point 1). Since every block row of A and D is constant across k',
    A x_2 and D x_2 depend on x_2 only through y = sum_k x_{2;k}:

        (B'x)_{1;k} = D_k y - x_{2;k}
        (B'x)_{2;k} = A_k y + (2 - k) x_{2;k} + (1 - k) x_{1;k}

    and A_k y = H_k W_k H_k^T y - D_k y. One matvec costs O(nnz(H) + kappa n).
    """

    def __init__(self, hg: Hypergraph):
        self.hg = hg
        n, kappa = hg.n, hg.kappa
        self.k_col = hg.K.astype(np.float64)[:, None]  # (kappa, 1)
        self.d = hg.degrees()  # (kappa, n)
        # Block incidence Hb in L(E, K x N): row (k, i), column Q, for Q in E_k containing i.
        # Then Hb @ (w * H^T y) stacks H_k W_k H_k^T y over k.
        H = hg.H.tocoo()
        k_of_edge = np.searchsorted(hg.K, hg.sizes)
        self.Hb = sp.csr_array(
            (np.ones(H.nnz), (k_of_edge[H.col] * n + H.row, H.col)), shape=(kappa * n, hg.m)
        )
        self._HT = sp.csr_array(hg.H.T)
        super().__init__(dtype=np.float64, shape=(2 * kappa * n, 2 * kappa * n))

    def _matvec(self, x):
        x = np.asarray(x).ravel()
        kappa, n = self.hg.kappa, self.hg.n
        X = x.reshape(2, kappa, n)
        x1, x2 = X[0], X[1]
        y = x2.sum(axis=0)
        Dy = self.d * y  # (kappa, n): D_k y
        HWHty = (self.Hb @ (self.hg.w * (self._HT @ y))).reshape(kappa, n)
        out1 = Dy - x2
        out2 = (HWHty - Dy) + (2.0 - self.k_col) * x2 + (1.0 - self.k_col) * x1
        return np.concatenate([out1.ravel(), out2.ravel()])

    def x_bar(self, x: np.ndarray) -> np.ndarray:
        """Eq. (3.4): x_bar = sum_k x_{2;k} for an eigenvector x of B'."""
        kappa, n = self.hg.kappa, self.hg.n
        return np.asarray(x).reshape(2, kappa, n)[1].sum(axis=0)

    def trivial_eigenvalues(self) -> np.ndarray:
        """Eigenvalues of B' that need not be eigenvalues of B (proof of Corollary 3.4).

        B' has eigenvalue 1-k with multiplicity >= n - m_k when m_k < n, and eigenvalue 1
        with multiplicity >= kappa n - sum_k m_k (k-1), with eigenvectors that do not come
        from B through Lemma 3.5.
        """
        return np.concatenate([[1.0], 1.0 - self.hg.K])


def b_prime_matrix(hg: Hypergraph) -> sp.csr_array:
    """Explicit sparse B' (Eq. 3.2). Memory ~ kappa * sum_k nnz(A_k): small inputs only."""
    n, kappa = hg.n, hg.kappa
    d = hg.degrees()
    A_blocks, D_blocks = [], []
    for a, k in enumerate(hg.K):
        cols = hg.sizes == k
        Hk = hg.H[:, cols]
        Ak = sp.csr_array(Hk @ sp.diags_array(hg.w[cols]) @ Hk.T) - sp.diags_array(d[a])
        A_blocks.append([Ak] * kappa)  # block row k is [A_k ... A_k]
        D_blocks.append([sp.diags_array(d[a])] * kappa)
    A = sp.block_array(A_blocks, format="csr")
    D = sp.block_array(D_blocks, format="csr")
    I_n = sp.eye_array(n)
    Kmat = sp.diags_array(hg.K.astype(float))
    I_kn = sp.eye_array(kappa * n)
    Ik = sp.eye_array(kappa)
    return sp.block_array(
        [
            [None, D - I_kn],
            [sp.kron(Ik - Kmat, I_n), A + sp.kron(2 * Ik - Kmat, I_n)],
        ],
        format="csr",
    )


# --------------------------------------------------------------------------------------
# B (Definition 2.2)
# --------------------------------------------------------------------------------------


def _pointed_edge_maps(hg: Hypergraph):
    """T in L(E->, N) and C in L(E->, E) as sparse (n x P) and (m x P) indicator matrices.

    Pointed edge p corresponds to the p-th stored entry of the CSC incidence matrix:
    node rows[p] in edge cols[p].
    """
    H = hg.H
    P = H.nnz
    rows = H.indices
    cols = np.repeat(np.arange(hg.m), np.diff(H.indptr))
    T = sp.csr_array((np.ones(P), (rows, np.arange(P))), shape=(hg.n, P))
    C = sp.csr_array((np.ones(P), (cols, np.arange(P))), shape=(hg.m, P))
    return T, C, rows, cols


class NonbacktrackingOperator(spla.LinearOperator):
    r"""Matrix-free hypergraph nonbacktracking operator B (Def. 2.2) on pointed edges.

        b_{iQ,jR} = 1[ j in Q \ i  and  Q != R ]

    By (A.6), B = S T - W with W the "same edge, different point" operator. Applied to u:

        (Bu)_{iQ} = sum_{j in Q\i} ( y_j - u_{jQ} ),     y_j = sum_{R ni j} w_R u_{jR}

    With w = 1 this is B exactly. With integer w it is B of the multi-hypergraph with
    w_R copies of R, restricted to vectors that agree on all copies (which contains every
    eigenvector with eigenvalue not in {1, 1-k}). One matvec costs O(|E->|).
    """

    def __init__(self, hg: Hypergraph):
        self.hg = hg
        T, C, rows, cols = _pointed_edge_maps(hg)
        self._T, self._TT = T, sp.csr_array(T.T)
        self._C, self._CT = C, sp.csr_array(C.T)
        self.wp = hg.w[cols]  # multiplicity of each pointed edge's edge
        P = hg.n_pointed
        super().__init__(dtype=np.float64, shape=(P, P))

    def _y(self, u):
        return self._T @ (self.wp * u)

    def _matvec(self, u):
        u = np.asarray(u).ravel()
        y_pt = self._TT @ self._y(u)  # y_{node(p)} for each pointed edge p
        # sum_{j in Q\i}(y_j - u_jQ) = [sum_{j in Q}(y_j - u_jQ)] - (y_i - u_iQ)
        v = y_pt - u
        return self._CT @ (self._C @ v) - v

    def x_bar(self, u: np.ndarray) -> np.ndarray:
        """Eqs. (3.3)-(3.4): x_bar_i = sum_k x_{2;k,i} = sum_{Q ni i} u_iQ (over all copies)."""
        return self._y(np.asarray(u).ravel())

    def trivial_eigenvalues(self) -> np.ndarray:
        """Eigenvalues of B coming from f_H in Theorem 3.3 (Corollary 3.4): 1 and 1-k."""
        return np.concatenate([[1.0], 1.0 - self.hg.K])


def nonbacktracking_matrix(hg: Hypergraph) -> sp.csr_array:
    """Explicit B = W T^T T diag(w) - W (Eq. A.6). Small inputs only (nnz ~ |E->| * deg)."""
    T, C, rows, cols = _pointed_edge_maps(hg)
    P = hg.n_pointed
    W = sp.csr_array(C.T @ C) - sp.eye_array(P)
    return sp.csr_array(W @ (T.T @ T) @ sp.diags_array(hg.w[cols]) - W)


# --------------------------------------------------------------------------------------
# Eigensolver
# --------------------------------------------------------------------------------------


def _realify(v: np.ndarray) -> np.ndarray:
    """Rotate an (approximately) real eigenvector returned in complex form to the real axis."""
    v = np.asarray(v)
    if not np.iscomplexobj(v):
        return v
    j = np.argmax(np.abs(v))
    phase = v[j] / np.abs(v[j])
    return np.real(v / phase)


def real_leading_eigenpairs(
    op: spla.LinearOperator,
    h: int,
    n_eigs: int | None = None,
    imag_tol: float = 1e-6,
    exclude: np.ndarray | None = None,
    exclude_tol: float = 1e-6,
    max_eigs: int | None = None,
    tol: float = 0.0,
    maxiter: int | None = None,
    ncv: int | None = None,
    seed: int | None = 0,
    verbose: bool = True,
):
    """The ``h`` eigenpairs with real eigenvalues largest in magnitude (Alg. 3.1, line 1).

    ARPACK returns the ``n_eigs`` eigenvalues largest in magnitude, real or complex. We keep
    the real ones (|Im| <= imag_tol * |lambda|) and, if fewer than h survive, raise
    ``n_eigs`` by the shortfall and retry, up to ``max_eigs``.

    ``exclude`` is a list of eigenvalues to drop (within relative tolerance ``exclude_tol``),
    used for the trivial eigenvalues {1, 1-k} of Corollary 3.4.

    Memory is dominated by ARPACK's Krylov basis (``ncv`` x dim float64, default
    ncv = 2 n_eigs + 1) plus the returned eigenvectors (n_eigs x dim complex128). Pass a
    smaller ``ncv`` (> n_eigs + 1) to trade memory for more restarts. ``seed`` fixes the ARPACK
    start vector so runs are reproducible.

    Returns (eigenvalues (h,), eigenvectors (dim, h), all computed eigenvalues).
    """
    dim = op.shape[0]
    if n_eigs is None:
        n_eigs = h + max(20, h // 4)  # ~15% of the top eigenvalues were complex on ChIA-Drop chr6
    if max_eigs is None:
        max_eigs = max(4 * n_eigs, 200)
    n_eigs = min(n_eigs, dim - 2)
    v0 = None if seed is None else np.random.default_rng(seed).standard_normal(dim)

    while True:
        t0 = time.perf_counter()
        k_ncv = None if ncv is None else min(max(ncv, n_eigs + 2), dim)
        vals, vecs = spla.eigs(op, k=n_eigs, which="LM", tol=tol, maxiter=maxiter, v0=v0, ncv=k_ncv)
        if verbose:
            print(f"  eigs(k={n_eigs}) on dim {dim}: {time.perf_counter() - t0:.1f}s")
        is_real = np.abs(vals.imag) <= imag_tol * np.maximum(np.abs(vals), 1e-300)
        if exclude is not None and len(exclude):
            near = np.abs(vals.real[:, None] - np.asarray(exclude)[None, :]) <= exclude_tol * np.maximum(
                1.0, np.abs(np.asarray(exclude))[None, :]
            )
            is_real &= ~near.any(axis=1)
        idx = np.flatnonzero(is_real)
        idx = idx[np.argsort(-np.abs(vals[idx].real), kind="stable")]
        if len(idx) >= h or n_eigs >= min(max_eigs, dim - 2):
            break
        # grow by the shortfall (with margin) rather than doubling: memory is linear in n_eigs
        n_eigs = min(n_eigs + 2 * (h - len(idx)) + 10, max_eigs, dim - 2)
        if verbose:
            print(f"  only {len(idx)} real eigenvalues found, retrying with k={n_eigs}")

    if len(idx) < h:
        warnings.warn(
            f"Only {len(idx)} real eigenvalues among the {n_eigs} largest in magnitude; "
            f"returning {len(idx)} < h={h}."
        )
    idx = idx[:h]
    lam = vals[idx].real
    V = np.column_stack([_realify(vecs[:, i]) for i in idx]) if len(idx) else np.empty((dim, 0))
    return lam, V, vals


# --------------------------------------------------------------------------------------
# NBHSC (Algorithm 3.1)
# --------------------------------------------------------------------------------------


@dataclass
class NBHSCResult:
    labels: np.ndarray  # (n,) cluster label per node (row of H)
    eigenvalues: np.ndarray  # (h,) real eigenvalues used, largest magnitude first (incl. Perron)
    X_tilde: np.ndarray  # (n, h-1) sign embedding sgn(x_bar^(l)), l = 2..h
    X_bar: np.ndarray  # (n, h-1) unsigned aggregates x_bar^(l) (for diagnostics)
    all_eigenvalues: np.ndarray  # every eigenvalue ARPACK returned (complex)
    hypergraph: Hypergraph
    operator: str
    kmeans: KMeans | None = None
    timings: dict = field(default_factory=dict)
    Q: np.ndarray | None = None 


def nbhsc(
    H,
    weights=None,
    h: int = 10,
    n_clusters: int | None = None,
    operator: str = "B_prime",
    use_sign: bool = True,
    exclude_trivial: bool = True,
    n_eigs: int | None = None,
    imag_tol: float = 1e-6,
    eig_tol: float = 0.0,
    max_eigs: int | None = None,
    ncv: int | None = None,
    kmeans_kwargs: dict | None = None,
    random_state: int | None = 0,
    verbose: bool = True,
) -> NBHSCResult:
    """Nonbacktracking Hypergraph Spectral Clustering, Algorithm 3.1.

    1. {u^(l)}_{l=1..h} <- h eigenvectors of B' (or B) with real eigenvalues largest in magnitude
    2. for l = 2..h: x_bar^(l) via (3.3)-(3.4); X~[:, l] <- sgn(x_bar^(l))
    3. z = KMeans(X~)

    Parameters
    ----------
    H : sparse (n_nodes, n_edges) incidence matrix.
    weights : edge multiplicities, or None for an unweighted hypergraph.
    h : number of real eigenpairs to compute, including the uninformative Perron one. The
        embedding has h - 1 columns. The paper suggests h - 1 eigenvectors for h clusters.
    n_clusters : clusters for k-means. Default h, following the paper's suggestion.
    operator : "B_prime" (default) uses B' (Eq. 3.2), as in Algorithm 3.1. "B" uses the full
        nonbacktracking operator and maps its eigenvectors to nodes with Eqs. (3.3)-(3.4)
        directly. By Corollary 3.4 and Lemma 3.5 both give the same nontrivial eigenvalues
        and the same x_bar (up to scale). B' is smaller (2 kappa n vs |E->|), but it adds
        spurious real eigenvalues 1-k (multiplicity >= n - m_k when m_k < n) that are not
        eigenvalues of B. ``exclude_trivial`` removes them. "B" is a useful cross-check.
    use_sign : use sgn(x_bar) (the paper's x~) rather than x_bar.
    exclude_trivial : drop eigenvalues equal to 1 or 1-k (k in K). These come from f_H in
        Theorem 3.3 / Corollary 3.4 and carry no node-level information (x = 0 in
        Lemma 3.5, or spurious for B'). Not in Algorithm 3.1 as written; see notes.
    n_eigs, max_eigs, ncv, imag_tol, eig_tol : passed to `real_leading_eigenpairs`
        (``random_state`` is used as its ``seed``).
    kmeans_kwargs : extra arguments for sklearn.cluster.KMeans (default n_init=10).
    """
    timings = {}
    t0 = time.perf_counter()
    hg = prepare_hypergraph(H, weights)
    if verbose:
        print(hg.summary())

    if operator == "B":
        op = NonbacktrackingOperator(hg)
    elif operator in ("B_prime", "Bprime", "B'"):
        op = BPrimeOperator(hg)
        operator = "B_prime"
    else:
        raise ValueError(f"operator must be 'B' or 'B_prime', got {operator!r}")
    timings["build"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if verbose:
        print(f"Computing {h} leading real eigenpairs of {operator} (dim {op.shape[0]})")
    lam, V, all_vals = real_leading_eigenpairs(
        op,
        h,
        n_eigs=n_eigs,
        imag_tol=imag_tol,
        exclude=op.trivial_eigenvalues() if exclude_trivial else None,
        max_eigs=max_eigs,
        tol=eig_tol,
        ncv=ncv,
        seed=random_state,
        verbose=verbose,
    )
    timings["eigs"] = time.perf_counter() - t0
    if verbose:
        print(f"  real eigenvalues used: {np.array2string(lam, precision=3, max_line_width=120)}")

    # Lines 2-6: skip l = 1 (the uninformative Perron eigenvector), aggregate the rest.
    X_bar = np.zeros((hg.n, max(V.shape[1] - 1, 0)))
    for l in range(1, V.shape[1]):
        X_bar[:, l - 1] = op.x_bar(V[:, l])
    del V
    X_tilde = np.sign(X_bar) if use_sign else X_bar

    # Line 7: Euclidean clustering.
    t0 = time.perf_counter()
    if n_clusters is None:
        n_clusters = h
    if X_tilde.shape[1] == 0:
        raise RuntimeError("No informative eigenvectors found; increase h or n_eigs.")
    kw = dict(n_init=10, random_state=random_state)
    kw.update(kmeans_kwargs or {})
    km = KMeans(n_clusters=n_clusters, **kw)
    labels = km.fit_predict(X_tilde)
    timings["kmeans"] = time.perf_counter() - t0

    return NBHSCResult(
        labels=labels,
        eigenvalues=lam,
        X_tilde=X_tilde,
        X_bar=X_bar,
        all_eigenvalues=all_vals,
        hypergraph=hg,
        operator=operator,
        kmeans=km,
        timings=timings,
        Q=np.tile(labels.reshape(-1, 1) + 1, (1, H.shape[0]))
    )
