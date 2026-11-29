"""Numerical checks of the NBHSC implementation against the definitions in Chodrow et al."""

import itertools

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from nbsc.nbsc import (
    BPrimeOperator,
    NonbacktrackingOperator,
    b_prime_matrix,
    nbhsc,
    nonbacktracking_matrix,
    prepare_hypergraph,
)


def random_hypergraph(n=12, m=25, sizes=(2, 3, 4), seed=0):
    """Random nonuniform hypergraph as (n x m) incidence; includes duplicate edges and a singleton."""
    rng = np.random.default_rng(seed)
    edges = [rng.choice(n, size=rng.choice(sizes), replace=False) for _ in range(m)]
    edges += [edges[0], edges[1], np.array([0])]  # duplicates + a size-1 edge
    rows = np.concatenate(edges)
    cols = np.concatenate([[q] * len(e) for q, e in enumerate(edges)])
    return sp.csc_array((np.ones(len(rows)), (rows, cols)), shape=(n, len(edges))), edges


def brute_force_B(edges):
    """Def. 2.2 verbatim: b_{iQ,jR} = 1[j in Q \\ i and Q != R] over pointed edges."""
    edges = [e for e in edges if len(e) >= 2]
    pointed = [(i, q) for q, e in enumerate(edges) for i in e]
    P = len(pointed)
    B = np.zeros((P, P))
    for a, (i, Q) in enumerate(pointed):
        for b, (j, R) in enumerate(pointed):
            if j in edges[Q] and j != i and Q != R:
                B[a, b] = 1
    return B, pointed


def match_multisets(a, b, tol=1e-6):
    """True if every value in a has a distinct partner in b within tol."""
    b = list(b)
    for x in a:
        d = [abs(x - y) for y in b]
        j = int(np.argmin(d))
        if d[j] > tol * max(1, abs(x)):
            return False
        b.pop(j)
    return True


def is_trivial(z, K, tol=1e-6):
    return any(abs(z - t) < tol for t in [1.0, *[1.0 - k for k in K]])


@pytest.fixture
def hyper():
    H, edges = random_hypergraph()
    return H, edges, prepare_hypergraph(H)


def test_prepare_drops_singletons(hyper):
    H, edges, hg = hyper
    assert hg.dropped_edges == 1
    assert hg.m == len(edges) - 1
    assert set(hg.K) <= {2, 3, 4}


def test_explicit_B_matches_definition(hyper):
    _, edges, hg = hyper
    B_ref, pointed = brute_force_B(edges)
    B = nonbacktracking_matrix(hg).toarray()
    # same ordering: CSC order = edge-major, node-sorted within edge
    order = sorted(range(len(pointed)), key=lambda p: (pointed[p][1], pointed[p][0]))
    B_ref = B_ref[np.ix_(order, order)]
    np.testing.assert_array_equal(B, B_ref)


def test_operators_match_explicit(hyper):
    _, _, hg = hyper
    rng = np.random.default_rng(1)
    for op, M in [
        (NonbacktrackingOperator(hg), nonbacktracking_matrix(hg)),
        (BPrimeOperator(hg), b_prime_matrix(hg)),
    ]:
        x = rng.standard_normal(op.shape[0])
        np.testing.assert_allclose(op @ x, M @ x, atol=1e-10)


def test_ihara_bass_spectra(hyper):
    """Corollary 3.4: the nontrivial spectra of B and B' coincide."""
    _, _, hg = hyper
    ev_B = np.linalg.eigvals(nonbacktracking_matrix(hg).toarray())
    ev_Bp = np.linalg.eigvals(b_prime_matrix(hg).toarray())
    nt_B = [z for z in ev_B if not is_trivial(z, hg.K)]
    nt_Bp = [z for z in ev_Bp if not is_trivial(z, hg.K)]
    assert len(nt_B) == len(nt_Bp)
    assert match_multisets(nt_B, nt_Bp, tol=1e-6)


def test_lemma_3_5_eigenvector_map(hyper):
    """Lemma 3.5 (with x_1 = T W^{-1} u from the proof): B' x = beta x, x_2 as in (3.3)."""
    _, _, hg = hyper
    B = nonbacktracking_matrix(hg).toarray()
    Bp = b_prime_matrix(hg).toarray()
    vals, vecs = np.linalg.eig(B)
    H = hg.H
    cols = np.repeat(np.arange(hg.m), np.diff(H.indptr))
    rows = H.indices
    k_idx = np.searchsorted(hg.K, hg.sizes)
    checked = 0
    for beta, u in zip(vals, vecs.T):
        if is_trivial(beta, hg.K) or abs(beta) < 1e-8:
            continue
        x1 = np.zeros((hg.kappa, hg.n), dtype=complex)
        x2 = np.zeros((hg.kappa, hg.n), dtype=complex)
        s = np.bincount(cols, weights=u.real, minlength=hg.m) + 1j * np.bincount(cols, weights=u.imag, minlength=hg.m)
        for p in range(len(u)):
            Q, i, a = cols[p], rows[p], k_idx[cols[p]]
            k = hg.sizes[Q]
            x2[a, i] += u[p]
            x1[a, i] += s[Q] / (k - 1) - u[p]
        x = np.concatenate([x1.ravel(), x2.ravel()])
        if np.linalg.norm(x) < 1e-8:
            continue
        np.testing.assert_allclose(Bp @ x, beta * x, atol=1e-8 * max(1, abs(beta)) * np.linalg.norm(x))
        np.testing.assert_allclose(BPrimeOperator(hg).x_bar(x), NonbacktrackingOperator(hg).x_bar(u), atol=1e-8)
        checked += 1
    assert checked > 5


def test_weighted_B_matches_expanded_multigraph():
    """Weights as multiplicities: nontrivial spectrum of weighted B equals B of the expanded hypergraph."""
    H, edges = random_hypergraph(n=10, m=15, seed=3)
    rng = np.random.default_rng(3)
    w = rng.integers(1, 4, size=H.shape[1])
    hg_w = prepare_hypergraph(H, w)
    expanded = [e for e, c in zip(edges, w) for _ in range(c)]
    rows = np.concatenate(expanded)
    cols = np.concatenate([[q] * len(e) for q, e in enumerate(expanded)])
    He = sp.csc_array((np.ones(len(rows)), (rows, cols)), shape=(10, len(expanded)))
    hg_e = prepare_hypergraph(He)

    ev_w = np.linalg.eigvals(nonbacktracking_matrix(hg_w).toarray())
    ev_e = np.linalg.eigvals(nonbacktracking_matrix(hg_e).toarray())
    nt_w = [z for z in ev_w if not is_trivial(z, hg_w.K)]
    nt_e = [z for z in ev_e if not is_trivial(z, hg_e.K)]
    assert match_multisets(nt_w, nt_e, tol=1e-6)
    # and B' with weights agrees too
    ev_p = np.linalg.eigvals(b_prime_matrix(hg_w).toarray())
    nt_p = [z for z in ev_p if not is_trivial(z, hg_w.K)]
    assert match_multisets(nt_p, nt_e, tol=1e-6)


def planted_hypergraph(n=600, n_groups=3, c=(6.0, 3.0), p_in=(0.8, 0.8), seed=0):
    """Sparse HSBM: c[k-2] = expected k-edges per node, fraction p_in of them within-group."""
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(n_groups), n // n_groups)
    groups = [np.flatnonzero(z == g) for g in range(n_groups)]
    edges = []
    for k, ck, pk in zip(itertools.count(2), c, p_in):
        mk = int(ck * n / k)
        for _ in range(mk):
            if rng.random() < pk:
                g = rng.integers(n_groups)
                edges.append(rng.choice(groups[g], k, replace=False))
            else:
                edges.append(rng.choice(n, k, replace=False))
    rows = np.concatenate(edges)
    cols = np.concatenate([[q] * len(e) for q, e in enumerate(edges)])
    return sp.csc_array((np.ones(len(rows)), (rows, cols)), shape=(n, len(edges))), z


@pytest.mark.parametrize("operator", ["B", "B_prime"])
def test_nbhsc_recovers_planted_partition(operator):
    H, z = planted_hypergraph()
    res = nbhsc(H, h=3, n_clusters=3, operator=operator, verbose=False)
    assert adjusted_rand_score(z, res.labels) > 0.8
    assert res.X_tilde.shape == (H.shape[0], 2)


def test_operators_agree_on_x_bar():
    """B and B' give the same leading real eigenvalues and (up to sign/scale) the same x_bar."""
    H, _ = planted_hypergraph(seed=1)
    rB = nbhsc(H, h=3, operator="B", use_sign=False, verbose=False)
    rP = nbhsc(H, h=3, operator="B_prime", use_sign=False, verbose=False)
    np.testing.assert_allclose(rB.eigenvalues, rP.eigenvalues, rtol=1e-6)
    for a, b in zip(rB.X_bar.T, rP.X_bar.T):
        cos = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        assert cos > 1 - 1e-6
