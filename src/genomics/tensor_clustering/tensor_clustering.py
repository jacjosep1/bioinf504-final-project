import numpy as np
import pyttb as ttb
import scipy.sparse as sp
import math
from itertools import permutations, combinations_with_replacement
from sklearn.cluster import KMeans

def tensor_clustering(
    H: sp.csc_array,
    clique_exp: sp.csc_array,
    w: np.ndarray,
    order: int = 4,
    k: int = 50,
    n_clusters: int = 250,
    eps: float = 1e-10,
):
    print("Constructing adj tensor...")
    A = incidence_to_adjacency(H, w, order)

    print("Tucker/HOOI decomp...")
    M, _, _ = ttb.tucker_als(
        A,
       rank=tuple([k] * order),
       init="nvecs"
    )

    U = M.factor_matrices[0]
    U = np.asarray(U, dtype=float)
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    R = U / np.maximum(norms, eps)

    model = KMeans(
        n_clusters=n_clusters,
        n_init=20,
        random_state=42,
    )

    labels = model.fit_predict(R)

    Q = np.tile(labels.reshape(-1, 1) + 1, (1, clique_exp.shape[1]))
    # R is the row-normalized U (n x k) that KMeans was run on
    return Q, R


def incidence_to_adjacency(
    H: sp.csc_array,
    w: np.ndarray,
    order: int,
) -> ttb.sptensor:
    n, m = H.shape

    coords_list = []
    vals_list = []

    for j in range(m):
        start, end = H.indptr[j], H.indptr[j + 1]
        indices = H.indices[start:end]

        k = len(indices)

        if k > order or k == 0:
            continue

        # Generate all possible multiplicity combinations where:
        # every vertex appears at least once, and total multiplicity = order.
        #
        # Equivalently, distribute order-k additional copies among
        # the k vertices.
        extras = order - k

        edge_coords = []
        for extra_counts in combinations_with_replacement(range(k), extras):
            # Start with one occurrence of every vertex
            multiset = list(indices)

            # Add extra copies according to extra_counts
            for idx in extra_counts:
                multiset.append(indices[idx])

            # Generate all unique permutations of this multiset
            edge_coords.extend(set(permutations(multiset)))

        # Surana et al. (2023) Eq. 21 / Banerjee et al. (2017):
        # A[j1..jk] = w(e) * s / alpha, where s = |e| and alpha is the
        # number of filled entries for this hyperedge. This preserves
        # vertex degrees: summing node v's slice gives w(e).
        alpha = len(edge_coords)
        val = w[j] * k / alpha

        coords_list.extend(edge_coords)
        vals_list.extend([val] * alpha)

    coords = np.asarray(coords_list, dtype=np.int64)
    vals = np.asarray(vals_list, dtype=float)

    A = ttb.sptensor(
        coords,
        vals,
        shape=tuple([n] * order)
    )

    return A