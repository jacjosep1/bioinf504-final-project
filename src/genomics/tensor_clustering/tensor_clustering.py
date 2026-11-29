import numpy as np
import pyttb as ttb
import scipy.sparse as sp
import math
from itertools import permutations


def tensor_clustering(
    H: sp.csc_array,
    w: np.ndarray,
    order: int = 3,
):
    n, m = H.shape
    fact = math.factorial(order)

    # Count nonzeros in the tensor
    nnz = 0
    for j in range(m):
        start, end = H.indptr[j], H.indptr[j + 1]
        k = end - start

        if k == order:
            nnz += fact

    coords = np.zeros((nnz, order), dtype=np.int64)
    vals = np.zeros(nnz, dtype=float)

    i = 0

    for j in range(m):
        start, end = H.indptr[j], H.indptr[j + 1]
        indices = H.indices[start:end]

        if len(indices) != order:
            continue

        for indices_permutation in permutations(indices):
            coords[i, :] = indices_permutation
            vals[i] = w[j]
            i += 1

    A = ttb.sptensor(
        coords,
        vals,
        shape=tuple([n] * order)
    )

    return A