
import numpy as np
import pyttb as ttb
import scipy.sparse as sp
import math
from itertools import permutations

def tensor_clustering(
    H : sp.csc_array, 
    w : np.ndarray,
    order : int = 3,
):
    n, m = H.shape
    fact = math.factorial(order)

    # Find nnz
    nnz = 0
    for j in range(m):
        edge = H[:, j]
        k = edge.sum()
        if k != order: continue
        nnz += 1
    nnz *= fact

    coords = np.zeros(shape=(nnz,order,))
    vals = np.zeros(shape=(nnz,))

    nnz = 0
    i = 0
    for j in range(m):
        edge = H[:, j]
        k = edge.sum()
        if k != order: continue

        indices = edge > 0
        for indices_permutation in permutations(indices):
            coords[i] = indices_permutation
            vals[i] = w[j]
            i += 1

    A = ttb.sptensor(
        coords, 
        vals, 
        shape=tuple([m for _ in range(order)])
    )