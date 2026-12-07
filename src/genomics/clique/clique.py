import numpy as np
from sklearn.cluster import KMeans
import scipy.sparse as sp
import scipy.sparse.linalg as spla

def kmeans_clustering(
        H: sp.csc_array,
        w: np.ndarray,
        k:int = 200,
):
    A = H @ sp.diags(w) @ H.T
    A.setdiag(0)
    A.eliminate_zeros()

    # Normalized Laplacian
    d = np.asarray(A.sum(axis=1)).flatten()

    d_inv_sqrt = np.zeros_like(d, dtype=float)
    mask = d > 0
    d_inv_sqrt[mask] = 1.0 / np.sqrt(d[mask])

    D_inv_sqrt = sp.diags(d_inv_sqrt)

    L = sp.eye(A.shape[0], format="csr") - D_inv_sqrt @ A @ D_inv_sqrt

    # Eigenvalues and eigenvectors of normalized Laplacian
    evals, U = spla.eigsh(L, k=k, which="SM")

    # Sort eigenpairs
    idx = np.argsort(evals)
    evals = evals[idx]
    U = U[:, idx]

    # K-means clustering
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(U)

    # Construct Q
    Q = np.tile(labels.reshape(-1, 1) + 1, (1, A.shape[1]))

    return A, Q