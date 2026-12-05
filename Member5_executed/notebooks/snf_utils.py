"""
Similarity Network Fusion (Wang et al., Nature Methods 2014) — plain NumPy/SciPy implementation.

Pipeline: per-modality distance -> scaled exponential kernel affinity (K neighbours, mu)
-> iterative cross-diffusion of KNN-sparsified status matrices (t iterations) -> fused matrix.
This is real SNF (cross-diffusion), NOT an average of networks.
"""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm


# ---------------------------------------------------------------- distances
def euclidean_distance(X):
    return cdist(X, X, metric="euclidean")


def manhattan_distance(X):
    return cdist(X, X, metric="cityblock")


def jaccard_distance_binary(X):
    """Jaccard distance for 0/1 matrices. Pairs where BOTH patients have no 1s have an
    undefined 0/0 Jaccard; they are set to 0 (identical = both carry no mutations in the
    retained genes). The number of such patients is reported by the caller."""
    B = (np.asarray(X) > 0).astype(float)
    inter = B @ B.T
    s = B.sum(1)
    union = s[:, None] + s[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(union > 0, 1.0 - inter / union, 0.0)
    np.fill_diagonal(J, 0.0)
    return J


# ---------------------------------------------------------------- affinity
def affinity_matrix(dist, K=20, mu=0.5, eps=np.finfo(float).eps):
    """Scaled exponential similarity kernel (SNF paper eq. 1-2).
    sigma_ij = (mean_K(i) + mean_K(j) + d_ij) / 3 ; W_ij = N(d_ij ; 0, (mu*sigma_ij)^2)."""
    dist = np.asarray(dist, float)
    srt = np.sort(dist, axis=1)
    mean_k = srt[:, 1:K + 1].mean(axis=1)               # mean distance to K nearest (self excluded)
    sigma = (mean_k[:, None] + mean_k[None, :] + dist) / 3.0
    sigma = sigma * (sigma > eps) + eps
    W = norm.pdf(dist, loc=0, scale=mu * sigma)
    return (W + W.T) / 2.0


# ---------------------------------------------------------------- SNF
def _status_matrix(W):
    """Paper's status matrix P: off-diagonal = W_ij / (2 * sum_{k != i} W_ik), diagonal = 1/2
    (rows sum to 1). Applied to the input affinities and after every iteration so the
    scale cannot drift."""
    W = np.asarray(W, float).copy()
    np.fill_diagonal(W, 0.0)
    rs = W.sum(axis=1)
    rs[rs == 0] = 1.0
    P = W / (2.0 * rs[:, None])
    np.fill_diagonal(P, 0.5)
    return P


def _knn_kernel(W, K):
    """Sparse local-affinity matrix S: keep each patient's K most similar OTHER patients
    (self excluded), row-normalised to sum 1."""
    W = np.asarray(W, float).copy()
    np.fill_diagonal(W, 0.0)
    out = np.zeros_like(W)
    idx = np.argsort(W, axis=1)[:, ::-1][:, :K]
    rows = np.arange(len(W))[:, None]
    out[rows, idx] = W[rows, idx]
    rs = out.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    return out / rs


def snf(affinities, K=20, t=20, return_history=False):
    """Similarity Network Fusion by cross-diffusion (Wang et al. 2014).
      P_v(0) = status matrix of affinity v ;  S_v = KNN-sparsified local kernel of affinity v
      P_v(t+1) = S_v  [ mean_{u != v} P_u(t) ]  S_v^T   (then re-normalised + symmetrised)
      fused = mean_v P_v(t)  (re-normalised, symmetrised)
    history (optional): per iteration, mean |P_v - P_u| over view pairs (cross-view disagreement,
    -> 0 when the networks have converged to a common structure) and mean |change| of the mean matrix."""
    m = len(affinities)
    assert m >= 2, "SNF needs at least two networks"
    n = affinities[0].shape[0]
    assert all(a.shape == (n, n) for a in affinities)
    P = [(lambda X: (X + X.T) / 2)(_status_matrix(a)) for a in affinities]
    S = [_knn_kernel(a, K) for a in affinities]
    hist = []
    for _ in range(t):
        Psum = np.sum(P, axis=0)
        newP = []
        for v in range(m):
            other = (Psum - P[v]) / (m - 1)
            Pv = _status_matrix(S[v] @ other @ S[v].T)
            newP.append((Pv + Pv.T) / 2)
        if return_history:
            dis = np.mean([np.mean(np.abs(newP[i] - newP[j])) for i in range(m) for j in range(i + 1, m)])
            chg = float(np.mean(np.abs(np.mean(newP, axis=0) - np.mean(P, axis=0))))
            hist.append({"view_disagreement": float(dis), "mean_matrix_change": chg})
        P = newP
    W = _status_matrix(np.mean(P, axis=0))
    W = (W + W.T) / 2.0
    return (W, hist) if return_history else W
