"""
Member 5 utilities: fused-matrix validation, spectral clustering, evaluation,
stability, clinical tests and biomarker tests.

Design rules (from the project brief):
  * never fabricate a fused SNF matrix; callers decide which matrix to pass
  * a similarity matrix is NOT a distance matrix (see affinity_to_distance)
  * every table keeps the shared patient order (Patient_ID / Patient_Index)
  * p-values are always BH-FDR adjusted before being called "findings"
"""
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import false_discovery_control
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score

SEED = 42


# --------------------------------------------------------------------------
# Task 1: validation
# --------------------------------------------------------------------------
def validate_similarity(W, patient_ids=None, tol=1e-8):
    """Return (report dict, cleaned matrix). Only symmetrises tiny numerical
    asymmetry; anything else (NaN, negatives, wrong shape) is reported, not hidden."""
    W = np.asarray(W, dtype=float)
    rep = {"shape": W.shape, "square": W.shape[0] == W.shape[1]}
    rep["n_nan"] = int(np.isnan(W).sum())
    rep["n_inf"] = int(np.isinf(W).sum())
    rep["min"] = float(np.nanmin(W))
    rep["max"] = float(np.nanmax(W))
    rep["non_negative"] = bool(np.nanmin(W) >= 0)
    asym = float(np.nanmax(np.abs(W - W.T))) if rep["square"] else np.nan
    rep["max_asymmetry"] = asym
    rep["symmetric"] = bool(asym <= tol)
    d = np.diag(W)
    rep["diag_min"], rep["diag_max"] = float(d.min()), float(d.max())
    rep["diag_constant"] = bool(np.allclose(d, d[0]))
    if patient_ids is not None:
        rep["n_patient_ids"] = len(patient_ids)
        rep["ids_match_matrix"] = len(patient_ids) == W.shape[0]
        rep["ids_unique"] = bool(pd.Index(patient_ids).is_unique)
    rep["n_zero_degree_rows"] = int((np.nansum(W, axis=1) - d <= 0).sum())
    if rep["n_nan"] or rep["n_inf"] or not rep["square"]:
        raise ValueError(f"Matrix failed validation: {rep}")
    if not rep["symmetric"] and asym < 1e-4:
        W = (W + W.T) / 2  # numerical noise only
        rep["symmetrised"] = True
    return rep, W


# --------------------------------------------------------------------------
# Task 2/3: clustering and K selection
# --------------------------------------------------------------------------
def spectral_labels(W, k, seed=SEED, assign_labels="kmeans", n_init=20):
    """Spectral clustering on a precomputed affinity.
    n_init: k-means restarts in the embedding (stabilises the final assignment).
    assign_labels: 'kmeans' (default) or 'discretize' (more seed-robust)."""
    sc = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=seed,
                            assign_labels=assign_labels, n_init=n_init)
    return sc.fit_predict(W)


def affinity_to_distance(W):
    """Valid distance from an affinity: D = 1 - W / max(offdiag W), diagonal = 0.
    Rescaling by the off-diagonal max maps affinities into [0,1] regardless of
    the matrix's own scale (SNF matrices have small off-diagonals; raw kernels
    can be near 1). Monotone-decreasing in similarity, symmetric, zero diagonal."""
    W = np.asarray(W, dtype=float)
    off = W[~np.eye(len(W), dtype=bool)]
    D = 1.0 - W / off.max()
    D = np.clip(D, 0, None)
    np.fill_diagonal(D, 0.0)
    return (D + D.T) / 2


def eigengap(W, k_max=12):
    """Eigenvalues of the symmetric normalised Laplacian L = I - D^-1/2 W D^-1/2
    (diagonal of W removed). Large gap after the k-th eigenvalue suggests k clusters."""
    A = np.asarray(W, float).copy()
    np.fill_diagonal(A, 0)
    d = A.sum(1)
    d[d == 0] = 1e-12
    Dm = 1 / np.sqrt(d)
    L = np.eye(len(A)) - (Dm[:, None] * A * Dm[None, :])
    vals = np.sort(np.linalg.eigvalsh(L))[: k_max + 1]
    return vals, np.diff(vals)  # gap[i] = vals[i+1]-vals[i]  -> k = i+1


def conductance_stats(W, labels):
    """Mean within-cluster vs between-cluster affinity (compactness/separation)."""
    A = np.asarray(W, float).copy()
    np.fill_diagonal(A, np.nan)
    same = labels[:, None] == labels[None, :]
    within = np.nanmean(np.where(same, A, np.nan))
    between = np.nanmean(np.where(~same, A, np.nan))
    return within, between, within / between


def evaluate_k(W, ks, seed=SEED, min_cluster_frac=0.05):
    D = affinity_to_distance(W)
    rows, labs = [], {}
    for k in ks:
        y = spectral_labels(W, k, seed)
        labs[k] = y
        sizes = np.bincount(y, minlength=k)
        w, b, r = conductance_stats(W, y)
        rows.append({
            "K": k,
            "silhouette_distance": silhouette_score(D, y, metric="precomputed"),
            "mean_within_affinity": w, "mean_between_affinity": b, "within_between_ratio": r,
            "min_size": int(sizes.min()), "max_size": int(sizes.max()),
            "min_size_frac": sizes.min() / len(y),
            "has_tiny_cluster": bool(sizes.min() / len(y) < min_cluster_frac),
            "sizes": ";".join(map(str, sorted(sizes, reverse=True))),
        })
    return pd.DataFrame(rows), labs


# --------------------------------------------------------------------------
# Task 4: stability
# --------------------------------------------------------------------------
def seed_stability(W, k, seeds=range(20)):
    labs = [spectral_labels(W, k, s) for s in seeds]
    ari = [adjusted_rand_score(a, b) for a, b in combinations(labs, 2)]
    return float(np.mean(ari)), float(np.min(ari)), labs[0]


def param_stability(W, k, ref_labels):
    """ARI vs reference under reasonable parameter changes."""
    out = {}
    out["discretize"] = adjusted_rand_score(ref_labels, spectral_labels(W, k, SEED, "discretize"))
    out["n_init_5"] = adjusted_rand_score(ref_labels, spectral_labels(W, k, SEED, "kmeans", 5))
    out["n_init_50"] = adjusted_rand_score(ref_labels, spectral_labels(W, k, SEED, "kmeans", 50))
    return out


def knn_sparsify(W, knn):
    """Keep each row's top-knn affinities (symmetrised by max) - a parameter
    perturbation of the graph itself."""
    A = np.asarray(W, float).copy()
    np.fill_diagonal(A, 0)
    keep = np.zeros_like(A, bool)
    idx = np.argsort(-A, axis=1)[:, :knn]
    np.put_along_axis(keep, idx, True, axis=1)
    keep = keep | keep.T
    S = np.where(keep, A, 0.0)
    np.fill_diagonal(S, np.diag(W))
    return S


def subsample_stability(W, k, ref_labels, frac=0.8, n_rep=30, seed=SEED):
    """Cluster random 80% subsets; compare to reference labels on the same patients."""
    rng = np.random.default_rng(seed)
    n = len(W)
    aris = []
    for _ in range(n_rep):
        idx = np.sort(rng.choice(n, int(frac * n), replace=False))
        y = spectral_labels(W[np.ix_(idx, idx)], k, int(rng.integers(1e6)))
        aris.append(adjusted_rand_score(ref_labels[idx], y))
    return float(np.mean(aris)), float(np.std(aris)), float(np.min(aris))


# --------------------------------------------------------------------------
# Task 6/7: statistics
# --------------------------------------------------------------------------
def bh(p):
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    if ok.sum():
        out[ok] = false_discovery_control(p[ok], method="bh")
    return out


def cramers_v(table):
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.values.sum() if hasattr(table, "values") else table.sum()
    r, c = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, c) - 1)))) if min(r, c) > 1 else np.nan



def _perm_matrix(cluster_codes, B, seed):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(cluster_codes) for _ in range(B)])  # B x n


def perm_chi2_p(row_codes, cluster_codes, n_rows, n_cols, B=5000, seed=SEED, P=None):
    """Monte-Carlo permutation p-value for the chi-square statistic of an
    (n_rows x n_cols) contingency table. Cluster labels are permuted (margins fixed).
    Vectorised: counts[b, r, c] = sum_i [perm_b(i)=c] * [row_i=r]."""
    row_codes = np.asarray(row_codes); cluster_codes = np.asarray(cluster_codes)
    V = np.eye(n_rows)[row_codes]                                   # n x R
    obs = np.stack([V[cluster_codes == c].sum(0) for c in range(n_cols)], axis=1)  # R x C
    E = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    ok = E > 0
    stat = lambda O: (((O - E) ** 2) / np.where(ok, E, 1) * ok).sum(axis=(-1, -2))
    if P is None:
        P = _perm_matrix(cluster_codes, B, seed)
    cnt = np.stack([(P == c).astype(float) @ V for c in range(n_cols)], axis=2)    # B x R x C
    ge = (stat(cnt) >= stat(obs) - 1e-9).sum()
    return float((ge + 1) / (len(P) + 1))


def categorical_vs_cluster(cluster, values, min_expected=5, n_mc=20000, seed=SEED):
    """Contingency test. Chi-square when all expected counts >= min_expected,
    otherwise a Monte-Carlo permutation test of the chi-square statistic
    (Fisher exact for r x c has no scipy implementation; 2x2 uses scipy Fisher)."""
    tab = pd.crosstab(pd.Series(values, name="v"), pd.Series(cluster, name="cluster"))
    tab = tab.loc[:, tab.sum() > 0]
    tab = tab.loc[tab.sum(axis=1) > 0]
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return tab, {"test": "not_testable", "p": np.nan, "effect_cramers_v": np.nan}
    exp = stats.contingency.expected_freq(tab.values)
    if tab.shape == (2, 2) and (exp < min_expected).any():
        p = stats.fisher_exact(tab.values)[1]
        test = "Fisher exact (2x2)"
    elif (exp < min_expected).any():
        rows_codes = pd.Categorical(values, categories=list(tab.index)).codes
        cl_codes = pd.Categorical(cluster, categories=list(tab.columns)).codes
        p = perm_chi2_p(rows_codes, cl_codes, tab.shape[0], tab.shape[1], B=n_mc, seed=seed)
        test = "Chi-square, permutation p (sparse cells)"
    else:
        p = stats.chi2_contingency(tab.values, correction=False)[1]
        test = "Chi-square"
    return tab, {"test": test, "p": float(p), "effect_cramers_v": cramers_v(tab),
                 "min_expected": float(exp.min())}


def continuous_vs_cluster(X, labels, names):
    """Per-feature Kruskal-Wallis across clusters. Effect size = epsilon^2
    (H-(k-1))/(n-k); direction = cluster with highest median and its
    median difference vs the median of the other patients."""
    labs = np.unique(labels)
    n, k = len(labels), len(labs)
    rows = []
    groups_idx = [np.where(labels == l)[0] for l in labs]
    for j, name in enumerate(names):
        col = X[:, j]
        groups = [col[g] for g in groups_idx]
        if np.ptp(col) == 0:
            continue
        H, p = stats.kruskal(*groups)
        med = [np.median(g) for g in groups]
        top = int(np.argmax(med))
        rest = np.median(col[labels != labs[top]])
        rows.append({"feature": name, "kruskal_H": H, "p_value": p,
                     "epsilon_sq": max((H - (k - 1)) / (n - k), 0.0),
                     "highest_cluster": int(labs[top]),
                     "median_highest": med[top], "median_rest": rest,
                     "median_diff": med[top] - rest,
                     **{f"median_c{int(l)}": m for l, m in zip(labs, med)}})
    df = pd.DataFrame(rows)
    df["p_adj_BH"] = bh(df["p_value"].values)
    return df.sort_values(["p_adj_BH", "p_value"]).reset_index(drop=True)


def binary_vs_cluster(X, labels, names, min_prev=0.01, B=5000):
    """Per-gene mutation: chi-square on 2 x k table (permutation chi-square when any
    expected count < 5); effect = Cramer's V; direction = cluster with highest mutation
    frequency. Permutations of the cluster labels are shared across genes."""
    labs = np.unique(labels)
    cl = np.searchsorted(labs, labels)
    P = _perm_matrix(cl, B, SEED)
    rows = []
    for j, name in enumerate(names):
        col = (X[:, j] > 0).astype(int)
        if col.mean() < min_prev or col.mean() > 1 - min_prev:
            continue
        tab = pd.crosstab(col, cl).reindex(index=[0, 1], columns=range(len(labs)), fill_value=0)
        exp = stats.contingency.expected_freq(tab.values)
        if (exp < 5).any():
            p, test = perm_chi2_p(col, cl, 2, len(labs), P=P), "perm-chi2"
        else:
            p, test = stats.chi2_contingency(tab.values, correction=False)[1], "chi2"
        freq = tab.loc[1] / tab.sum()
        rows.append({"feature": name, "test": test, "p_value": p,
                     "cramers_v": cramers_v(tab + 1e-12), "overall_freq": col.mean(),
                     "highest_cluster": int(labs[int(freq.idxmax())]), "freq_highest": float(freq.max()),
                     **{f"freq_c{int(l)}": float(freq[i]) for i, l in enumerate(labs)}})
    df = pd.DataFrame(rows)
    df["p_adj_BH"] = bh(df["p_value"].values)
    return df.sort_values(["p_adj_BH", "p_value"]).reset_index(drop=True)
