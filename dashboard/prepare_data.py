import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import SpectralClustering
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import adjusted_rand_score

SEED = 42            
K_RANGE = range(2, 9)  
N_NEIGHBOURS = 20   

HERE = Path(__file__).resolve().parent
OUT = HERE / "data"
OUT.mkdir(exist_ok=True)

REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "repo_files"
M5 = REPO / "Member5_executed" / "notebooks" / "member5_outputs"
SNF5 = REPO / "Member5_executed" / "notebooks" / "snf_outputs"
SNF_ROOT = REPO / "snf_outputs"
BRCA = REPO / "brca_data_w_subtypes.csv"

CLINICAL_COLS = ["ER.Status", "PR.Status", "HER2.Final.Status", "histological.type", "vital.status"]
PREFIXES = ("rs_", "pp_", "cn_", "mu_")


def check_inputs():
    needed = [BRCA, M5 / "cluster_assignments.csv", M5 / "biomarker_results.csv",
              SNF5 / "fused_similarity_matrix.npy"]
    needed += [SNF_ROOT / f"{n}_affinity_matrix.npy" for n in ("rna", "protein", "cnv", "mutation")]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        sys.exit("Missing files (check the repo path you passed):\n  " + "\n  ".join(missing))


def main():
    check_inputs()
    print("Repo folder:", REPO)

    # patients
    assign = pd.read_csv(M5 / "cluster_assignments.csv")
    assign = assign[assign["run_mode"] == "FINAL"].reset_index(drop=True)
    order = pd.read_csv(SNF5 / "patient_order.csv")
    assert assign["Patient_ID"].tolist() == order["Patient_ID"].tolist(), "patient order differs"

    brca = pd.read_csv(BRCA)
    assert len(brca) == len(assign) == 705, "unexpected number of patients"

    patients = assign[["Patient_Index", "Patient_ID", "Cluster"]].copy()
    for col in CLINICAL_COLS:
        patients[col] = brca[col].values

    # matrices
    fused = np.load(SNF5 / "fused_similarity_matrix.npy")
    mats = {"fused": fused}
    for name in ("rna", "protein", "cnv", "mutation"):
        mats[name] = np.load(SNF_ROOT / f"{name}_affinity_matrix.npy")
    for k, m in mats.items():
        assert m.shape == (705, 705), f"{k} has shape {m.shape}"
    np.savez_compressed(OUT / "matrices.npz", **{k: v.astype(np.float32) for k, v in mats.items()})

    # spectral embedding + labels
    emb = SpectralEmbedding(n_components=3, affinity="precomputed", random_state=SEED).fit_transform(fused)
    patients["x"], patients["y"] = emb[:, 0], emb[:, 1]

    for k in K_RANGE:
        labels = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=SEED,
                                    assign_labels="kmeans", n_init=20).fit_predict(fused) + 1
        patients[f"K{k}"] = labels

    ari = adjusted_rand_score(patients["Cluster"], patients["K2"])
    print(f"Check: K=2 labels vs Member 5 cluster_assignments.csv, ARI = {ari:.3f}")
    if ari < 0.99:
        print("  WARNING: not identical. The 'K slider' labels may differ slightly from Member 5's file.")

    # neighbourhood agreement
    sim = fused.astype(float).copy()
    np.fill_diagonal(sim, -np.inf)
    nn = np.argsort(-sim, axis=1)[:, :N_NEIGHBOURS]
    final = patients["Cluster"].to_numpy()
    patients["nbr_agreement"] = (final[nn] == final[:, None]).mean(axis=1)
    patients.to_csv(OUT / "patients.csv", index=False)

    # features
    cols = [c for c in brca.columns if c.startswith(PREFIXES)]
    np.savez_compressed(OUT / "features.npz",
                        values=brca[cols].to_numpy(dtype=np.float32),
                        names=np.array(cols))

    # result tables
    ev = pd.read_csv(M5 / "clustering_evaluation.csv", header=None, skiprows=1)
    header = pd.read_csv(M5 / "clustering_evaluation.csv", nrows=0).columns.tolist()
    ev.columns = header + [f"extra_{i}" for i in range(ev.shape[1] - len(header))]
    ev = ev.rename(columns={"extra_0": "top_ranked"})  
    ev[ev["run_mode"] == "FINAL"].to_csv(OUT / "evaluation.csv", index=False)

    pd.read_csv(M5 / "cluster_stability.csv").query("run_mode == 'FINAL'").to_csv(OUT / "stability.csv", index=False)
    pd.read_csv(M5 / "cluster_stability_by_K.csv").query("run_mode == 'FINAL'").to_csv(OUT / "stability_by_K.csv", index=False)
    pd.read_csv(M5 / "clinical_analysis.csv").query("run_mode == 'FINAL'").to_csv(OUT / "clinical_tests.csv", index=False)

    bm = pd.read_csv(M5 / "biomarker_results.csv").query("run_mode == 'FINAL'").copy()

    bm["effect"] = bm["epsilon_sq"].fillna(bm["cramers_v"])
    bm["effect_type"] = np.where(bm["epsilon_sq"].notna(), "epsilon-sq", "Cramer's V")
    keep = ["modality", "gene_or_feature", "feature", "effect", "effect_type", "p_adj_BH",
            "significant_FDR_0.05", "highest_cluster", "median_c1", "median_c2",
            "freq_c1", "freq_c2", "used_to_build_clusters"]
    bm[keep].to_csv(OUT / "biomarkers.csv", index=False)

    pd.read_csv(SNF5 / "layer_contribution_ari.csv", index_col=0).to_csv(OUT / "layer_contribution.csv")
    pd.read_csv(SNF5 / "layer_similarity_correlation.csv", index_col=0).to_csv(OUT / "layer_correlation.csv")
    pd.read_csv(SNF5 / "snf_convergence.csv").to_csv(OUT / "convergence.csv", index=False)
    pd.read_csv(SNF5 / "snf_parameter_sensitivity.csv").to_csv(OUT / "parameter_sensitivity.csv", index=False)
    (OUT / "snf_parameters.json").write_text((SNF5 / "snf_parameters.json").read_text())

    print("Done. Files written to", OUT)
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name:28s} {p.stat().st_size / 1024:8.0f} KB")


if __name__ == "__main__":
    main()