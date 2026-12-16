# Onco Fusion: Multi-Omics Breast Cancer Stratification

Unsupervised stratification of 705 breast cancer patients using **Similarity Network Fusion (SNF)** and **spectral clustering** across four omics layers, with an interactive Dash dashboard. Built by a team in the DEPI / AMIT Data Science track.

> **Exploratory research only.** The clusters are not diagnoses and no biomarker here is clinically validated.

## Overview

| Modality | Features | Preprocessing | Distance |
|---|---|---|---|
| RNA expression | 604 | Feature-wise z-score | Euclidean |
| Protein abundance (RPPA) | 223 | Feature-wise z-score | Euclidean |
| Copy number (CNV) | 860 | Discrete states −2 to 2, kept as is | Manhattan |
| Somatic mutation | 249 | Binary 0/1, kept as is | Jaccard |

Clinical variables (ER, PR, HER2, histological type, vital status) are **not used to build the clusters**. They are compared with them afterwards.

```mermaid
flowchart LR
    A[Raw cohort tables] --> B[Type-aware preprocessing]
    B --> C[Four affinity networks]
    C --> D[SNF cross-diffusion]
    D --> E[Spectral clustering]
    E --> F[Clinical and biomarker analysis]
    F --> G[Dashboard]
```

## Key results

Two clusters were selected (K = 2): **Cluster 1** with 162 patients (23%) and **Cluster 2** with 543 patients (77%).

| Evaluation | Value |
|---|---|
| Eigengap at K = 2 (K = 3) | 0.171 (0.066) |
| ARI across 20 random seeds | 1.00 |
| Mean ARI across 30 subsamples of 80% | 0.97 |
| Distance silhouette | 0.044 |

The partition is reproducible, but the low silhouette shows that patients form a **continuum rather than well-separated groups**.

![Fused similarity matrix ordered by cluster](results/figures/member5/cluster_heatmap.png)

### Clinical associations

| Variable | Cramér's V | BH q-value | Finding |
|---|---|---|---|
| ER status | 0.82 | 7e-82 | ER+ in 12% of Cluster 1 and 95% of Cluster 2 |
| PR status | 0.66 | 1e-53 | PR+ in 8% of Cluster 1 and 82% of Cluster 2 |
| Histological type | 0.23 | 3e-9 | Lobular in 2.5% of Cluster 1 and 23% of Cluster 2 |
| HER2 status | 0.03 | 0.67 | No association |
| Vital status | 0.006 | 0.87 | No association |

ESR1, PGR and ER-alpha are among the input features, so the ER/PR association is not independent validation.

### Candidate biomarkers

- **Higher in Cluster 1:** ASNS, Cyclin E1, FoxM1 and Cyclin B1 proteins; TP53 mutations (78% of the cluster).
- **Higher in Cluster 2:** ESR1, AGR3, FSIP1, NAT1, TFF1 and PGR RNA; ER-alpha, INPP4B, GATA3, Bcl-2 and AR proteins; PIK3CA, GATA3 and CDH1 mutations.

Features significant at BH q < 0.05: RNA 527/604, protein 153/223, CNV 683/860, mutation 8/249. These are **descriptive**, because the same features helped define the clusters. Rank them by effect size, not p-value.

## Method

1. **Data understanding (Member 1).** Quality audit, column renaming, modality split and data dictionary.
2. **RNA and protein preprocessing (Member 2).** Missing-value, duplicate and outlier checks, then z-scoring. No extra log transform, since the source normalization is unconfirmed.
3. **CNV and mutation preprocessing (Member 3).** Encoding inspection, filtering and export of clean matrices.
4. **Patient networks (Member 4).** Standalone CNV and mutation k-NN networks (K = 10) with structure and K-sensitivity analysis. These are separate from the affinities used inside SNF.
5. **Fusion, clustering and interpretation (Member 5).** SNF with 20 neighbours, μ = 0.5 and 20 iterations, then spectral clustering for K = 2 to 10, stability tests, clinical tests and biomarker tests.
6. **Dashboard (Member 6).** Interactive exploration of the results.

SNF is implemented in `src/snf_utils.py` following Wang et al., *Nature Methods*, 2014.

### Robustness

- SNF iterations (10, 20, 30) give identical results at K = 2. Across the neighbour and μ settings tested, ARI against the default stays between 0.92 and 0.96.
- At K = 3, a single RNA network agrees with the fused result at ARI 0.31, protein at 0.22, CNV at 0.02 and mutation at 0.004. RNA and protein drive most of the structure.
- The K = 2 boundary is sensitive to the label assignment method and graph sparsification (ARI 0.72 to 0.92).

## Repository structure

```
.
├── data/
│   ├── raw/                  data.csv, brca_data_w_subtypes.csv
│   └── processed/            cleaned CNV and mutation matrices, QC tables, method notes
├── notebooks/
│   ├── member1/, member2/    identical combined notebook for data audit and RNA/protein preprocessing
│   ├── member3/              CNV and mutation preprocessing
│   ├── member4/              patient similarity networks
│   └── member5/              SNF (04b), clustering (05), biological analysis (06)
├── src/                      snf_utils.py, member5_utils.py
├── results/
│   ├── member2/              preprocessed RNA and protein matrices, QC report
│   ├── member4/              network matrices, statistics and figures
│   ├── snf/                  affinity and fused matrices, sensitivity tables
│   ├── member5/              cluster assignments, evaluation, biomarkers, report
│   └── figures/member5/      final plots
├── dashboard/                Dash application with its own bundled data
└── Onco Fusion Presentation.pptx
```

## Run the dashboard

Requires Python 3.10 or newer. The app uses the data in `dashboard/data/`, so no notebooks need to be run.

```bash
git clone https://github.com/mennah29/DEPI5_AMIT_data_science.git
cd DEPI5_AMIT_data_science/dashboard
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:8050>. The tabs are Overview, Networks, Clusters, Clinical, Biomarkers, Patient explorer, and Methods & limits.

## Reproduce SNF, clustering and analysis

The notebooks expect a flat working layout. Run these commands in Bash (Git Bash on Windows) from the repository root, on a **separate clone** so the original files stay untouched.

```bash
pip install -r notebooks/member5/requirements.txt

cp data/raw/*.csv .
cp notebooks/member5/*.ipynb src/*.py notebooks/
cp -r results/member2/member2_outputs notebooks/

cd notebooks
for nb in 04b_SNF_Member5_completed 05_Member5_Clustering 06_Member5_Biological_Analysis; do
  jupyter nbconvert --to notebook --execute --inplace "$nb.ipynb"
done
cd ..
```

Outputs are written to `notebooks/snf_outputs/` and `notebooks/member5_outputs/`.

To rebuild the dashboard data from those outputs, continue with:

```bash
pip install -r dashboard/requirements.txt
mkdir -p rebuild/Member5_executed/notebooks
cp brca_data_w_subtypes.csv rebuild/
cp -r notebooks/member5_outputs notebooks/snf_outputs rebuild/Member5_executed/notebooks/
cp -r notebooks/snf_outputs rebuild/snf_outputs
python dashboard/prepare_data.py rebuild
```

The earlier notebooks (Members 1 to 4) are kept as a record of the work, and their main outputs are already committed. They contain a Google Colab upload step or local Windows paths, so they are not part of the commands above.

## Limitations

- **Patient identity is unverified.** Rows are identified by position (`source_row_000001` onward), not TCGA barcodes. Layers are aligned within the source table, but cannot be linked to external records.
- **RNA and protein source normalization is unconfirmed.**
- **No external validation**, replication or treatment-response modelling.
- **Cluster number is not certain.** Silhouette is weak, and K ≥ 4 was excluded by a chosen rule requiring every cluster to hold at least 5% of patients.
- **SNF parameters were fixed in advance** and checked for sensitivity, not optimized.
- **13 patients have no retained mutation**, which may reflect a true absence or incomplete coverage.

## Next steps

- Recover and verify the original TCGA barcodes and survival data.
- Validate the candidate biomarkers in an independent cohort such as METABRIC.

## Team

Menna Ashraf, Kareem Hawash, Menna Sayed, Eslam Emad, Seif Hussein and Hoda Hussein.

## Further reading

- [Clustering and biology report](results/member5/outputs/REPORT_Member5.md)
- [RNA and protein preprocessing report](results/member2/member2_outputs/member2_report.md)
- [CNV and mutation methods](data/processed/cnv_mutation_methods.md)
- [Dashboard guide](dashboard/README.md)
