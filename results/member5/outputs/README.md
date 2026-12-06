# Member 5 — Clustering, Evaluation & Biological Interpretation

## Status
| Item | Status |
|---|---|
| Member 1/2 RNA & protein preprocessing | **Executed** (the notebook's own code cells, unchanged) -> `member2_outputs/{rna,protein}_preprocessed.csv` |
| Four-modality SNF | **Implemented and run** (`04b`, `snf_utils.py`) -> `snf_outputs/` — **Member 4 should review the parameters** |
| Clustering, stability, clinical, biomarkers on the fused matrix | **Done and executed** -> this folder (`run_mode = FINAL`) |
| Patient identity (TCGA barcodes) | **NOT verifiable** from the files — see REPORT |
| `PRELIMINARY_cnv_mutation_only/` | Earlier two-modality pipeline test (mean of CNV and mutation networks, not SNF). Kept for transparency; **not a result**. |

**Read `REPORT_Member5.md` for methods, results and limitations.**

## Run order (from `notebooks/`, files from this package placed in the repo)
1. `pip install -r requirements.txt`
2. Member 1/2 notebook (`DEPI_1_and_2_Complete.ipynb`, skip the Colab upload cell, put `data.csv` and `brca_data_w_subtypes.csv` in the working directory) -> `member2_outputs/`. Already provided here.
3. `03_cnv_mutation_preprocessing.ipynb` -> `data/processed/cnv_clean.csv`, `mutation_clean.csv`. Already in the repo.
4. `04b_SNF_Member5_completed.ipynb` (~40 s) -> `snf_outputs/`
5. `05_Member5_Clustering.ipynb` (~35 s) -> cluster assignments, evaluation, stability, figures
6. `06_Member5_Biological_Analysis.ipynb` (~15 s) -> clinical and biomarker tables, figures
`snf_utils.py` and `member5_utils.py` must be in `notebooks/`. The notebooks are stored without outputs; every cell was executed to verify them, outside Jupyter.
Notebook 05 uses `member4_outputs/*fused*.npy` if Member 4 provides one, otherwise `snf_outputs/fused_similarity_matrix.npy`; if neither exists it falls back to the PRELIMINARY mode.

## Files here
`cluster_assignments.csv` (Patient_Index, Patient_ID, Cluster) · `clustering_evaluation.csv` · `cluster_stability.csv` · `cluster_stability_by_K.csv` · `clinical_analysis.csv` · `biomarker_results.csv` (all 1,936 tested features, q-values, effect sizes, direction, `used_to_build_clusters`) · `top_{rna,protein,cnv,mutation}_candidates.csv` · `matrix_validation.csv` · `alignment_checks.csv` · `figures/`
