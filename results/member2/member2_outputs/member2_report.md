# Member 2 — RNA & Protein Preprocessing Report

## Input
- 705 aligned rows, based on Member 1's synthetic row IDs (original patient identifiers require confirmation).
- RNA: 604 features; Protein: 223 features.

## Methods
- Numeric, finite-value, unique-column and patient-order checks.
- Median imputation only where missing; removal of all-missing features.
- IQR-based outlier assessment; no automatic removal of potentially meaningful biological values.
- Removal of constant and exactly duplicated feature vectors.
- No additional log transform: original source transformation/normalization not yet verified.
- Independent feature-wise StandardScaler for RNA and Protein.
- PCA plots for QC only, not used in exported data.

## Results
modality  input_features  output_features  missing_imputed  all_missing_dropped  constant_dropped  duplicate_dropped                   transform        scaling
     RNA             604              604                0                    0                 0                  0 No additional log transform StandardScaler
 Protein             223              223                0                    0                 0                  0 No additional log transform StandardScaler

## Downstream handoff
- `rna_preprocessed.csv` and `protein_preprocessed.csv` include an `Id` metadata column.
- Member 4 must remove `Id` from feature matrices before similarity calculations and verify alignment with CNV and mutation.
- Clinical columns and `vital.status` were not included in preprocessing or feature selection.

## Limitations / outstanding checks
- Confirm source normalization/log status from dataset documentation.
- Verify original patient identities and row order across modalities; sequential `Id` alone is not proof.
- Assess clustering stability and sensitivity to scaling/feature selection downstream.
