# CNV and Somatic Mutation Preprocessing Methods

## Inputs and alignment
- Input: `data.csv` (705 rows); no `data/raw/` directory, validated Member 1 `patient_index`, or modality list files were present in this repository.
- Row keys: `source_row_000001` through `source_row_000705`, generated from source row order. They preserve order but are not patient identifiers and do not establish cross-file identity. Replace with Member 1's validated patient IDs before Member 4 uses these matrices for fusion.
- Clinical/outcome columns were excluded by selecting only `cn_` and `mu_` features.

## Original encoding and final representation
- CNV: 860 numeric features; observed encoding classified as **discrete GISTIC-like threshold scores**. Values observed: `[-2, -1, 0, 1, 2]`. Final retained features: 860. Discrete ordinal states were preserved without z-score scaling.
- Somatic mutation: 249 numeric features; observed encoding classified as **binary 0/1**. Final representation is binary presence (`0` wild type / no detected mutation; `1` mutated). No z-score normalization was applied.

## Filtering and missing-value rules
- Drop features with **more than 20% missing values**; then remove entirely missing features and constant features.
- Remaining discrete CNV missing values: per-feature mode. Continuous CNV: per-feature median.
- Mutation missing calls: imputed as 0 (no detected mutation), then count values if present are recoded as presence (`>0`); categorical encodings in the notebook map explicit WT/negative labels to 0 and other nonmissing labels to 1.
- Mutation ultra-sparse filter: remove genes mutated in **less than 1%** of patients (strict prevalence `< 0.01`). This conservative dimension reduction is logged in notebook execution.
- This dataset had 0 missing CNV cells and 0 missing mutation cells in the raw source.

## Results
- CNV: (705, 860) -> (705, 860); constant features removed: 0; >20%-missing removed: 0.
- Mutation: (705, 249) -> (705, 249); rare `<1%` removed: 0; constant features removed: 0; >20%-missing removed: 0.
- Both matrices use identical source-row order; final matrices contain no NaN or infinite values.

## Member 4 distance recommendations
- Binary mutation: Jaccard distance is suitable for sparse presence/absence; Hamming is another option when shared wild-type calls should count equally.
- Discrete ordinal CNV: Manhattan or Euclidean distance on the preserved `-2..2` states.
- Continuous CNV ratios: robust-scaled values with Euclidean or Manhattan distance.
