# Real TCGA-THCA + Multi-Cohort scRNA Bridge Benchmark Report (v3: GSE193581 + GSE232237 + GSE184362)

## 1. Multi-Cohort Single-Cell Bridge Summary
- **TCGA-THCA Bulk**: `N = 504` | **Harmonized PFI Events**: `52` | **LNM Labeled**: `454` (N1+ = `224`)
- **scRNA Cohort 1 (`GSE193581`, Normal/PTC/ATC)**: `19` features (NNLS cell-state proportions + curated states + ATC-vs-NORM axis)
- **scRNA Cohort 2 (`GSE232237`, PTC/ATC)**: `3` features (`{'n_ptc': 7, 'n_atc': 5, 'genes_overlap': 3968}`)
- **scRNA Cohort 3 (`GSE184362`, Primary/Para/LNM/Distant-Met)**: `9` features (`{'n_primary_t': 7, 'n_para_p': 6, 'n_ln_met': 8, 'n_distant_sc': 2, 'genes_overlap': 3861}`)
- **Total Zero-Leakage scRNA Bridge Dim**: `31` features

## 2. 15-Fold Stratified CV Results (Mean ± SD)

| Experiment | Modalities | PFI C-index | IPCW td-AUC | IBS (↓) | Surv ECE (↓) | LNM AUC | LNM ECE (↓) | Dediff r |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_clinical_only` | `clinical_only` | 0.6622 ± 0.0589 | 0.6759 | 0.0946 | 0.0620 | 0.7415 ± 0.0545 | 0.1117 | 0.2590 |
| `01_clin_gse193581` | `scrna_gse193581` | 0.6778 ± 0.0723 | 0.6785 | 0.0951 | 0.0581 | 0.8087 ± 0.0284 | 0.1130 | 0.9891 |
| `02_clin_gse193581_gse232237` | `scrna_gse193581+scrna_gse232237` | 0.6704 ± 0.0689 | 0.6717 | 0.0958 | 0.0623 | 0.8187 ± 0.0239 | 0.1041 | 0.9898 |
| `03_clin_all3_scrna_cox` | `scrna_state` | 0.6892 ± 0.0623 | 0.6916 | 0.0949 | 0.0609 | 0.8209 ± 0.0257 | 0.1017 | 0.9905 |
| `04_scpath_resnet_gnn_all3` | `rna+cnv+snv+scrna_state` | 0.6697 ± 0.0877 | 0.6719 | 0.0941 | 0.0552 | 0.7679 ± 0.0540 | 0.1071 | 0.9405 |

## 3. Repeat-0 Pooled OOF Metrics (with Bootstrap 95% CI)

| Experiment | OOF C-index (95% CI) | OOF IBS (↓) | OOF Surv ECE (↓) | OOF LNM AUC | OOF LNM ECE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `00_clinical_only` | 0.6511 (0.5692–0.7156) | 0.0948 | 0.0302 | 0.7301 | 0.0320 |
| `01_clin_gse193581` | 0.6997 (0.6242–0.7678) | 0.0912 | 0.0315 | 0.8004 | 0.0728 |
| `02_clin_gse193581_gse232237` | 0.6925 (0.6217–0.7618) | 0.0928 | 0.0364 | 0.8141 | 0.0472 |
| `03_clin_all3_scrna_cox` | 0.6995 (0.6312–0.7691) | 0.0916 | 0.0190 | 0.8183 | 0.0461 |
| `04_scpath_resnet_gnn_all3` | 0.6897 (0.6239–0.7517) | 0.0930 | 0.0296 | 0.7997 | 0.0359 |

## 4. Paired Bootstrap ΔC-index Tests (Repeat-0 OOF, 500 resamples)

| Comparison | Mean ΔC-index | 95% CI | One-sided p (A ≤ B) |
| :--- | :---: | :---: | :---: |
| `01_clin_gse193581_vs_00_clinical_only` | +0.0490 | [-0.0203, +0.1192] | 0.0940 |
| `02_clin_gse193581_gse232237_vs_00_clinical_only` | +0.0418 | [-0.0249, +0.1105] | 0.1100 |
| `03_clin_all3_scrna_cox_vs_00_clinical_only` | +0.0488 | [-0.0169, +0.1129] | 0.0800 |
| `04_scpath_resnet_gnn_all3_vs_00_clinical_only` | +0.0375 | [-0.0354, +0.1092] | 0.1640 |
| `03_all3_vs_01_gse193581` | -0.0002 | [-0.0357, +0.0343] | 0.5060 |
