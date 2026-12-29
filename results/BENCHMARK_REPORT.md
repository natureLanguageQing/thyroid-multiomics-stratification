# Real TCGA-THCA + GSE193581 Multi-Omics Benchmark Report

## 1. Real Cohort Summary
- **Patients (N)**: `504`
- **PFI Events (TCGA-CDR Harmonized)**: `52` (`0.1032`)
- **LNM Labeled (N0 vs N1+)**: `454` (N1+ = `224`)
- **Modality Observed Counts**: `{'rna': 504, 'cnv': 489, 'snv': 487, 'scrna_state': 504}`
- **Modality Feature Dims**: `{'rna': 4003, 'cnv': 4003, 'snv': 119, 'scrna_state': 19}`
- **Biological Pathways (Hallmark + Top KEGG + THCA Core)**: `99`
- **scRNA Bridge (`GSE193581`)**: `{'gse193581_states_kept': 8, 'gse193581_signature_genes': 359, 'scrna_feature_dim': 19}`
- **Validation Scheme**: `5-fold x 3-repeat` leak-free stratified CV (strict in-fold preprocessing)

## 2. Ablation Ladder Results (Mean ± SD across CV Folds)

| Experiment | Modalities | PFI C-index | IPCW td-AUC | IBS (↓) | Surv ECE (↓) | LNM AUC | LNM ECE (↓) | Dediff r |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_clinical_plus_scrna_cox` | `scrna_state` | 0.6959 ± 0.0429 | 0.7042 | 0.0935 | 0.0631 | 0.7991 ± 0.0307 | 0.1064 | 0.9891 |
| `02_rna_only_cox` | `rna` | 0.5092 ± 0.0680 | 0.4709 | 0.2033 | 0.1780 | 0.7524 ± 0.0443 | 0.1381 | 0.9874 |
| `03_multiomics_cox_lasso` | `rna+cnv+snv+scrna_state` | 0.5133 ± 0.0717 | 0.4791 | 0.1961 | 0.1767 | 0.7571 ± 0.0381 | 0.1307 | 0.9868 |
| `04_pathway_transformer_no_scrna` | `rna+cnv+snv` | 0.6298 ± 0.0860 | 0.6192 | 0.1067 | 0.0841 | 0.7807 ± 0.0321 | 0.1250 | 0.7261 |
| `05_pathway_transformer_full` | `rna+cnv+snv+scrna_state` | 0.6457 ± 0.0670 | 0.6423 | 0.1076 | 0.0761 | 0.7871 ± 0.0386 | 0.1187 | 0.8496 |
| `06_pathway_gnn_full` | `rna+cnv+snv+scrna_state` | 0.6468 ± 0.0776 | 0.6425 | 0.1008 | 0.0669 | 0.7853 ± 0.0374 | 0.1121 | 0.8015 |

## 3. Repeat-0 Pooled Out-of-Fold (OOF) Metrics

| Experiment | OOF C-index | OOF IBS (↓) | OOF Surv ECE (↓) | OOF LNM AUC | OOF LNM ECE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01_clinical_plus_scrna_cox` | 0.7057 | 0.0914 | 0.0377 | 0.7895 | 0.0648 |
| `02_rna_only_cox` | 0.5419 | 0.1903 | 0.1670 | 0.7601 | 0.0897 |
| `03_multiomics_cox_lasso` | 0.5592 | 0.1763 | 0.1594 | 0.7643 | 0.0733 |
| `04_pathway_transformer_no_scrna` | 0.6212 | 0.1067 | 0.0585 | 0.7693 | 0.0919 |
| `05_pathway_transformer_full` | 0.6503 | 0.0972 | 0.0290 | 0.7909 | 0.0657 |
| `06_pathway_gnn_full` | 0.6335 | 0.1003 | 0.0457 | 0.7750 | 0.0611 |
