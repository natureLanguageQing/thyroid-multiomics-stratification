# External Independent Cohort Validation & Publication Figures Report

## 1. Independent GEO PDTC/ATC Bulk Cohort Validation (Affymetrix GPL570)

| Cohort | Description | Groups (n) | Kruskal-Wallis p (`dediff_axis`) | Key Pairwise Comparison | Mann-Whitney p | ROC-AUC (`dediff_axis`) | ROC-AUC (`-TDS16`) |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `GSE33630` | Normal (45) + PTC (49) + ATC (11) | Normal=45, PTC=49, ATC=11 | 1.71e-15 | ATC vs PTC | 2.07e-07 | **0.9926** | 0.9889 |
| `GSE65144` | Normal (13) + ATC (12) | Normal=13, ATC=12 | 2.21e-05 | ATC vs Normal | 1.25e-05 | **1.0000** | 1.0000 |
| `GSE76039` | PDTC (17) + ATC (20) [Landa et al. JCI 2016] | ATC=20 | nan | N/A | nan | **nan** | nan |
| `GSE53157` | Normal / PTC / FTC / PDTC (n=27) | Normal=3, PTC=7, PDTC=5 | 3.08e-02 | PDTC vs PTC | 7.35e-01 | **0.4000** | 0.4000 |

## 2. TCGA-THCA Out-of-Fold Kaplan-Meier Risk Stratification

| Model | High vs Low Split | Log-Rank $\chi^2$ | Log-Rank p-value |
| :--- | :---: | :---: | :---: |
| `03_clin_all3_scrna_cox` | 252 / 252 | 27.804 | **1.34e-07** |
| `04_scpath_resnet_gnn_all3` | 252 / 252 | 19.026 | **1.29e-05** |

## 3. Generated Publication Figures (`results/figures/`, 300 DPI)
- `Fig1_km_risk_stratification.png`: Pooled OOF Kaplan-Meier PFI curves + Log-Rank test + Numbers-at-Risk
- `Fig2_pfi_roc_and_calibration.png`: 1/3/5-year IPCW time-dependent AUC + 5-year KM survival calibration
- `Fig3_lnm_roc_and_calibration.png`: Multi-model LNM ROC curves + 8-bin reliability diagram
- `Fig4_ablation_and_pathways.png`: Multi-cohort scRNA ablation ladder (95% CI) + Top-12 biological pathways
- `Fig5_external_dediff_validation.png`: External independent GEO validation across 4 PDTC/ATC cohorts
