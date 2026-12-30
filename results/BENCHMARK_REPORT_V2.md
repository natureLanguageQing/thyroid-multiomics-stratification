# Real TCGA-THCA + GSE193581 Benchmark Report (v2: Clinical Floor + Inner-CV Tuned Baselines + scPath-ResNet)

## 1. Cohort & Protocol
- **Patients (N)**: `504` | **Harmonized PFI Events**: `52` | **LNM Labeled**: `454` (N1+ = `224`)
- **Validation**: `5-fold x 3-repeat` leak-free stratified CV; inner-CV `alpha`/`C` tuning for linear baselines; strictly in-fold 15% early stopping for `scPath-ResNet`.

## 2. 15-Fold CV Results (Mean ± SD)

| Experiment | Modalities | PFI C-index | IPCW td-AUC | IBS (↓) | Surv ECE (↓) | LNM AUC | LNM ECE (↓) | Dediff r |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `00_clinical_only_cox` | `clinical_only` | 0.6622 ± 0.0589 | 0.6759 | 0.0946 | 0.0620 | 0.7415 ± 0.0545 | 0.1117 | 0.2590 |
| `01_clinical_plus_scrna_cox_tuned` | `scrna_state` | 0.6778 ± 0.0723 | 0.6785 | 0.0951 | 0.0581 | 0.8087 ± 0.0284 | 0.1130 | 0.9891 |
| `02_rna_only_cox_tuned` | `rna` | 0.5422 ± 0.0618 | 0.5234 | 0.1551 | 0.1273 | 0.7436 ± 0.0404 | 0.1889 | 0.9874 |
| `04_scpath_resnet_gnn` | `rna+cnv+snv+scrna_state` | 0.6643 ± 0.0874 | 0.6643 | 0.0950 | 0.0638 | 0.7722 ± 0.0485 | 0.1098 | 0.9509 |
| `05_scpath_resnet_transformer` | `rna+cnv+snv+scrna_state` | 0.6625 ± 0.0878 | 0.6649 | 0.0948 | 0.0587 | 0.7721 ± 0.0486 | 0.1141 | 0.9517 |

## 3. Repeat-0 Pooled OOF Metrics (with Bootstrap 95% CI for PFI C-index)

| Experiment | OOF C-index (95% CI) | OOF IBS (↓) | OOF Surv ECE (↓) | OOF LNM AUC | OOF LNM ECE (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `00_clinical_only_cox` | 0.6511 (0.5692–0.7156) | 0.0948 | 0.0302 | 0.7301 | 0.0320 |
| `01_clinical_plus_scrna_cox_tuned` | 0.6997 (0.6242–0.7678) | 0.0912 | 0.0315 | 0.8004 | 0.0728 |
| `02_rna_only_cox_tuned` | 0.5700 (0.4841–0.6526) | 0.1060 | 0.0662 | 0.7501 | 0.1401 |
| `04_scpath_resnet_gnn` | 0.6843 (0.6144–0.7456) | 0.0935 | 0.0304 | 0.7729 | 0.0608 |
| `05_scpath_resnet_transformer` | 0.6860 (0.6209–0.7448) | 0.0935 | 0.0311 | 0.7727 | 0.0639 |

## 4. scPath-ResNet Residual Gates & Top-15 Biological Pathways

### `04_scpath_resnet_gnn` (Mean Learned Residual Gates: `{'risk': -0.0012, 'lnm': 0.0042, 'dediff': 0.0121}`)
| Rank | Pathway | Mean Attention Weight |
| :---: | :--- | :---: |
| 1 | `THCA_TDS_DIFFERENTIATION` | 0.01109 |
| 2 | `HALLMARK_KRAS_Signaling_Dn` | 0.01057 |
| 3 | `HALLMARK_Estrogen_Response_Early` | 0.01050 |
| 4 | `HALLMARK_Estrogen_Response_Late` | 0.01040 |
| 5 | `KEGG_Hippo_signaling_pathway` | 0.01036 |
| 6 | `HALLMARK_Epithelial_Mesenchymal_Transition` | 0.01035 |
| 7 | `HALLMARK_Bile_Acid_Metabolism` | 0.01035 |
| 8 | `HALLMARK_Hypoxia` | 0.01033 |
| 9 | `KEGG_Hepatocellular_carcinoma` | 0.01028 |
| 10 | `HALLMARK_p53_Pathway` | 0.01028 |
| 11 | `HALLMARK_Unfolded_Protein_Response` | 0.01027 |
| 12 | `KEGG_Wnt_signaling_pathway` | 0.01027 |
| 13 | `HALLMARK_mTORC1_Signaling` | 0.01027 |
| 14 | `KEGG_Ras_signaling_pathway` | 0.01027 |
| 15 | `KEGG_Axon_guidance` | 0.01027 |

### `05_scpath_resnet_transformer` (Mean Learned Residual Gates: `{'risk': 0.0004, 'lnm': 0.0021, 'dediff': -0.0016}`)
| Rank | Pathway | Mean Attention Weight |
| :---: | :--- | :---: |
| 1 | `HALLMARK_Epithelial_Mesenchymal_Transition` | 0.01162 |
| 2 | `KEGG_Pathways_in_cancer` | 0.01126 |
| 3 | `KEGG_Neuroactive_ligand-receptor_interaction` | 0.01100 |
| 4 | `HALLMARK_Myogenesis` | 0.01073 |
| 5 | `THCA_TDS_DIFFERENTIATION` | 0.01070 |
| 6 | `HALLMARK_KRAS_Signaling_Dn` | 0.01059 |
| 7 | `HALLMARK_TNF-alpha_Signaling_via_NF-kB` | 0.01055 |
| 8 | `HALLMARK_KRAS_Signaling_Up` | 0.01051 |
| 9 | `KEGG_MicroRNAs_in_cancer` | 0.01051 |
| 10 | `HALLMARK_Estrogen_Response_Late` | 0.01051 |
| 11 | `KEGG_Cytokine-cytokine_receptor_interaction` | 0.01051 |
| 12 | `KEGG_Chemical_carcinogenesis` | 0.01051 |
| 13 | `HALLMARK_G2-M_Checkpoint` | 0.01050 |
| 14 | `KEGG_Wnt_signaling_pathway` | 0.01047 |
| 15 | `HALLMARK_Apoptosis` | 0.01047 |
