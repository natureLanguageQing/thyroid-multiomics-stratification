# Research Plan: Single-Cell Informed Multi-Omics Integration & Risk Stratification in Thyroid Carcinoma (Direction 4)

> **Date**: 2026-12-29  
> **Workspace**: `/Users/yanguangqing/.gemini/antigravity/scratch/thyroid-multiomics-stratification`  
> **Stage**: Phase 0 Complete — Metadata Audit, Literature Benchmark Synthesis, Code Skeleton & Smoke Validation

---

## 1. Scientific Problem & Clinical Endpoints

Thyroid carcinoma exhibits extreme prognostic heterogeneity: most papillary thyroid carcinomas (PTCs) are indolent, yet a clinically critical subset suffers **lymph node metastasis (LNM)**, **structural recurrence/progression**, or **dedifferentiation** toward lethal poorly differentiated / anaplastic thyroid carcinoma (PDTC/ATC).

Live inspection of **TCGA-THCA (`N = 507`)** reveals a foundational statistical constraint that dictates endpoint selection:

| Endpoint | Source / Definition | Observed Counts (`N = 507`) | Suitability |
| :--- | :--- | :--- | :--- |
| **OS (Overall Survival)** | Vital status = Dead | **16 deaths / 491 alive (3.16%)** | **Unsuitable as primary endpoint** (extreme events-per-variable scarcity; severe overfitting risk). |
| **PFI (Progression-Free Interval)** | Harmonized TCGA-CDR ([Liu et al., *Cell* 2018](https://pubmed.ncbi.nlm.nih.gov/29625055/)); GDC follow-up proxy | **50 follow-up progression `"Yes"`** (40 w/ progression days in GDC JSON; **54 events** in provisional prog+death proxy) | **Primary survival endpoint** (must replace proxy with harmonized TCGA-CDR S1 table before final modeling). |
| **LNM (Lymph Node Metastasis)** | Primary thyroid `ajcc_pathologic_n` | **N0 = 231 (45.6%)**, **N1+ = 226 (44.6%: N1a=93, N1b=75, N1=58)**, **NX = 50 (9.9%)** | **Primary classification endpoint** (`n = 457` cleanly labeled, nearly 1:1 balanced!). |
| **Dedifferentiation Score** | 16-gene TDS ([TCGA, *Cell* 2014](https://pubmed.ncbi.nlm.nih.gov/25417114/)) + scRNA Normal→PTC→ATC trajectory projection | Continuous score computable for all 505 RNA-seq tumor cases; validated externally on ATC/PDTC cohorts | **Secondary / auxiliary multi-task target** (bridges PTC-only TCGA-THCA to true ATC biology; **0 ATC cases** exist in TCGA-THCA). |

**Critical TCGA-THCA Data Hygiene Pitfall Caught Early**:
- **76 of 507 TCGA-THCA cases** have multiple `diagnoses[]` records in the GDC API due to prior/synchronous malignancies (lymphoma, astrocytoma, basal cell carcinoma, etc.). Selecting `diagnoses[0]` silently corrupts staging/histology and introduces 41 spurious missing `ajcc_pathologic_n` entries.
- Our parser (`src/thca_multiomics/data/preprocessing.py::extract_primary_thyroid_clinical`) explicitly filters `diagnosis_is_primary_disease == True` (with thyroid organ fallback), restoring exact `0`-missing `ajcc_pathologic_n` counts (`N0=231, N1+=226, NX=50`).

**Recommended Multi-Task Endpoint Strategy**:
1. **Primary survival task**: PFI (evaluated via Harrell's C-index, IPCW 1y/3y/5y time-dependent AUC, IBS, and KM-based Survival ECE).
2. **Primary balanced classification task**: Pathologic LNM (N0 vs N1+, `n=457`; optional secondary subgroup analysis: N1b lateral metastasis `n=75` vs N0 `n=231`, and PTC-with- vs without-thyroiditis per `PMID:41789084`).
3. **Auxiliary continuous biological task**: Thyroid Dedifferentiation Axis (`TDS-16` + scRNA-derived Normal→PTC→ATC trajectory projection).

---

## 2. Verified Public Datasets & Recommended Combination

### 2.1 Bulk Multi-Omics: `TCGA-THCA` (NCI GDC Open-Access, Verified 2026-12-29)

| Modality | Workflow / Format | Files | Primary Tumor Cases | Total Size | Stage-1 Action |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **RNA-seq** | `STAR - Counts` (TSV) | 572 (505 PT, 59 N, 8 Met) | 505 | **2,313.89 MB (2.26 GiB)** | **Script only (>2 GB gate)**; manifest saved |
| **CNV (Gene-Level)** | `ASCAT3` (TSV) *(rec.)* | 493 | 492 | **1,619.94 MB (1.58 GiB)** | Recommended single workflow (skip redundant 4-workflow 4.79 GiB download) |
| **CNV (Gene-Level)** | `ASCAT2` / `ABSOLUTE LiftOver` | 505 / 482 | 498 / 475 | 1,660.02 / 1,578.74 MB | Alternative only (ASCAT2 gives 479 overlap vs ASCAT3 475) |
| **CNV (Segment)** | `Masked Copy Number Segment` (DNAcopy TXT) | 1,025 | 505 | **4.15 MB** | Safe lightweight download |
| **SNV (Somatic)** | `Masked Somatic Mutation` (MAF) | 498 | 490 | **3.01 MB** | Safe lightweight download |
| **Clinical BCR XML** | BCR XML | 507 | — | **25.09 MB** | Safe lightweight download + **TCGA-CDR S1** |
| **miRNA / RPPA** | BCGSC / RPPA TSV | 573 / 381 | 506 / 377 | 27.51 / 8.01 MB | Optional low-cost ablation modalities |
| **DNA Methylation** | `SeSAMe Beta` (TXT) | 571 | 507 | **7,173.96 MB (7.01 GiB)** | **Defer** (too heavy for 17 GiB free local disk) |

- **Exact 3-Omics Primary Tumor Overlap**: `RNA-seq + CNV (ASCAT2) + SNV = 479 patients`; `RNA-seq + CNV (ASCAT3) + SNV = 475 patients`.
- **Histology breakdown (primary thyroid)**: classical PTC `354`, follicular variant PTC `106`, columnar/tall-cell PTC `37`, nonencapsulated sclerosing `4`, other follicular/oxyphilic/NOS `6` (**0 ATC**).
- **Space-saving alternative for RNA-seq**: UCSC Xena Toil / PanCanAtlas consolidated THCA matrix (typically a few hundred MB compressed vs 2.26 GiB raw GDC per-file TSVs); verify gene-ID mapping consistency before substituting.

### 2.2 Single-Cell & Spatial Transcriptomics (GEO, Verified 2026-12-29)

| GEO Accession | Paper / Status | Samples & Deposited Files | Reported Cells | Size (Suppl) | Role in This Study |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`GSE193581`** | Lu et al., *JCI* 2023 ([PMID:37053016](https://pubmed.ncbi.nlm.nih.gov/37053016/)) | 23 scRNA UMI (`6 NORM, 7 PTC, 10 ATC`) + 9 ATC cell line bulk + `celltype_annotation.txt.gz` (405 KB) | — (author annots included) | **181.32 MB** | **Tier 1 (Must-have)**: clean Normal→PTC→ATC dedifferentiation axis + author annotations! |
| **`GSE232237`** | Lee et al., *Nat Commun* 2024 ([PMID:38331894](https://pubmed.ncbi.nlm.nih.gov/38331894/)) | **12 deposited `.count.tsv.gz`** (`7 PTC + 5 ATC`)* | ~92,519 (per PMID:42556131) | **224.00 MB** | **Tier 1 (Must-have)**: independent PTC/ATC validation & mitochondrial one-carbon metabolic states |
| **`GSE184362`** | Pu et al., *Nat Commun* 2021 ([PMID:34663816](https://pubmed.ncbi.nlm.nih.gov/34663816/)) | 23 10x MTX (69 files: `7 T, 6 P, 8 LN, 2 SC`, 11 patients) | **158,577** | **926.00 MB** | **Tier 1 (Must-have)**: PTC primary vs LNM vs distant metastasis TME & malignant states |
| **`GSE250521`** | Public Feb 2025 (*A Spatially Resolved Transcriptome Landscape during Thyroid Cancer Progression*) | 16 Visium ST (`4 N, 4 PTC, 4 LPTC, 4 ATC`) + 9 matched scRNA (`3 N, 3 PTC, 3 LPTC`) | Multi-modal ST+sc | **1,228.81 MB (~1.2 GiB)** | **Tier 2 (High-value add-on)**: spatial niche validation (`SPP1-CD44`, `PI16+ CAF`, `TLS`) |
| **`GSE191288`** | *Front Immunol* 2022 ([PMID:35515000](https://pubmed.ncbi.nlm.nih.gov/35515000/)) | 7 10x `.h5` (`3 bilateral PTC pairs + 1 NT`) | 29,561 | **154.00 MB** | **Tier 2 (Optional)**: bilateral PTC heterogeneity check |
| **`GSE148673`** | Gao et al., *Nat Biotechnol* 2021 ([PMID:33462507](https://pubmed.ncbi.nlm.nih.gov/33462507/)) | 13 multi-cancer UMI (`5 ATC` + 8 breast cancer!) | Multi-cancer | **124.00 MB** (select `--only-atc`) | **Tier 2 (Optional)**: external ATC CNV/CopyKAT validation only |
| `GSE210347` | Pan-cancer CAF ([PMID:36333338](https://pubmed.ncbi.nlm.nih.gov/36333338/)) | `.Rds.gz` | Pan-cancer | 2.4 GiB | **Skip** (oversized & unfocused) |

*\*Verification note*: `GSE232237` GEO summary text mentions "3 normal thyroid, 7 PTC, and 5 ATC", whereas `suppl/filelist.txt` contains exactly 12 count files (`PT3/5/7/8/9/10/12`, `AT9/13/16/17/20`) with no separate normal file. Therefore, Normal thyroid controls for dedifferentiation trajectory alignment must come from `GSE193581` (6 `NORM`) and `GSE184362` (6 para-tumor `P`).

### 2.3 External Bulk Validation Cohorts
- **`GSE53157`** (`n = 27`, [PMID:19809427](https://pubmed.ncbi.nlm.nih.gov/19809427/)): verified PDTC progression microarray cohort.
- **Pending re-check** (timed out during initial GEO query): `GSE33630` (N/PTC/ATC), `GSE65144` (N/ATC), `GSE76039` (PDTC/ATC). Required in Phase 2 to externally verify that the learned dedifferentiation score separates PTC < PDTC < ATC.

### 2.4 Recommended Stage-1 Dataset Combination
- **Bulk core**: `TCGA-THCA` (`RNA-seq` + `ASCAT3` or `ASCAT2` gene-level CNV + `SNV MAF` + `Clinical BCR XML` + `TCGA-CDR S1` harmonized PFI) — **~3.9 GiB raw** (or **<1.8 GiB** if using Xena consolidated RNA-seq + CNV segments/MAF first).
- **Single-cell core (1.33 GiB total)**: **`GSE193581` (181 MB) + `GSE232237` (224 MB) + `GSE184362` (926 MB)**. Covers Normal → PTC → LNM → Distant Met → ATC cleanly within a tight disk budget.
- **Spatial extension (Phase 2, +1.2 GiB)**: **`GSE250521`** for verifying TME niche co-localization (e.g., `SPP1-CD44` and `PI16+ CAF` vs `TLS/GC-B`).

---

## 3. Recent Baseline & SOTA Literature Synthesis (2024–2026)

*(Sources retrieved via PubMed API and web search; note license terms at PubMed/OpenAlex before redistributing paper content.)*

| Work / Method | Year & Venue | ID / Link | Data & Task | Key Architecture | Reported Metrics & Critical Takeaways |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pathformer** | 2024, *Bioinformatics* | [PMID:38741230](https://pubmed.ncbi.nlm.nih.gov/38741230/) | Multi-omics tissue & liquid biopsy; TCGA survival/stage | Pathway-constrained sparse embedding + criss-cross (pathway × modality) Transformer | Beat 18 baselines (+6.3–14.7% F1 survival, +5.1–12% stage, +8.1–13.6% drug response). Motivates sparse pathway tokenization. |
| **SurvPath** | 2024, *CVPR* | Mahmood Lab (web search) | WSI + bulk RNA-seq; 5 TCGA cohorts | Biological pathway tokens fused with histology patches via Transformer | ~0.63–0.64 aggregate C-index on WSI+RNA cohorts; confirms pathway tokens curb overfitting vs gene-level attention. |
| **SurvBoard** | 2025, *Brief Bioinform* | [PMID:41031875](https://pubmed.ncbi.nlm.nih.gov/41031875/) | Standardized 28-dataset multi-omics survival benchmark | Benchmark platform (C-index, IBS, D-calibration, missing modalities) | **Critical reality check**: classical statistical models often outperform deep models, **especially on survival calibration**! Missing-modality inclusion and regularization matter enormously. |
| **CoFormerSurv** | 2026 Jan, *PLoS Comput Biol* | [PMID:41499637](https://pubmed.ncbi.nlm.nih.gov/41499637/) | Multi-omics survival (TCGA/PCAWG) | Inter-omics Transformer + inter-sample graph Transformer + Cox-PH | Outperforms single-Transformer & GCN baselines by modeling both omics crosstalk and sample neighborhood geometry. |
| **DMG-PoE** | 2026 Nov, *Brief Bioinform* | [PMID:42969853](https://pubmed.ncbi.nlm.nih.gov/42969853/) | SurvBoard 10 TCGA cohorts × 7 modalities (missing data) | Dynamic modality graph + uncertainty-aware Product-of-Experts + consistency loss | Best C-index under both complete & missing-augmented regimes; recovers 22/24 cancer-modality masking scenarios. |
| **PathMoG** | 2026, *arXiv* preprint | Preprint (web search) | 10 TCGA cancers (`5,650` pts; RNA+CNV+SNV) | 354 KEGG pathway modules + Hierarchical Omics Modulation GNN | Reported weighted mean C-index ~0.708 across 10 cohorts; strong reference for pathway-modular GNN design. |
| **MLA-GNN (Thyroid)** | 2025 Jul, *Cancers* | [PMID:40723292](https://pubmed.ncbi.nlm.nih.gov/40723292/) | 15 scRNA + 489 TCGA-THCA; DFS | T-cell DEGs + Multi-Level Attention GNN | 1/3/5y AUC: **0.965/0.979/0.949 (train)** vs **0.879/0.804/0.804 (val)**. **Warning**: large train-val gap on a single 8:2 split (~10 events in val!). |
| **OSPTCC (Thyroid)** | 2025 Jul, *CII* | [PMID:40650680](https://pubmed.ncbi.nlm.nih.gov/40650680/) | GSE184362 + 501 TCGA-THCA; PFS | Pseudotime states (PTC1-3) + 34 MCD&PRGs + 7-gene LASSO-Cox | PFS subtype separation `P = 0.044`; reported multivariate `HR = 21.511` — likely inflated by small event count / non-nested selection. |
| **AI Multi-Modal PTC** | 2025 Jan, *Int J Surg* | [PMID:38990290](https://pubmed.ncbi.nlm.nih.gov/38990290/) | Hospital (n=521) + TCGA (n=499); LNM & DFS | WSI + genomics + RNA + scRNA multi-task DL | LNM AUC: **0.86 (train) / 0.84 (val)** — strong realistic target for balanced LNM prediction. |
| **LNM w/ & w/o Thyroiditis** | 2026, *Front Immunol* | [PMID:41789084](https://pubmed.ncbi.nlm.nih.gov/41789084/) | TCGA + GSE184362; LNM | `PI16+` CAF/ECM vs immune programs; 17-gene LASSO/RF/KNN | Highlights biological confounding of coexisting thyroiditis on LNM mechanism. |
| **CitrScore + SPP1-CD44** | 2026 Oct, *Transl Oncol* | [PMID:42556131](https://pubmed.ncbi.nlm.nih.gov/42556131/) | GSE232237 + GSE250521 ST + TCGA-THCA | CopyKAT + regulon + spatial niche co-localization | Provides direct thyroid dedifferentiation & `SPP1-CD44` niche marker priors. |

**Key Research Gap Identified**:
Most thyroid scRNA+TCGA papers stop at *feature selection (DEG → LASSO-Cox)* on a **single 8:2 split**, omitting **calibration (ECE/IBS)**, ignoring **modality incompleteness**, and relying on **PTC-only bulk cohorts** with no principled ATC dedifferentiation transfer. Conversely, pan-cancer pathway-Transformer/GNN papers (`Pathformer`, `PathMoG`, `CoFormerSurv`, `DMG-PoE`) rarely inject **single-cell Normal→PTC→ATC state projections** or **auxiliary balanced LNM/dedifferentiation supervision** to stabilize low-event survival training (~50 PFI events in TCGA-THCA!).

---

## 4. Proposed Model Architecture & Ablation Roadmap

We propose a **Single-Cell State-Informed, Pathway-Constrained Multi-Omics Multi-Task Network (`scPath-MT`)**:

```mermaid
flowchart LR
    subgraph SC["scRNA-seq & ST Reference (GSE193581 + GSE232237 + GSE184362)"]
        A1["Harmony/scVI + CopyKAT + Pseudotime (Normal -> PTC -> ATC)"]
        A2["Cell-State Signatures & NNLS/BayesPrism Bridge"]
        A1 --> A2
    end

    subgraph BULK["TCGA-THCA Multi-Omics (N = 475-507)"]
        B1["RNA-seq (log2 TPM+1)"]
        B2["CNV Gene-Level (ASCAT3)"]
        B3["SNV Binary (MAF)"]
        B4["Missing-Modality Masks"]
    end

    A2 --> T["Sparse Biological Pathway Tokenizer (KEGG/Reactome + THCA Core Modules)"]
    B1 --> T
    B2 --> T
    B3 --> T
    B4 --> T

    T --> F["Backbone Comparison:<br/>1) Criss-Cross Pathway Transformer (Pathformer/SurvPath)<br/>2) Pathway Modular GNN + Inductive kNN Bank (PathMoG/CoFormerSurv)"]
    C["Clinical Covariates (Age, Sex, T, Stage)"] --> H["Gated Precision Fusion + Modality Dropout"]
    F --> H

    H --> O1["Head 1: PFI Cox-PH Hazard (Primary Survival)"]
    H --> O2["Head 2: LNM N0 vs N1+ Logit (Balanced Aux Task)"]
    H --> O3["Head 3: TDS / ATC-Dediff Score (Biological Regularizer)"]
```

**Why this addresses TCGA-THCA's exact bottlenecks**:
1. **Low-event stabilization (~50 PFI events)**: Multi-task supervision from balanced LNM (`457` labeled) + continuous dedifferentiation (`505` samples) prevents the shared representation from collapsing onto noise in ~10 validation events per fold.
2. **Sparsity & interpretability**: Sparse gene→pathway projections (`THCA_TDS_DIFFERENTIATION`, `THCA_MAPK_BRAF_SIGNALING`, `THCA_ONE_CARBON_SGP`, `THCA_P_EMT_INVASION`, `THCA_SPP1_CD44_ECM_NICHE`, `THCA_TLS_GC_B_IMMUNE` + KEGG/Reactome GMT) keep parameter counts small and export pathway/cell-state importance weights.
3. **Missing-modality robustness**: Learnable missing tokens + training-time modality dropout let all `507` patients train instead of dropping to `475` complete-case patients.
4. **Inductive zero-leakage kNN graph**: In `PathwayGNNNet`, test samples attend strictly to the **training-fold embedding bank** (no test-to-test transductive leakage).

**Mandatory Ablation Ladder**:
1. `Clinical-only Cox/LogReg` (floor sanity check)
2. `Single-omics Cox-ElasticNet` (RNA only, CNV only, SNV only, scRNA-state only)
3. `Early-concat Multi-Omics Cox-ElasticNet + LogReg-ElasticNet` (**Statistical Baseline**)
4. `PathwayTransformerNet` (RNA+CNV+SNV vs +scRNA-state; single-task PFI vs multi-task PFI+LNM+dediff; w/ vs w/o modality dropout)
5. `PathwayGNNNet` (pathway graph only vs +inductive sample kNN bank; multi-task vs single-task)
6. **Calibration post-processing**: Temperature scaling (LNM) & Breslow recalibration / shrinkage (PFI) evaluated against SurvBoard's statistical-vs-DL calibration bar.

---

## 5. Leak-Free Validation Protocol

To avoid the pervasive inflation observed in recent thyroid signatures (e.g., single 8:2 splits, full-cohort DEG pre-screening, or global z-scoring):

1. **Patient-level Repeated Stratified Nested CV**:
   - **Outer loop**: `5-fold × 3-repeat` (`15` evaluations per model) stratified jointly by `event × LNM(N0/N1+/NX) × stage` (auto-falling back safely to `event × LNM` or `event` if any cell has `<5` samples).
   - **Inner loop**: `3-fold StratifiedKFold` strictly inside each outer training fold for hyperparameter selection (`alpha`, `C`, `d_model`, `dropout`, `lr`, loss weights).
   - **Hard guardrail**: `assert_no_patient_leakage(patient_ids, train_idx, val_idx)` runs on every fold.
2. **Strict In-Fold Preprocessing**:
   - Variance/MAD gene filtering, SNV frequency threshold, median/IQR robust z-scaling, clipping, and clinical standardization are fit **solely on `train_idx`** via `FoldFeaturePreprocessor`.
   - When computing scRNA-derived cell-state markers, supervised DEGs/scRNA-to-bulk feature selection (`Scissor`, Lasso genes) **must NOT** touch validation patients' clinical labels. Unsupervised biological references (`GSE193581`, `GSE232237`, `GSE184362`) are independent external cohorts and thus zero-leakage relative to TCGA-THCA!
3. **Unified Metrics (Discrimination + Calibration)**:
   - **Survival (PFI)**: Harrell's C-index, IPCW Cumulative/Dynamic time-dependent AUC at `1y / 3y / 5y` (`365 / 1095 / 1825` days), IPCW Brier Score & Integrated Brier Score (IBS), KM-based Survival ECE (`survival_ece_km`), plus KM stratification log-rank p-value and risk-group counts on pooled OOF predictions.
   - **Classification (LNM)**: ROC-AUC, PR-AUC, Brier Score, 10-bin Expected Calibration Error (`ECE`), sensitivity/specificity at Youden threshold (chosen in-fold).
   - **Regression (Dediff)**: Pearson `r`, Spearman `rho`, RMSE.
   - **Calibration rule**: Per *SurvBoard* (`PMID:41031875`), deep models are only claimed superior to `Cox-ElasticNet` if they improve discrimination **without degrading IBS / ECE** (paired Wilcoxon/bootstrap across repeats/patients).
4. **Statistical Reporting**: Report `mean ± std` across 15 CV folds + pooled repeat-0 OOF metrics with bootstrap 95% CIs. External validation of the dedifferentiation axis on `GSE53157` / `GSE76039` / `GSE65144` / `GSE33630` (once verified) and spatial niche checks on `GSE250521`.

---

## 6. Compute & Storage Budget Assessment

**Local Machine (Verified 2026-12-29)**:
- Hardware: **Apple M1 Pro** (`arm64`, 8 CPU cores, **16 GB RAM**), **PyTorch 2.6.0 with MPS enabled** (`mps: True`).
- Disk: `/dev/disk3s3s1` **460 GiB total, ~17–21 GiB free** *(tightest bottleneck!)*.

| Workload Stage | Disk Footprint | Peak RAM | Runtime Est. (M1 Pro) | Feasibility |
| :--- | :--- | :--- | :--- | :--- |
| Phase 0 metadata + skeleton *(done)* | < 10 MB | < 0.5 GB | < 1 min | Done |
| Bulk TCGA-THCA Tier-1 raw (`RNA + ASCAT3 + SNV + XML`) | **~3.9 GiB** raw (~0.3 GiB processed `.npz`) | 2–4 GB | 5–15 min download | Feasible if raw archives pruned after `.npz` extraction; **avoid Methylation (7.01 GiB)** locally |
| GEO scRNA Tier-1 (`GSE193581 + GSE232237 + GSE184362`) | **~1.33 GiB** tar (~2.5–3.5 GiB unpacked/`h5ad`) | **8–14 GB** | 20–60 min QC/Harmony/scVI | Tight RAM on 16 GB when merging >200k cells; process per-dataset first, downsample/sketch or use pseudobulk signatures |
| GEO ST add-on (`GSE250521`) | **~1.2 GiB** tar (~2.5 GiB unpacked) | 6–10 GB | 15–30 min | Feasible after pruning old tars; or run on external disk/remote host |
| Model training (`N = 475–507`, 15 CV folds) | < 100 MB checkpoints | < 2 GB | **Cox-ElasticNet**: <1 min total; **Transformer/GNN**: ~2–8 min per config (CPU/MPS) | **Very fast!** Small sample size means **model tuning is cheap; avoiding overfitting is the real challenge** |

> **Recommendation on Dependencies & Storage**: Before starting Phase 1 downloads, install lightweight bioinformatics extras via `pip install -e ".[bio,survival,dev]"` (or `uv venv`), free ≥10 GiB extra disk space (to stay safely above the 5 GiB buffer), and consider streaming/extracting one dataset at a time so peak raw+processed storage stays <6 GiB. For heavy scVI/BayesPrism runs across >250k cells, use CPU/MPS batching or offload to a higher-storage machine / cloud GPU if desired.

---

## 7. Next Steps (Execution Checklist)

1. **User approval for Phase 1 downloads** (`~5.2 GiB` total raw):
   - TCGA-THCA: `snv_maf` (3 MB) + `cnv_segment` (4 MB) + `clinical_xml` (25 MB) + `cnv_ascat3` (1.58 GiB) + `rnaseq_star` (2.26 GiB) + **TCGA-CDR-SupplementalTableS1.xlsx** (harmonized PFI!).
   - GEO scRNA: `GSE193581` (181 MB) + `GSE232237` (224 MB) + `GSE184362` (926 MB).
2. **Build `src/thca_multiomics/data/build_cohort.py`** to parse raw TCGA TSVs/MAF/ASCT3 + TCGA-CDR Excel into a clean, compact `data/processed/tcga_thca_aligned.npz` (~50–150 MB), plus GMT pathway loader (MSigDB Hallmark + KEGG + Reactome).
3. **Run scRNA-seq harmonization & bridge** (`Scanpy` QC → doublet removal → cell-type labeling starting from `GSE193581_celltype_annotation.txt.gz` → `Normal→PTC→ATC` trajectory → pseudobulk signature matrix → `NNLS` / `BayesPrism` deconvolution of TCGA-THCA).
4. **Run full real-data ablation ladder** (`Clinical` → `Single-omics` → `Cox/LogReg-ElasticNet` → `PathwayTransformerNet` → `PathwayGNNNet`) and compare discrimination (`C-index`, `td-AUC`, `LNM AUC`) + calibration (`IBS`, `Survival ECE`, `LNM ECE`).
5. **External validation**: Re-verify `GSE33630`, `GSE65144`, `GSE76039` + `GSE53157` for ATC/PDTC dedifferentiation score ordering, and `GSE250521` Visium for spatial microenvironment validation.
