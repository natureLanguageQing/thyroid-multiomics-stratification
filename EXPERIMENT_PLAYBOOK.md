# 手把手复现指南：甲状腺癌「单细胞 + 多组学整合与预后/风险分层」实验手册

> 本文档面向希望**零门槛直接上手复现**本实验的研究者/同学，覆盖从环境搭建、原始数据拉取与避坑清洗、单细胞到 Bulk 特征桥接、严格防泄漏交叉验证、6 组消融模型训练到统一评测与结果解读的全部实操步骤与命令。

---

## 一、实验设计全景：为什么这么做？

在做甲状腺癌（THCA）多组学预后建模前，必须先认清 **TCGA-THCA 队列的 3 个硬约束**（已在实测 GDC API 数据中核实）：

1. **OS（总生存）事件极少，不能作主终点**：TCGA-THCA 共 `507` 例患者，但死亡事件仅 **`16` 例（3.16%）**。直接用 OS 做多因素 Cox 或深度学习极易过拟合。
   - **解决方案**：采用 Liu et al. (*Cell* 2018, `PMID:29625055`) 标准化 **PFI（无进展间期，Progression-Free Interval，约 50–54 事件）** 作为**主生存终点**。
2. **淋巴结转移（LNM）是高质量平衡监督信号**：清洗主病灶病理分期后，`N0 = 231 (45.6%)` vs `N1+ = 226 (44.6%: N1a=93, N1b=75, N1=58)`（另有 `NX = 50` 掩码忽略），共 **`457` 例几乎 1:1 平衡样本**。
   - **解决方案**：将 LNM 作为**主分类终点**，并在多任务神经网络中为低事件 PFI 任务提供共享表征正则化。
3. **TCGA-THCA 中没有未分化癌（ATC，0 例）**：TCGA-THCA 几乎全为乳头状癌（PTC），缺乏向致命 ATC 演进的“去分化终点”样本。
   - **解决方案**：引入 GEO 公开单细胞数据（`GSE193581` 含 6 例正常 + 7 例 PTC + 10 例 ATC；`GSE232237` 含 PTC + ATC；`GSE184362` 含 PTC 原发/淋巴结/远端转移），在单细胞层面构建 **Normal → PTC → ATC 细胞状态与去分化轴**，再通过反卷积与特征打分投影到 TCGA-THCA 的每一例 Bulk 样本中，并以 16 基因甲状腺分化评分（`TDS-16`，*Cell* 2014）的负值作为连续去分化辅助目标。

---

## 二、Step 0：环境准备与运行方式选择

### 方式 1：本地运行（Mac M1/M2/M3 或 Linux，需 ≥15 GiB 可用磁盘）
```bash
git clone https://github.com/natureLanguageQing/thyroid-multiomics-stratification.git
cd thyroid-multiomics-stratification

# 推荐使用 Python 3.11/3.12 虚拟环境
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# 核心依赖（CPU / Apple Silicon MPS 均可运行，无需强制安装 PyG/scanpy）
pip install numpy pandas scipy scikit-learn torch networkx requests PyYAML openpyxl

# （可选）若要扩展 Scanpy 轨迹 / lifelines / PyG：
pip install -e ".[bio,survival,dev]"
```

### 方式 2：零本地占用——GitHub Actions 云端一键复现
仓库已内置三阶段并行流水线 `.github/workflows/run-real-thca-benchmark.yml`：
1. **Phase 1 (`build-cohort`)**：在云端自动拉取 TCGA-THCA + TCGA-CDR + GSE193581 + Enrichr GMT，生成紧凑的 `data/processed/tcga_thca_real_cohort.npz` 并存为 Artifact。
2. **Phase 2 (`ablation-matrix`)**：同时拉起 6 台云端 Runner 并行跑完 6 组消融实验的 `5-fold × 3-repeat`（15 折）CV。
3. **Phase 3 (`aggregate-report`)**：自动汇总生成 `results/BENCHMARK_REPORT.md` 与 `results/ablation_summary.csv`。

> **云端触发命令**（需提前安装并登录 `gh` CLI；公开仓库享无限免费额度，私有仓库受月度配额限制）：
> ```bash
> gh workflow run run-real-thca-benchmark.yml \
>   -f n_repeats=3 -f epochs=35 -f top_rna_genes=4000 -f max_pathways=100 -f commit_report=true
> ```

### 先跑一次 30 秒冒烟测试（确认环境无报错）
```bash
python3 tests/test_pipeline_smoke.py
```
看到 `ALL SMOKE TESTS PASSED.` 即表示预处理、单细胞对齐、防泄漏拆分、三类模型梯度与评测指标全部就绪。

---

## 三、Step 1：公开数据拉取与实操避坑清单

### 1.1 一键构建真实对齐队列（推荐）
直接执行脚本即可自动完成 **GDC 3 组学 + TCGA-CDR + GEO GSE193581 + Enrichr 通路** 的下载、清洗与打包（最终生成约 30–60 MB 的 `.npz`，且自动清理临时大文件）：
```bash
python3 scripts/build_real_cohort.py \
  --top-rna-genes 4000 \
  --max-pathways 100 \
  --out-dir data/processed \
  --tmp-dir data/raw/tmp_build
```

### 1.2 脚本内部每一步在做什么（以及必避的 6 个真实数据坑）

| 数据源 | 获取入口与筛选规则 | 预处理方式 | 必避实操坑 |
| :--- | :--- | :--- | :--- |
| **TCGA-THCA RNA-seq** | GDC `STAR - Counts` (`Primary Tumor`, `access=open`, 505 例) | 仅保留 `gene_type == "protein_coding"`，按 `gene_name` 合并重复行，取 `log2(TPM + 1)`，保留方差最高 `4000` 基因 + 强制保留 `TDS-16` | **坑 1**：GDC `POST /data` 批量打包接口易 `RemoteDisconnected` 或返回半截压缩包；必须改用 **3 线程温和并发直连单文件 `GET /data/<file_id>`** + 退避重试。 |
| **TCGA-THCA CNV** | GDC `Gene Level Copy Number` + `ASCAT3`（492 PT 例，1.58 GiB） | 对齐到上述 RNA 基因集，对 `copy_number` 做二倍体中心化 $\log_2(\text{CN} + 0.01) - 1$，缺失填 `0` | **坑 2**：GDC 上有 `ASCAT2/ASCAT3/ABSOLUTE/AscatNGS` 4 套工作流（全下 4.79 GiB），务必锁定单一工作流（推荐 `ASCAT3`）。 |
| **TCGA-THCA SNV** | GDC `Masked Somatic Mutation` MAF（490 PT 例，3.01 MB） | 仅保留 Primary Tumor (`01`) 与非同义突变（Missense/Nonsense/Frameshift/Splice 等），转为患者 × 基因 `0/1` 矩阵，保留突变患者数 ≥3 及甲状腺核心驱动基因（`BRAF/NRAS/HRAS/KRAS/EIF1AX/TP53/TERT` 等） | **坑 3**：部分患者 MAF 过滤后无非同义突变，必须将有 MAF 文件但过滤后全 0 的患者补回为全 0 行，避免误标为“缺失模态”。 |
| **临床与生存终点** | GDC `/cases` + 官方 Liu et al. *Cell* 2018 `TCGA-CDR-SupplementalTableS1.xlsx`（`https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81`） | 优先取 `TCGA-CDR` 的 `PFI` / `PFI.time`；`LNM` 按 `N0=0, N1/N1a/N1b=1, NX=NaN` 编码；临床协变量含 `age, is_male, pathologic_t_ord, pathologic_stage_ord` | **坑 4**：507 例中有 **76 例**含既往恶性肿瘤记录，必须按 `diagnosis_is_primary_disease == True` 筛出甲状腺主诊断，绝不可直接读 `diagnoses[0]`。 |
| **GEO `GSE193581` scRNA** | `GSE193581_celltype_annotation.txt.gz` (405 KB) + `GSE193581_RAW.tar` (180 MB，6 NORM + 7 PTC + 10 ATC) | 按 `(stage, celltype)` 区分上皮/肿瘤细胞（如 `NORM_Thyrocyte`, `PTC_...`, `ATC_...`），保留微环境免疫/基质细胞类型，逐样本做 `CP10K` 文库归一化并聚合伪批量参考矩阵 | **坑 5**：注释文件是 R `write.table` 格式（表头 2 列名、数据 3 列），读取时必须 `index_col=0`；单个 UMI 矩阵转稠密 `float64` 易达 3–6 GB 触发 OOM，必须 **分块 `chunksize=2500` + `float32` 流式读取 + `gc.collect()`**。 |
| **生物通路 GMT** | Enrichr `MSigDB_Hallmark_2020` (50 条) + `KEGG_2021_Human` (按基因覆盖度取 Top) + 7 个内置甲状腺核心模块（`THCA_TDS_DIFFERENTIATION`, `MAPK_BRAF`, `PI3K_AKT`, `ONE_CARBON_SGP`, `P_EMT`, `SPP1_CD44_ECM`, `TLS_GC_B`） | 构建二值稀疏矩阵 `pwmask[mod]`（形状 `D_mod × P`），默认总通路数 `P ≈ 100` | **坑 6**：直接把 370+ 条 KEGG 全喂给 Transformer 会导致 $O(P^2)$ 注意力在 CPU 上慢 10 倍以上；精选 `100` 条高覆盖核心通路可兼顾生物学完整性与训练效率。 |

> 若想手动分步查看元数据或下载扩展队列（`GSE232237`、`GSE184362`、`GSE250521`、`GSE148673`），可使用：
> ```bash
> python3 scripts/query_gdc_metadata.py
> python3 scripts/query_geo_metadata.py
> python3 scripts/download_geo_datasets.py --gse GSE193581 GSE232237 GSE184362 --confirm
> ```

---

## 四、Step 2：单细胞 → Bulk 特征桥接原理

在 `src/thca_multiomics/data/scrna_alignment.py` 与 `build_real_cohort.py` 中，我们通过 3 类互补特征把单细胞信息无泄漏地注入 Bulk 多组学：

1. **NNLS 细胞状态反卷积比例（`prop_*`）**：
   - 从 `GSE193581` 伪批量参考矩阵 $A \in \mathbb{R}^{G \times K}$（每个细胞状态选 Top-45 特异表达基因）出发，对每例 TCGA-THCA Bulk 线性 TPM 表达向量 $b_i$ 解非负最小二乘：
     $$\hat{w}_i = \arg\min_{w \ge 0} \| A w - b_i \|_2^2, \quad p_i = \frac{\hat{w}_i}{\sum_k \hat{w}_{ik}}$$
   - 物理意义：估计每例 TCGA 肿瘤中 Normal 滤泡上皮、PTC 恶性细胞、ATC 样去分化细胞、T/B/巨噬/CAF 等微环境组分的相对比例。
2. **文献先验细胞状态打分（`state_*`）**：
   - 基于近年甲状腺单细胞顶刊标志物（`GSE184362`, `GSE193581`, `GSE232237`, `GSE250521`, `PMID:40069827`, `PMID:41789084`, `PMID:42556131`）计算 10 个功能程序（含 `follicular_differentiated`、`ptc_p_emt`、`atc_dedifferentiated`、`one_carbon_metabolic`、`caf_pi16_ecm`、`macrophage_spp1_tam`、`t_exhausted_cd8`、`t_reg`、`b_gc_tls`、`endothelial_angiogenic`）及去分化差值轴 `state_dediff_axis`。
3. **数据驱动 ATC-vs-NORM 差分化轴（`gse193581_dediff_axis`）**：
   - 完全在独立外部队列 `GSE193581` 中计算 `ATC 上皮 vs NORM 上皮` 的 Top-50 上调 / 下调基因，再投影到 TCGA-THCA（**零 TCGA 标签泄漏**）。

---

## 五、Step 3：严格防数据泄漏的交叉验证协议

许多生物信息学论文容易出现「验证集虚高」（如单次 8:2 划分、全队列先做 DEG/LASSO 再交叉验证、全队列先做 z-score 标准化）。本实验强制执行 4 条防泄漏红线（实现于 `src/thca_multiomics/data/splits.py` 与 `preprocessing.py`）：

1. **患者级重复分层交叉验证**：`5-fold × 3-repeat = 15` 折，按 `PFI事件 × LNM状态 × 临床分期` 联合分层（当某层样本数 `<5` 时自动安全退化到 `event × LNM` 或 `event`）。
2. **零患者重叠硬断言**：每一折调用 `assert_no_patient_leakage(patient_ids, train_idx, val_idx)`。
3. **所有数据依赖变换严格折内 Fit**：`FoldFeaturePreprocessor.fit()` 仅在 `train_idx` 上计算中位数/IQR（稳健 z-score）、SNV 突变频率阈值与临床协变量均值/标准差；验证折只调用 `.transform()`；缺失模态行保持清零并配布尔掩码 `mask[mod]`。
4. **归纳式样本图零测试集泄漏**：在 `PathwayGNNNet` 验证阶段，测试样本的 kNN 邻域平滑仅查询**当前训练折的参考嵌入库（`ref_bank`）**，禁止测试样本之间互相传递信息。

---

## 六、Step 4：6 组消融实验阶梯与模型架构

一键运行全部 6 组消融（或通过 `--only <实验名>` 单独跑某一组）：
```bash
python3 scripts/run_real_benchmark.py \
  --cohort-npz data/processed/tcga_thca_real_cohort.npz \
  --cohort-meta data/processed/tcga_thca_real_cohort_meta.json \
  --out-dir outputs/real_benchmark \
  --n-repeats 3 \
  --epochs 35 \
  --batch-size 128 \
  --device auto
```

### 6 组对照设计（为什么这样设？）
1. **`01_clinical_plus_scrna_cox`**：临床协变量 + 单细胞状态（线性统计基线，验证纯单细胞投影+临床下界）。
2. **`02_rna_only_cox`**：仅 Bulk RNA-seq + 临床（验证单组学转录组基线）。
3. **`03_multiomics_cox_lasso`**：`RNA + CNV + SNV + scRNA_state + 临床` 早期拼接 + ElasticNet-Cox（FISTA 近端梯度优化 + Breslow 基准累积风险估计 $H_0(t)$）+ ElasticNet-LogisticRegression（LNM）+ Ridge（Dediff）。**这是最关键的强统计基线**。
4. **`04_pathway_transformer_no_scrna`**：去掉 `scrna_state` 的通路约束 Transformer（用于消融证明单细胞特征是否带来净增益）。
5. **`05_pathway_transformer_full`**：完整 **Pathway- & CellState-Constrained Cross-Modal Transformer**（借鉴 Pathformer / SurvPath / DMG-PoE）：
   - 稀疏二值通路掩码将每个组学投影为 `(B, M, P, D)` 通路 Token；
   - 训练期随机 **Modality Dropout (`p=0.15`)** + 可学习缺失模态 Token（原生兼容缺失 CNV/SNV 的患者，无需删样本）；
   - **Criss-Cross 注意力**：先在单条通路内做跨模态注意力，再在单模态内做跨通路注意力，避免 $O((MP)^2)$ 爆炸；
   - 门控精度融合 + 通路注意力池化（自动输出 `last_pathway_importance_` 供生物学解释）；
   - **多任务联合损失**：
     $$\mathcal{L} = \mathcal{L}_{\text{Cox-PFI}} + 0.5\,\mathcal{L}_{\text{BCE-LNM (masked)}} + 0.2\,\mathcal{L}_{\text{MSE-Dediff}}$$
6. **`06_pathway_gnn_full`**：**Pathway-Centric Modular GNN**（借鉴 PathMoG / CoFormerSurv）：
   - 基于各模态共享基因的 Jaccard 相似度构建通路-通路先验图 $A_{\text{pw}} \in \mathbb{R}^{P \times P}$；
   - 先做层级组学调制（HOM）聚合成通路节点表征，再经残差图卷积 + 归纳式训练集 kNN 参考库平滑。

---

## 七、Step 5：统一评测指标与科学判读标准

每组实验自动保存 Repeat-0 全部样本的 OOF 预测（`*_oof.npz`），可用独立脚本复核任意模型：
```bash
python3 scripts/evaluate.py outputs/real_benchmark/05_pathway_transformer_full/pathway_transformer_oof.npz
```

| 任务 | 核心指标 | 含义与判读要点 |
| :--- | :--- | :--- |
| **PFI 生存排序** | **Harrell's C-index**、`IPCW 1/3/5年 td-AUC` | 越高越好（0.5 为随机）；因事件仅 ~50 例，务必看 **15 折均值 ± 标准差** 与 **Repeat-0 合并 OOF**，防止单折波动误判。 |
| **PFI 生存校准度** | **IBS（综合 Brier 分数）**、**KM Survival ECE** | 越低越好。按 **SurvBoard (*Brief Bioinform* 2025)** 红线：**只有当深度模型在提升 C-index / td-AUC 的同时不劣化 IBS 与 Survival ECE，才能宣称优于 `Cox-ElasticNet`**。 |
| **LNM 转移分类** | **ROC-AUC**、**PR-AUC**、**Brier**、**10-bin ECE** | 457 例平衡二分类，文献多模态参考区间约 `0.80–0.86`；同时观察 ECE 检查概率是否过自信。 |
| **去分化一致性** | **Pearson r**、**Spearman $\rho$**、**RMSE** | 检验共享表征是否忠实捕捉 `TDS-16` / ATC 去分化方向。 |

---

## 八、Step 6：进阶扩展与论文级完善清单

跑完上述 6 组核心基准后，可直接按以下顺序推进后续实验：
1. **增加第二/第三单细胞队列**：下载 `GSE232237` (224 MB) 与 `GSE184362` (926 MB)，验证跨队列单细胞去分化特征的稳定性。
2. **外部 Bulk 去分化验证**：在 `GSE53157`（PDTC, n=27）及复核后的 `GSE76039` / `GSE65144` / `GSE33630` 上验证模型输出的去分化风险分是否严格满足 `Normal < PTC < PDTC < ATC`。
3. **空间生态位验证**：用 `GSE250521`（16 张 Visium 切片涵盖 N/PTC/LPTC/ATC）验证模型高权重通路（如 `SPP1-CD44`、`PI16+ CAF`、`TLS/GC-B`）在组织空间上的共定位。
4. **校准后处理与可解释性出图**：对最优模型加 Temperature Scaling（LNM）与 Breslow 收缩校准（PFI），导出 Top-15 高注意力通路、Kaplan-Meier 高低风险分组曲线（含 log-rank p 值与风险人数表）及亚组分析（伴/不伴甲状腺炎、N1b 侧颈转移）。
