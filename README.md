# THCA Single-Cell + Multi-Omics Stratification

前期筹备与 Baseline 框架：**【甲状腺方向4：单细胞 + 多组学整合与预后/风险分层】**（TCGA-THCA Bulk 多组学 + GEO PTC/ATC scRNA-seq/ST）。

> **当前阶段说明**：已完成公开数据集元数据核实（GDC API 与 GEO FTP 实测）、近两年 Baseline/SOTA 文献整理、项目目录与可运行代码骨架搭建、端到端合成数据冒烟测试（**不含真实临床性能宣称**）及 [RESEARCH_PLAN.md](RESEARCH_PLAN.md)。大体积原始测序矩阵（如 TCGA-THCA RNA-seq 2.26 GiB、DNA Methylation 7.01 GiB）**尚未下载**，下载脚本默认 `--dry-run`。

## 目录结构

```text
thyroid-multiomics-stratification/
├── README.md
├── RESEARCH_PLAN.md                    # 完整研究方案（终点、防泄漏验证、创新架构、算力评估）
├── pyproject.toml
├── configs/
│   ├── base.yaml                       # 全局路径、模态、终点与 5×3 交叉验证配置
│   └── experiments/
│       ├── baseline_cox_lasso.yaml     # Cox-ElasticNet + Logistic-ElasticNet 基线
│       ├── pathway_transformer.yaml    # Pathformer/SurvPath 风格通路约束交叉注意力 Transformer
│       └── pathway_gnn.yaml            # PathMoG/CoFormerSurv 风格通路模块化 GNN + 归纳式 kNN
├── data/
│   ├── metadata/                       # 已核实的 GDC/GEO 元数据、清洗后临床表与 GDC manifests
│   ├── raw/                            # 原始数据目录（当前仅占位，待确认后下载）
│   └── processed/                      # 对齐后的特征矩阵（待 Phase 1 生成）
├── scripts/
│   ├── query_gdc_metadata.py           # 实时查询 GDC TCGA-THCA 规模、重叠与临床字段
│   ├── query_geo_metadata.py           # 实时查询 GEO scRNA/ST 元数据与 suppl/filelist.txt
│   ├── download_tcga_thca.py           # 安全 GDC 下载器（默认 --dry-run，带磁盘缓冲检查）
│   ├── download_geo_datasets.py        # 安全 GEO 下载器（支持 GSE148673 --only-atc）
│   ├── run_baseline.py                 # 统一防泄漏 CV 训练入口（支持 --synthetic 冒烟测试）
│   └── evaluate.py                     # 独立统一评测脚本（C-index / td-AUC / IBS / ECE）
├── src/thca_multiomics/
│   ├── data/                           # 预处理、scRNA→bulk 对齐（TDS-16/NNLS/轨迹）、Dataset、防泄漏拆分
│   ├── models/                         # Cox/LogReg 基线、稀疏通路编码器、Transformer、GNN
│   ├── evaluation/metrics.py           # C-index、IPCW td-AUC、IBS、Survival ECE、LNM AUC/ECE
│   └── utils/                          # 配置加载、随机种子、合成冒烟数据生成器
└── tests/test_pipeline_smoke.py        # 单元测试与端到端冒烟验证
```

## 快速运行（无需下载大文件）

核心骨架仅依赖已安装的 `numpy`、`pandas`、`scipy`、`scikit-learn`、`torch`、`requests`、`networkx`；`scanpy`、`lifelines`、`sksurv`、`torch_geometric` 为可选扩展。

```bash
# 1. 运行单元与冒烟测试（含真实 TCGA-THCA 临床元数据解析校验）
python3 tests/test_pipeline_smoke.py

# 2. 生成 GDC/GEO 下载计划与 Manifest（默认 --dry-run，不下载大文件）
python3 scripts/download_tcga_thca.py --modalities snv_maf cnv_segment cnv_ascat3 rnaseq_star clinical_xml
python3 scripts/download_geo_datasets.py --gse GSE193581 GSE232237 GSE184362 GSE250521 GSE148673 --only-atc

# 3. 合成数据端到端 CV 冒烟测试（验证代码链路，非真实临床结果）
python3 scripts/run_baseline.py --exp-config configs/experiments/baseline_cox_lasso.yaml --synthetic --n-repeats 1 --out-dir outputs/smoke
python3 scripts/run_baseline.py --exp-config configs/experiments/pathway_transformer.yaml --synthetic --n-repeats 1 --epochs 15 --out-dir outputs/smoke
python3 scripts/run_baseline.py --exp-config configs/experiments/pathway_gnn.yaml --synthetic --n-repeats 1 --epochs 15 --out-dir outputs/smoke

# 4. 独立评测 OOF 预测文件
python3 scripts/evaluate.py outputs/smoke/pathway_transformer_oof.npz
```

## 可选依赖安装

```bash
pip install -e ".[bio,survival,dev]"
# 如需 PyG 后端扩展：
pip install -e ".[gnn]"
```

## 数据使用与合规提示

- PubMed 检索遵循 [NCBI Disclaimer](https://pubmed.ncbi.nlm.nih.gov/disclaimer/) 与 [Policies](https://www.ncbi.nlm.nih.gov/home/about/policies/)；OpenAlex 使用遵循 [OpenAlex Help](https://help.openalex.org/)（相关记录见 `.licenses/`）。
- TCGA-THCA 仅使用 GDC Open-Access 层级数据；正式发表前请核查各 GEO 数据集及文献原始许可。
