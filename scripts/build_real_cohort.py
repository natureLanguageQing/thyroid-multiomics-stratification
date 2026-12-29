#!/usr/bin/env python3
"""Download and assemble the real TCGA-THCA multi-omics + GEO GSE193581 scRNA-bridged cohort.

Designed to run on GitHub Actions (ubuntu-latest) without filling local disk:
- Streams GDC STAR-Counts (RNA-seq), ASCAT3 (CNV), Masked Somatic Mutation (MAF),
  and official TCGA-CDR-SupplementalTableS1.xlsx (Liu et al. Cell 2018 harmonized PFI).
- Downloads GEO GSE193581 (6 Normal + 7 PTC + 10 ATC scRNA-seq + author celltype annotations)
  to derive real cell-state pseudobulk signatures and Normal->PTC->ATC dedifferentiation genes,
  then projects TCGA-THCA bulk RNA-seq onto those single-cell states via NNLS + marker scoring.
- Fetches MSigDB Hallmark + KEGG pathway GMTs from Enrichr and merges THYROID_CORE_PATHWAYS.
- Saves a compact (~30-80 MB) aligned cohort bundle in data/processed/ and prunes raw archives.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import gzip
import io
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from thca_multiomics.data.preprocessing import (
    align_modalities,
    extract_primary_thyroid_clinical,
    is_primary_tumor_barcode,
    normalize_tcga_patient_id,
    parse_maf_to_binary_matrix,
)
from thca_multiomics.data.scrna_alignment import (
    TDS_16_GENES,
    compute_tds_score,
    deconvolve_bulk_nnls,
    score_cell_states_from_markers,
)
from thca_multiomics.models.pathway_encoder import build_pathway_masks_from_gene_sets
from thca_multiomics.utils.io import save_json

GDC_FILES = "https://api.gdc.cancer.gov/files"
GDC_DATA = "https://api.gdc.cancer.gov/data"
TCGA_CDR_URL = "https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81"
GSE193581_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193581/suppl/"
ENRICHR_LIBS = {
    "HALLMARK": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=MSigDB_Hallmark_2020",
    "KEGG": "https://maayanlab.cloud/Enrichr/geneSetLibrary?mode=text&libraryName=KEGG_2021_Human",
}


def query_gdc_file_table(extra_filters: list[dict], primary_tumor_only: bool = True) -> pd.DataFrame:
    base = [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-THCA"]}},
        {"op": "=", "content": {"field": "access", "value": "open"}},
    ]
    r = requests.get(
        GDC_FILES,
        params={
            "filters": json.dumps({"op": "and", "content": base + extra_filters}),
            "fields": (
                "file_id,file_name,file_size,"
                "cases.submitter_id,cases.samples.sample_type,"
                "cases.samples.portions.analytes.aliquots.submitter_id"
            ),
            "size": 2000,
        },
        timeout=60,
    )
    r.raise_for_status()
    rows = []
    for h in r.json()["data"]["hits"]:
        for c in h.get("cases", []):
            pid = c["submitter_id"]
            stypes = [s.get("sample_type", "") for s in c.get("samples", [])]
            if primary_tumor_only and "Primary Tumor" not in stypes:
                continue
            rows.append(
                {
                    "file_id": h["file_id"],
                    "file_name": h["file_name"],
                    "patient_id": pid,
                    "sample_type": "Primary Tumor" if "Primary Tumor" in stypes else (stypes[0] if stypes else ""),
                }
            )
    df = pd.DataFrame(rows).drop_duplicates(subset=["file_id"])
    return df


def _fetch_single_gdc_file(fid: str, max_retries: int = 8) -> Tuple[str, bytes | None]:
    """Download one open-access GDC file via GET /data/<fid> with polite backoff."""
    url = f"{GDC_DATA}/{fid}"
    headers = {"User-Agent": "thca-multiomics-research/0.1", "Connection": "close"}
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, headers=headers, timeout=(25, 120))
            r.raise_for_status()
            data = r.content
            if not data:
                raise EOFError("Empty response body")
            if data[:2] == b"\x1f\x8b":
                gzip.decompress(data)
            return fid, data
        except Exception as exc:
            last_err = exc
            time.sleep(min(3 * attempt, 25))
    print(f"  [WARN] Skipping GDC file {fid} after {max_retries} attempts: {last_err}", flush=True)
    return fid, None


def iter_gdc_downloaded_members(file_ids: List[str], batch_size: int = 20, max_retries: int = 8, max_workers: int = 3):
    """Concurrently fetch GDC files with polite concurrency (3 workers) and <5% skip tolerance."""
    total = len(file_ids)
    done = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_single_gdc_file, fid, max_retries): fid for fid in file_ids}
        for fut in as_completed(futs):
            fid, raw_bytes = fut.result()
            done += 1
            if raw_bytes is None:
                failed += 1
                continue
            if done % 100 == 0 or done == total:
                print(f"  [GDC GET] {done}/{total} files processed (failed={failed})", flush=True)
            yield fid, io.BytesIO(raw_bytes)
    if failed > max(5, int(0.05 * total)):
        raise RuntimeError(f"Too many GDC downloads failed: {failed}/{total}")


def fetch_tcga_rnaseq_log2_tpm(top_genes_keep: int = 6000) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Download Primary Tumor STAR-Counts TSVs -> return (log2_tpm_df, linear_tpm_df)."""
    print("[1/5] Fetching TCGA-THCA Primary Tumor RNA-seq (STAR - Counts)...")
    tbl = query_gdc_file_table(
        [
            {"op": "=", "content": {"field": "data_category", "value": "Transcriptome Profiling"}},
            {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
        ],
        primary_tumor_only=True,
    )
    fid_to_pid = dict(zip(tbl["file_id"], tbl["patient_id"]))
    print(f"  Primary Tumor RNA-seq files: {len(tbl)} across {tbl['patient_id'].nunique()} patients")

    gene_index: List[str] | None = None
    per_patient: Dict[str, List[np.ndarray]] = {}
    for fid, fbuf in iter_gdc_downloaded_members(tbl["file_id"].tolist(), batch_size=20):
        pid = fid_to_pid.get(fid)
        if not pid:
            continue
        df = pd.read_csv(fbuf, sep="\t", comment="#", usecols=["gene_name", "gene_type", "tpm_unstranded"])
        df = df[df["gene_type"] == "protein_coding"].dropna(subset=["gene_name", "tpm_unstranded"])
        # Collapse duplicate gene_names deterministically by sum of TPM
        s = df.groupby("gene_name", sort=True)["tpm_unstranded"].sum()
        if gene_index is None:
            gene_index = s.index.tolist()
        else:
            s = s.reindex(gene_index, fill_value=0.0)
        per_patient.setdefault(pid, []).append(s.to_numpy(dtype=np.float32))

    assert gene_index is not None and per_patient, "No RNA-seq files parsed."
    pids = sorted(per_patient.keys())
    mat = np.stack([np.mean(per_patient[p], axis=0) for p in pids], axis=0).astype(np.float32)
    linear_df = pd.DataFrame(mat, index=pids, columns=gene_index)
    log2_df = pd.DataFrame(np.log2(np.clip(mat, 0.0, None) + 1.0), index=pids, columns=gene_index)

    # Keep high-variance protein-coding genes + always retain TDS-16 & curated thyroid pathway genes
    var_rank = log2_df.var(axis=0).sort_values(ascending=False)
    keep = set(var_rank.head(top_genes_keep).index.tolist())
    keep.update(g for g in TDS_16_GENES if g in log2_df.columns)
    keep_sorted = sorted(keep)
    print(f"  RNA-seq assembled: {log2_df.shape} -> kept {len(keep_sorted)} protein-coding genes")
    return log2_df[keep_sorted], linear_df


def fetch_tcga_cnv_ascat3(target_genes: List[str]) -> pd.DataFrame:
    """Download Primary Tumor ASCAT3 Gene-Level Copy Number aligned to target_genes."""
    print("[2/5] Fetching TCGA-THCA Primary Tumor CNV (ASCAT3 Gene-Level)...")
    tbl = query_gdc_file_table(
        [
            {"op": "=", "content": {"field": "data_type", "value": "Gene Level Copy Number"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "ASCAT3"}},
        ],
        primary_tumor_only=True,
    )
    fid_to_pid = dict(zip(tbl["file_id"], tbl["patient_id"]))
    print(f"  Primary Tumor ASCAT3 files: {len(tbl)} across {tbl['patient_id'].nunique()} patients")

    target_set = set(target_genes)
    per_patient: Dict[str, List[np.ndarray]] = {}
    for fid, fbuf in iter_gdc_downloaded_members(tbl["file_id"].tolist(), batch_size=20):
        pid = fid_to_pid.get(fid)
        if not pid:
            continue
        df = pd.read_csv(fbuf, sep="\t", usecols=["gene_name", "copy_number"])
        df = df[df["gene_name"].isin(target_set)].dropna(subset=["copy_number"])
        s = df.groupby("gene_name")["copy_number"].mean().reindex(target_genes)
        arr = s.to_numpy(dtype=np.float32)
        # Centered log2 ratio relative to diploid copy number 2; missing -> 0.0
        cn_l2 = np.where(np.isnan(arr), 0.0, np.log2(np.clip(arr, 0.0, 20.0) + 0.01) - 1.0).astype(np.float32)
        per_patient.setdefault(pid, []).append(cn_l2)

    pids = sorted(per_patient.keys())
    mat = np.stack([np.mean(per_patient[p], axis=0) for p in pids], axis=0).astype(np.float32)
    cnv_df = pd.DataFrame(mat, index=pids, columns=target_genes)
    print(f"  CNV ASCAT3 assembled: {cnv_df.shape}")
    return cnv_df


def fetch_tcga_snv_maf(min_mut_patients: int = 3) -> pd.DataFrame:
    """Download Masked Somatic Mutation MAFs -> binary patient x gene nonsynonymous matrix."""
    print("[3/5] Fetching TCGA-THCA Somatic Mutations (Masked MAF)...")
    tbl = query_gdc_file_table(
        [{"op": "=", "content": {"field": "data_type", "value": "Masked Somatic Mutation"}}],
        primary_tumor_only=True,
    )
    print(f"  SNV MAF files: {len(tbl)} across {tbl['patient_id'].nunique()} patients")
    frames = []
    for _, fbuf in iter_gdc_downloaded_members(tbl["file_id"].tolist(), batch_size=50):
        raw = fbuf.read()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        try:
            df = pd.read_csv(
                io.BytesIO(raw),
                sep="\t",
                comment="#",
                usecols=["Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode"],
                low_memory=False,
            )
            frames.append(df)
        except Exception:
            continue
    all_maf = pd.concat(frames, ignore_index=True)
    # Keep Primary Tumor barcodes
    pt_mask = all_maf["Tumor_Sample_Barcode"].map(is_primary_tumor_barcode)
    if pt_mask.any():
        all_maf = all_maf[pt_mask]
    bin_mat = parse_maf_to_binary_matrix(all_maf)
    # Keep genes mutated in at least min_mut_patients (plus canonical thyroid drivers)
    drivers = {"BRAF", "NRAS", "HRAS", "KRAS", "EIF1AX", "TP53", "PIK3CA", "PTEN", "TERT", "ATM", "CHEK2", "PPM1D", "TG", "RBM10"}
    keep_cols = [c for c in bin_mat.columns if bin_mat[c].sum() >= min_mut_patients or c in drivers]
    bin_mat = bin_mat[sorted(keep_cols)]
    # Ensure patients with MAF files but 0 filtered mutations are kept as all-zero rows
    all_pids = sorted(set(tbl["patient_id"]) | set(bin_mat.index))
    bin_mat = bin_mat.reindex(all_pids, fill_value=0.0).astype(np.float32)
    print(f"  SNV MAF assembled: {bin_mat.shape} (BRAF muts={int(bin_mat['BRAF'].sum()) if 'BRAF' in bin_mat.columns else 0})")
    return bin_mat


def fetch_tcga_cdr_harmonized_clinical(raw_cases_path: Path) -> pd.DataFrame:
    """Merge GDC primary thyroid clinical table with official Liu et al. Cell 2018 TCGA-CDR PFI."""
    print("[4/5] Fetching harmonized TCGA-CDR survival table (Liu et al. Cell 2018)...")
    hits = json.loads(raw_cases_path.read_text(encoding="utf-8"))
    clin = extract_primary_thyroid_clinical(hits)

    resp = requests.get(TCGA_CDR_URL, timeout=120)
    resp.raise_for_status()
    cdr = pd.read_excel(io.BytesIO(resp.content), sheet_name="TCGA-CDR")
    thca_cdr = cdr[cdr["type"] == "THCA"].copy()
    thca_cdr["patient_id"] = thca_cdr["bcr_patient_barcode"].map(normalize_tcga_patient_id)
    thca_cdr = thca_cdr.drop_duplicates(subset=["patient_id"]).set_index("patient_id")

    for col in ["OS", "OS.time", "DSS", "DSS.time", "DFI", "DFI.time", "PFI", "PFI.time"]:
        if col in thca_cdr.columns:
            clin[f"cdr_{col}"] = thca_cdr[col].reindex(clin.index)

    # Prefer official harmonized TCGA-CDR PFI; fallback to GDC proxy only if missing
    clin["pfi_event"] = clin["cdr_PFI"].fillna(clin["gdc_pfi_event_proxy"]).astype(int)
    clin["pfi_time"] = clin["cdr_PFI.time"].fillna(clin["gdc_pfi_time_proxy"]).astype(float)
    print(
        f"  Harmonized clinical N={len(clin)} | CDR matched={thca_cdr.index.isin(clin.index).sum()} | "
        f"PFI events={int(clin['pfi_event'].sum())} | OS deaths={int(clin['cdr_OS'].fillna(clin['os_event']).sum())} | "
        f"LNM valid={int(clin['lnm_label'].notna().sum())}"
    )
    return clin


def build_gse193581_scrna_bridge(
    bulk_linear_tpm: pd.DataFrame,
    bulk_log2_tpm: pd.DataFrame,
    tmp_dir: Path,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Download GSE193581 (6 Normal + 7 PTC + 10 ATC) and project bulk TCGA-THCA onto scRNA cell states."""
    print("[5/5] Downloading & processing GEO GSE193581 (Normal / PTC / ATC scRNA-seq bridge)...")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ann_path = tmp_dir / "GSE193581_celltype_annotation.txt.gz"
    tar_path = tmp_dir / "GSE193581_RAW.tar"

    for fname, dest in [
        ("GSE193581_celltype_annotation.txt.gz", ann_path),
        ("GSE193581_RAW.tar", tar_path),
    ]:
        if not dest.exists():
            req = urllib.request.Request(GSE193581_BASE + fname, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as out:
                shutil.copyfileobj(r, out, length=1024 * 1024)

    # R write.table header has 2 names for 3 columns: index=barcode, col1=sample_id, col2=celltype
    ann = pd.read_csv(ann_path, sep="\t", index_col=0)
    ann.columns = ["sample_id", "celltype"]
    ann["stage"] = ann["sample_id"].str.extract(r"^(NORM|PTC|ATC)", expand=False).fillna("OTHER")
    # Distinguish epithelial/thyrocyte states by stage (NORM vs PTC vs ATC) while pooling TME types
    ann["state_label"] = np.where(
        ann["celltype"].str.contains("Thyrocyte|Epithelial|Tumor|ATC|PTC|Follicular", case=False, na=False),
        ann["stage"] + "_" + ann["celltype"].astype(str),
        ann["celltype"].astype(str),
    )
    print("  GSE193581 annotated cells:", len(ann), "| states:", ann["state_label"].value_counts().to_dict())

    # Stream each sample UMI table inside GSE193581_RAW.tar to accumulate pseudobulk sums per state_label
    bulk_genes = set(bulk_linear_tpm.columns)
    state_sums: Dict[str, pd.Series] = {}
    state_counts: Dict[str, int] = {}

    with tarfile.open(tar_path, "r") as tf:
        for mem in tf.getmembers():
            if not mem.isfile() or not mem.name.endswith("_UMI.txt.gz"):
                continue
            fobj = tf.extractfile(mem)
            if fobj is None:
                continue
            # Sample name prefix e.g. GSM5814574_PTC01_UMI.txt.gz -> PTC01
            parts = Path(mem.name).name.split("_")
            sample_id = parts[1] if len(parts) >= 2 else parts[0]
            sub_ann = ann[ann["sample_id"] == sample_id]
            if sub_ann.empty:
                continue
            raw_gz = fobj.read()
            # Read header first to map matching annotated barcodes, then stream chunks in float32 (low RAM!)
            with gzip.open(io.BytesIO(raw_gz), "rt", encoding="utf-8", errors="replace") as gz_hdr:
                header_cols = gz_hdr.readline().rstrip("\n").split("\t")
            ann_map = sub_ann["state_label"].to_dict()
            col_to_state: Dict[str, str] = {}
            for col in header_cols:
                c_clean = col.strip().strip('"')
                if c_clean in ann_map:
                    col_to_state[c_clean] = ann_map[c_clean]
                elif f"{sample_id}_{c_clean}" in ann_map:
                    col_to_state[c_clean] = ann_map[f"{sample_id}_{c_clean}"]
            if not col_to_state:
                continue

            matched_cols = list(col_to_state.keys())
            # Pass 1: accumulate per-cell library sizes across chunks (genes x matched_cols)
            lib = np.zeros(len(matched_cols), dtype=np.float64)
            filtered_chunks = []
            for chunk in pd.read_csv(
                io.BytesIO(gzip.decompress(raw_gz)),
                sep="\t",
                index_col=0,
                usecols=lambda c: c == header_cols[0] or c.strip().strip('"') in col_to_state,
                chunksize=2500,
            ):
                chunk.columns = [c.strip().strip('"') for c in chunk.columns]
                chunk = chunk[matched_cols]
                vals = chunk.to_numpy(dtype=np.float32, copy=False)
                lib += vals.sum(axis=0, dtype=np.float64)
                keep_g = chunk.index.isin(bulk_genes)
                if keep_g.any():
                    filtered_chunks.append(chunk.loc[keep_g].astype(np.float32))
            del raw_gz
            if not filtered_chunks:
                continue
            sub_umi = pd.concat(filtered_chunks, axis=0)
            del filtered_chunks
            lib = np.maximum(lib, 1.0)
            scale = (1e4 / lib).astype(np.float32)
            vals_scaled = sub_umi.to_numpy(dtype=np.float32, copy=True) * scale[None, :]
            cp_df = pd.DataFrame(vals_scaled, index=sub_umi.index, columns=matched_cols)
            del sub_umi, vals_scaled
            for st in sorted(set(col_to_state.values())):
                cols_st = [c for c, s in col_to_state.items() if s == st]
                vec = cp_df[cols_st].sum(axis=1)
                if st not in state_sums:
                    state_sums[st] = vec
                    state_counts[st] = len(cols_st)
                else:
                    state_sums[st] = state_sums[st].add(vec, fill_value=0.0)
                    state_counts[st] += len(cols_st)
            del cp_df
            gc.collect()

    # Clean up raw tar immediately to save runner disk
    tar_path.unlink(missing_ok=True)

    # Assemble mean CP10K signature matrix (genes x states) for states with >= 50 cells
    keep_states = [s for s, n in state_counts.items() if n >= 50]
    sig_full = pd.DataFrame({s: state_sums[s] / state_counts[s] for s in sorted(keep_states)}).fillna(0.0)
    # Select top 45 specific marker genes per state for crisp NNLS deconvolution
    row_mean = sig_full.mean(axis=1) + 0.1
    chosen_genes: set[str] = set()
    for s in sig_full.columns:
        chosen_genes.update((sig_full[s] / row_mean).nlargest(45).index.tolist())
    sig_mat = sig_full.loc[sorted(chosen_genes)].astype(np.float32)

    nnls_props = deconvolve_bulk_nnls(bulk_linear_tpm, sig_mat)

    # Also compute marker-based biological state scores (curated panels) + ATC-vs-NORM dediff signature
    marker_scores = score_cell_states_from_markers(bulk_log2_tpm)

    # Derive data-driven ATC vs NORM epithelial dedifferentiation score from GSE193581
    atc_cols = [c for c in sig_full.columns if c.startswith("ATC_")]
    norm_cols = [c for c in sig_full.columns if c.startswith("NORM_")]
    extra_cols = {}
    if atc_cols and norm_cols:
        lfc = np.log2(sig_full[atc_cols].mean(axis=1) + 1.0) - np.log2(sig_full[norm_cols].mean(axis=1) + 1.0)
        up_atc = [g for g in lfc.nlargest(50).index if g in bulk_log2_tpm.columns]
        dn_atc = [g for g in lfc.nsmallest(50).index if g in bulk_log2_tpm.columns]
        z_bulk = (bulk_log2_tpm - bulk_log2_tpm.mean(axis=0)) / bulk_log2_tpm.std(axis=0).replace(0.0, 1.0)
        extra_cols["gse193581_atc_up"] = z_bulk[up_atc].mean(axis=1)
        extra_cols["gse193581_norm_diff"] = z_bulk[dn_atc].mean(axis=1)
        extra_cols["gse193581_dediff_axis"] = extra_cols["gse193581_atc_up"] - extra_cols["gse193581_norm_diff"]
    extra_df = pd.DataFrame(extra_cols, index=bulk_log2_tpm.index).astype(np.float32)

    scrna_feat = pd.concat([nnls_props, marker_scores, extra_df], axis=1).astype(np.float32)
    meta = {
        "gse193581_states_kept": len(keep_states),
        "gse193581_signature_genes": len(sig_mat),
        "scrna_feature_dim": scrna_feat.shape[1],
    }
    print(f"  scRNA bridge features built: {scrna_feat.shape} (states={len(keep_states)})")
    return scrna_feat, meta


def fetch_pathway_gmts() -> Dict[str, List[str]]:
    gene_sets: Dict[str, List[str]] = {}
    for prefix, url in ENRICHR_LIBS.items():
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            for line in r.text.splitlines():
                parts = [p.strip() for p in line.split("\t") if p.strip()]
                if len(parts) >= 6:
                    name = f"{prefix}_{parts[0].replace(' ', '_')}"
                    gene_sets[name] = [g.upper() for g in parts[1:]]
        except Exception as exc:
            print(f"  [WARN] Failed fetching {prefix} GMT: {exc}")
    print(f"  Fetched {len(gene_sets)} external biological pathways from Enrichr")
    return gene_sets


def encode_clinical_covariates(clin: pd.DataFrame) -> Tuple[np.ndarray, List[str], np.ndarray]:
    age = pd.to_numeric(clin["age"], errors="coerce")
    age = age.fillna(age.median()).to_numpy(dtype=np.float32)
    gender = (clin["gender"].astype(str).str.lower() == "male").astype(np.float32).to_numpy()

    def _map_t(val: str) -> float:
        s = str(val)
        if s.startswith("T1"):
            return 0.0
        if s.startswith("T2"):
            return 1.0
        if s.startswith("T3"):
            return 2.0
        if s.startswith("T4"):
            return 3.0
        return 1.0

    def _map_stage(val: str) -> int:
        s = str(val)
        if "IV" in s:
            return 3
        if "III" in s:
            return 2
        if "II" in s:
            return 1
        return 0

    t_num = clin["pathologic_t"].map(_map_t).to_numpy(dtype=np.float32)
    stg_num = clin["pathologic_stage"].map(_map_stage).to_numpy(dtype=np.int64)
    mat = np.stack([age, gender, t_num, stg_num.astype(np.float32)], axis=1)
    return mat, ["age", "is_male", "pathologic_t_ord", "pathologic_stage_ord"], stg_num


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--tmp-dir", type=Path, default=ROOT / "data/raw/tmp_build")
    parser.add_argument("--top-rna-genes", type=int, default=4000)
    parser.add_argument("--max-pathways", type=int, default=100, help="Keep THCA core + all Hallmark + top KEGG up to max.")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rna_log2, rna_linear = fetch_tcga_rnaseq_log2_tpm(top_genes_keep=args.top_rna_genes)
    cnv_df = fetch_tcga_cnv_ascat3(target_genes=list(rna_log2.columns))
    snv_df = fetch_tcga_snv_maf(min_mut_patients=3)
    clin = fetch_tcga_cdr_harmonized_clinical(ROOT / "data/metadata/tcga_thca_cases_raw.json")
    scrna_df, scrna_meta = build_gse193581_scrna_bridge(rna_linear, rna_log2, args.tmp_dir)

    # Filter to patients with valid PFI time > 0 and observed RNA-seq
    valid_pids = sorted(set(rna_log2.index) & set(clin.index[clin["pfi_time"].notna() & (clin["pfi_time"] > 0)]))
    clin = clin.loc[valid_pids]

    # Compute continuous dedifferentiation target: negative TDS-16 (higher = more dedifferentiated)
    tds = compute_tds_score(rna_log2.loc[valid_pids])
    dediff_target = (-tds).to_numpy(dtype=np.float32)

    patient_ids, arrays, masks, feat_names = align_modalities(
        {"rna": rna_log2, "cnv": cnv_df, "snv": snv_df, "scrna_state": scrna_df},
        clin,
        join="union_with_mask",
    )
    clin_mat, clin_names, stage_group = encode_clinical_covariates(clin.loc[patient_ids])

    gene_sets = fetch_pathway_gmts()
    # Select balanced, compact pathway set: all THCA core + all Hallmark + top-overlap KEGG up to max_pathways
    rna_gene_set = {g.upper() for g in feat_names["rna"]}
    hallmark_sets = {k: v for k, v in gene_sets.items() if k.startswith("HALLMARK_")}
    kegg_sets = {k: v for k, v in gene_sets.items() if k.startswith("KEGG_")}
    kegg_ranked = sorted(kegg_sets.keys(), key=lambda k: len(set(kegg_sets[k]) & rna_gene_set), reverse=True)
    n_kegg_keep = max(0, args.max_pathways - len(hallmark_sets) - 7)
    selected_sets = dict(hallmark_sets)
    for k in kegg_ranked[:n_kegg_keep]:
        selected_sets[k] = kegg_sets[k]

    pw_names, pw_masks = build_pathway_masks_from_gene_sets(
        feat_names,
        gene_sets=selected_sets,
        min_genes=5,
        max_genes=300,
        include_thyroid_core=True,
    )
    print(f"Aligned cohort N={len(patient_ids)} | pathways={len(pw_names)}")

    npz_payload = {
        "patient_ids": np.array(patient_ids),
        "clinical": clin_mat,
        "clinical_names": np.array(clin_names),
        "time": clin.loc[patient_ids, "pfi_time"].to_numpy(dtype=np.float32),
        "event": clin.loc[patient_ids, "pfi_event"].to_numpy(dtype=np.int64),
        "lnm_label": clin.loc[patient_ids, "lnm_label"].to_numpy(dtype=np.float32),
        "dediff_score": dediff_target,
        "stage_group": stage_group,
        "pathway_names": np.array(pw_names),
    }
    for mod in arrays:
        npz_payload[f"mod_{mod}"] = arrays[mod]
        npz_payload[f"mask_{mod}"] = masks[mod]
        npz_payload[f"feat_{mod}"] = np.array(feat_names[mod])
        npz_payload[f"pwmask_{mod}"] = pw_masks[mod]

    out_npz = args.out_dir / "tcga_thca_real_cohort.npz"
    np.savez_compressed(out_npz, **npz_payload)

    cohort_meta = {
        "n_patients": len(patient_ids),
        "pfi_events": int(npz_payload["event"].sum()),
        "pfi_event_rate": round(float(npz_payload["event"].mean()), 4),
        "lnm_valid": int(np.isfinite(npz_payload["lnm_label"]).sum()),
        "lnm_pos": int(np.nansum(npz_payload["lnm_label"])),
        "modality_observed_counts": {m: int(masks[m].sum()) for m in masks},
        "modality_dims": {m: int(arrays[m].shape[1]) for m in arrays},
        "n_pathways": len(pw_names),
        "scrna_bridge": scrna_meta,
        "npz_size_mb": round(out_npz.stat().st_size / (1024**2), 2),
    }
    save_json(cohort_meta, args.out_dir / "tcga_thca_real_cohort_meta.json")
    print("DONE ->", json.dumps(cohort_meta, indent=2))

    # Clean tmp directory
    shutil.rmtree(args.tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
