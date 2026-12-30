#!/usr/bin/env python3
"""Phase 4 Step 1: Enrich TCGA-THCA cohort with multi-cohort GEO scRNA-seq (GSE232237 + GSE184362).

Zero-leakage external biological bridge:
- Reuses prebuilt TCGA-THCA cohort (which already includes GSE193581 Normal/PTC/ATC bridge).
- Streams GSE232237 (7 PTC + 5 ATC, 224 MB) in float32 chunks -> independent ATC-vs-PTC axis.
- Streams GSE184362 (7 Primary T + 6 Para-tumor P + 8 LN Met + 2 Distant SC Met, 926 MB)
  via scipy.sparse 10x MTX -> Tumor-vs-Para, LNM-vs-Primary, and Distant-Met-vs-Primary axes.
- Projects all external single-cell axes onto TCGA-THCA bulk log2(TPM+1) RNA-seq (using
  per-sample z-scores / gene-set differences — no TCGA clinical labels ever touched!).
"""

from __future__ import annotations

import argparse
import gc
import gzip
import io
import json
import re
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.io import mmread

GSE232237_TAR = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE232nnn/GSE232237/suppl/GSE232237_RAW.tar"
GSE184362_TAR = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE184nnn/GSE184362/suppl/GSE184362_RAW.tar"


def download_with_retry(url: str, dest: Path, max_retries: int = 5) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"  [SKIP] {dest} already exists ({dest.stat().st_size / (1024**2):.1f} MB)", flush=True)
        return
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"  [DOWNLOAD] {url} (attempt {attempt}/{max_retries})", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "thca-multiomics-research/0.1"})
            with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as out:
                shutil.copyfileobj(r, out, length=1024 * 1024)
            print(f"  [DONE] {dest.name} ({dest.stat().st_size / (1024**2):.1f} MB)", flush=True)
            return
        except Exception as exc:
            last_err = exc
            dest.unlink(missing_ok=True)
            time.sleep(min(5 * attempt, 30))
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def _contrast_top_genes(
    group_a: pd.DataFrame,
    group_b: pd.DataFrame,
    top_k: int = 50,
) -> Tuple[List[str], List[str]]:
    """Compute log2(mean CP10K + 1) fold-change between two sample pseudobulk groups (genes x samples)."""
    mu_a = np.log2(group_a.mean(axis=1).clip(lower=0.0) + 1.0)
    mu_b = np.log2(group_b.mean(axis=1).clip(lower=0.0) + 1.0)
    lfc = mu_a - mu_b
    up = lfc.nlargest(top_k).index.tolist()
    dn = lfc.nsmallest(top_k).index.tolist()
    return up, dn


def extract_gse232237_signatures(bulk_genes: set[str], tmp_dir: Path) -> Tuple[Dict[str, List[str]], dict]:
    """Stream GSE232237 (7 PTC + 5 ATC .count.tsv.gz) -> sample pseudobulks -> ATC vs PTC genes."""
    print("[1/2] Processing GEO GSE232237 (7 PTC + 5 ATC)...", flush=True)
    tar_path = tmp_dir / "GSE232237_RAW.tar"
    download_with_retry(GSE232237_TAR, tar_path)

    sample_pb: Dict[str, pd.Series] = {}
    sample_group: Dict[str, str] = {}

    with tarfile.open(tar_path, "r") as tf:
        for mem in tf.getmembers():
            if not mem.isfile() or not mem.name.endswith(".count.tsv.gz"):
                continue
            fname = Path(mem.name).name
            m = re.search(r"_(PT|AT)\d+", fname)
            grp = "ATC" if (m and m.group(1) == "AT") else "PTC"
            sid = fname.replace(".count.tsv.gz", "")
            fobj = tf.extractfile(mem)
            if fobj is None:
                continue
            raw_bytes = gzip.decompress(fobj.read())
            # Stream in chunks to keep RAM < 300 MB
            lib: np.ndarray | None = None
            gene_sums: List[pd.Series] = []
            for chunk in pd.read_csv(io.BytesIO(raw_bytes), sep="\t", index_col=0, chunksize=2500):
                vals = chunk.to_numpy(dtype=np.float32, copy=False)
                if lib is None:
                    lib = np.zeros(vals.shape[1], dtype=np.float64)
                lib += vals.sum(axis=0, dtype=np.float64)
                idx_upper = pd.Index([str(g).strip().upper() for g in chunk.index])
                chunk.index = idx_upper
                keep = chunk.index.isin(bulk_genes)
                if keep.any():
                    gene_sums.append(chunk.loc[keep].astype(np.float32))
            del raw_bytes
            if not gene_sums or lib is None or len(lib) == 0:
                continue
            sub = pd.concat(gene_sums, axis=0)
            del gene_sums
            scale = (1e4 / np.maximum(lib, 1.0)).astype(np.float32)
            # Mean CP10K across all cells in this sample
            cp_mean = (sub.to_numpy(dtype=np.float32, copy=False) * scale[None, :]).mean(axis=1)
            s = pd.Series(cp_mean, index=sub.index).groupby(level=0).sum()
            sample_pb[sid] = s
            sample_group[sid] = grp
            print(f"  [GSE232237] {sid} ({grp}): cells={len(lib)}, matched_genes={len(s)}", flush=True)
            del sub
            gc.collect()

    tar_path.unlink(missing_ok=True)
    pb_df = pd.DataFrame(sample_pb).fillna(0.0)
    atc_cols = [c for c in pb_df.columns if sample_group[c] == "ATC"]
    ptc_cols = [c for c in pb_df.columns if sample_group[c] == "PTC"]
    up_atc, dn_atc = _contrast_top_genes(pb_df[atc_cols], pb_df[ptc_cols], top_k=50)
    sigs = {"gse232237_atc_up": up_atc, "gse232237_ptc_up": dn_atc}
    meta = {"n_ptc": len(ptc_cols), "n_atc": len(atc_cols), "genes_overlap": len(pb_df)}
    print(f"  GSE232237 done: {meta}", flush=True)
    return sigs, meta


def extract_gse184362_signatures(bulk_genes: set[str], tmp_dir: Path) -> Tuple[Dict[str, List[str]], dict]:
    """Stream GSE184362 10x MTX (7 T, 6 P, 8 LN, 2 SC) -> metastasis & progression gene programs."""
    print("[2/2] Processing GEO GSE184362 (158k cells: 7T / 6P / 8LN / 2SC)...", flush=True)
    tar_path = tmp_dir / "GSE184362_RAW.tar"
    download_with_retry(GSE184362_TAR, tar_path)

    # Index archive members by sample prefix (e.g. GSM5585102_PTC1_T)
    prefix_files: Dict[str, Dict[str, tarfile.TarInfo]] = {}
    with tarfile.open(tar_path, "r") as tf:
        for mem in tf.getmembers():
            if not mem.isfile():
                continue
            name = Path(mem.name).name
            m = re.match(r"^(.+)_(barcodes\.tsv\.gz|features\.tsv\.gz|matrix\.mtx\.gz)$", name)
            if not m:
                continue
            pref, kind = m.group(1), m.group(2)
            prefix_files.setdefault(pref, {})[kind] = mem

        sample_pb: Dict[str, pd.Series] = {}
        sample_group: Dict[str, str] = {}

        for pref, fdict in sorted(prefix_files.items()):
            if "features.tsv.gz" not in fdict or "matrix.mtx.gz" not in fdict:
                continue
            if pref.endswith("_T"):
                grp = "Primary_T"
            elif pref.endswith("_P"):
                grp = "Para_P"
            elif "LN" in pref:
                grp = "LN_Met"
            elif pref.endswith("_SC"):
                grp = "Distant_SC"
            else:
                grp = "Other"

            feat_bytes = gzip.decompress(tf.extractfile(fdict["features.tsv.gz"]).read())
            feat_df = pd.read_csv(io.BytesIO(feat_bytes), sep="\t", header=None)
            genes = [str(g).strip().upper() for g in (feat_df[1] if feat_df.shape[1] >= 2 else feat_df[0])]

            mtx_bytes = gzip.decompress(tf.extractfile(fdict["matrix.mtx.gz"]).read())
            mat = mmread(io.BytesIO(mtx_bytes)).tocsc().astype(np.float32)  # (n_genes, n_cells)
            del feat_bytes, mtx_bytes

            n_cells = mat.shape[1]
            col_sums = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
            inv_lib = (1e4 / np.maximum(col_sums, 1.0)).astype(np.float32)
            # Multiply columns by inv_lib via sparse right-diagonal product -> mean CP10K per gene
            from scipy.sparse import diags

            cp10k_mean = np.asarray((mat @ diags(inv_lib)).mean(axis=1)).ravel().astype(np.float32)
            s = pd.Series(cp10k_mean, index=genes)
            s = s[s.index.isin(bulk_genes)].groupby(level=0).sum()
            sample_pb[pref] = s
            sample_group[pref] = grp
            print(f"  [GSE184362] {pref:24s} ({grp:10s}): cells={n_cells:5d}, matched_genes={len(s)}", flush=True)
            del mat, cp10k_mean
            gc.collect()

    tar_path.unlink(missing_ok=True)
    pb_df = pd.DataFrame(sample_pb).fillna(0.0)
    t_cols = [c for c in pb_df.columns if sample_group[c] == "Primary_T"]
    p_cols = [c for c in pb_df.columns if sample_group[c] == "Para_P"]
    ln_cols = [c for c in pb_df.columns if sample_group[c] == "LN_Met"]
    sc_cols = [c for c in pb_df.columns if sample_group[c] == "Distant_SC"]

    lnm_up, lnm_dn = _contrast_top_genes(pb_df[ln_cols], pb_df[t_cols], top_k=50)
    dist_up, dist_dn = _contrast_top_genes(pb_df[sc_cols], pb_df[t_cols], top_k=50)
    tum_up, tum_dn = _contrast_top_genes(pb_df[t_cols], pb_df[p_cols], top_k=50)

    sigs = {
        "gse184362_lnm_up": lnm_up,
        "gse184362_lnm_dn": lnm_dn,
        "gse184362_dist_up": dist_up,
        "gse184362_dist_dn": dist_dn,
        "gse184362_tumor_up": tum_up,
        "gse184362_para_up": tum_dn,
    }
    meta = {
        "n_primary_t": len(t_cols),
        "n_para_p": len(p_cols),
        "n_ln_met": len(ln_cols),
        "n_distant_sc": len(sc_cols),
        "genes_overlap": len(pb_df),
    }
    print(f"  GSE184362 done: {meta}", flush=True)
    return sigs, meta


def project_signatures_to_bulk(rna_df: pd.DataFrame, sigs: Dict[str, List[str]]) -> pd.DataFrame:
    """Compute zero-label-leakage per-gene z-score signature projections onto bulk log2(TPM+1)."""
    z = (rna_df - rna_df.mean(axis=0)) / rna_df.std(axis=0).replace(0.0, 1.0)
    cols: Dict[str, pd.Series] = {}
    for name, genes in sigs.items():
        present = [g for g in genes if g in z.columns]
        if len(present) >= 5:
            cols[name] = z[present].mean(axis=1)
    df = pd.DataFrame(cols, index=rna_df.index).astype(np.float32)
    # Derived biological contrast axes
    if "gse232237_atc_up" in df and "gse232237_ptc_up" in df:
        df["gse232237_dediff_axis"] = df["gse232237_atc_up"] - df["gse232237_ptc_up"]
    if "gse184362_lnm_up" in df and "gse184362_lnm_dn" in df:
        df["gse184362_lnm_axis"] = df["gse184362_lnm_up"] - df["gse184362_lnm_dn"]
    if "gse184362_dist_up" in df and "gse184362_dist_dn" in df:
        df["gse184362_distant_axis"] = df["gse184362_dist_up"] - df["gse184362_dist_dn"]
    if "gse184362_tumor_up" in df and "gse184362_para_up" in df:
        df["gse184362_malignancy_axis"] = df["gse184362_tumor_up"] - df["gse184362_para_up"]
    return df.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-npz", type=Path, default=Path("data/processed/tcga_thca_real_cohort.npz"))
    parser.add_argument("--base-meta", type=Path, default=Path("data/processed/tcga_thca_real_cohort_meta.json"))
    parser.add_argument("--out-npz", type=Path, default=Path("data/processed/tcga_thca_v3_multicohort.npz"))
    parser.add_argument("--out-meta", type=Path, default=Path("data/processed/tcga_thca_v3_multicohort_meta.json"))
    parser.add_argument("--tmp-dir", type=Path, default=Path("data/raw/tmp_v3"))
    args = parser.parse_args()

    d = np.load(args.base_npz, allow_pickle=True)
    payload = {k: d[k] for k in d.files}

    pids = [str(x) for x in payload["patient_ids"].tolist()]
    rna_genes = [str(x).upper() for x in payload["feat_rna"].tolist()]
    rna_df = pd.DataFrame(payload["mod_rna"], index=pids, columns=rna_genes)
    bulk_gene_set = set(rna_genes)

    sigs_232, meta_232 = extract_gse232237_signatures(bulk_gene_set, args.tmp_dir)
    sigs_184, meta_184 = extract_gse184362_signatures(bulk_gene_set, args.tmp_dir)

    df_232 = project_signatures_to_bulk(rna_df, sigs_232)
    df_184 = project_signatures_to_bulk(rna_df, sigs_184)

    # Keep original GSE193581 scRNA features intact, and also store cohort-tagged blocks for clean ablation
    base_scrna = payload["mod_scrna_state"].astype(np.float32)
    base_scrna_names = [str(x) for x in payload["feat_scrna_state"].tolist()]

    # Cross-cohort consensus dedifferentiation axis (mean of GSE193581 + GSE232237 dediff axes)
    consensus_cols = {}
    if "gse193581_dediff_axis" in base_scrna_names and "gse232237_dediff_axis" in df_232.columns:
        idx_193 = base_scrna_names.index("gse193581_dediff_axis")
        a = base_scrna[:, idx_193]
        b = df_232["gse232237_dediff_axis"].to_numpy(dtype=np.float32)
        a_z = (a - a.mean()) / max(float(a.std()), 1e-6)
        b_z = (b - b.mean()) / max(float(b.std()), 1e-6)
        consensus_cols["consensus_atc_dediff_axis"] = 0.5 * (a_z + b_z)
    df_cons = pd.DataFrame(consensus_cols, index=pids).astype(np.float32)

    all_scrna = np.concatenate(
        [base_scrna, df_232.to_numpy(dtype=np.float32), df_184.to_numpy(dtype=np.float32), df_cons.to_numpy(dtype=np.float32)],
        axis=1,
    ).astype(np.float32)
    all_scrna_names = base_scrna_names + list(df_232.columns) + list(df_184.columns) + list(df_cons.columns)

    n_pw = payload["pwmask_scrna_state"].shape[1]
    payload["mod_scrna_gse193581"] = base_scrna
    payload["mask_scrna_gse193581"] = payload["mask_scrna_state"].copy()
    payload["feat_scrna_gse193581"] = np.array(base_scrna_names)
    payload["pwmask_scrna_gse193581"] = np.ones((base_scrna.shape[1], n_pw), dtype=np.float32)

    payload["mod_scrna_gse232237"] = df_232.to_numpy(dtype=np.float32)
    payload["mask_scrna_gse232237"] = np.ones(len(pids), dtype=bool)
    payload["feat_scrna_gse232237"] = np.array(list(df_232.columns))
    payload["pwmask_scrna_gse232237"] = np.ones((df_232.shape[1], n_pw), dtype=np.float32)

    payload["mod_scrna_gse184362"] = df_184.to_numpy(dtype=np.float32)
    payload["mask_scrna_gse184362"] = np.ones(len(pids), dtype=bool)
    payload["feat_scrna_gse184362"] = np.array(list(df_184.columns))
    payload["pwmask_scrna_gse184362"] = np.ones((df_184.shape[1], n_pw), dtype=np.float32)

    # Replace combined scrna_state with all-3-cohort enriched matrix
    payload["mod_scrna_state"] = all_scrna
    payload["feat_scrna_state"] = np.array(all_scrna_names)
    payload["pwmask_scrna_state"] = np.ones((all_scrna.shape[1], n_pw), dtype=np.float32)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, **payload)

    base_meta = json.loads(args.base_meta.read_text(encoding="utf-8")) if args.base_meta.exists() else {}
    v3_meta = dict(base_meta)
    v3_meta["v3_multicohort_scrna"] = {
        "gse193581_dim": len(base_scrna_names),
        "gse232237": meta_232,
        "gse232237_dim": df_232.shape[1],
        "gse184362": meta_184,
        "gse184362_dim": df_184.shape[1],
        "total_scrna_dim": len(all_scrna_names),
        "all_scrna_features": all_scrna_names,
    }
    v3_meta["v3_npz_size_mb"] = round(args.out_npz.stat().st_size / (1024**2), 2)
    args.out_meta.write_text(json.dumps(v3_meta, indent=2), encoding="utf-8")
    shutil.rmtree(args.tmp_dir, ignore_errors=True)
    print("DONE ->", json.dumps(v3_meta["v3_multicohort_scrna"], indent=2), flush=True)


if __name__ == "__main__":
    main()
