#!/usr/bin/env python3
"""Safe NCI GDC downloader / manifest builder for TCGA-THCA.

Default mode is --dry-run: queries exact file count & total size, verifies local free disk
space, and writes a GDC manifest TSV without downloading large sequencing matrices.
Pass --confirm to actually download the selected modality (or use gdc-client for >2 GB sets).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import requests

GDC_FILES = "https://api.gdc.cancer.gov/files"
GDC_DATA = "https://api.gdc.cancer.gov/data"

MODALITY_FILTERS = {
    "snv_maf": [
        {"op": "=", "content": {"field": "data_type", "value": "Masked Somatic Mutation"}},
    ],
    "cnv_segment": [
        {"op": "=", "content": {"field": "data_type", "value": "Masked Copy Number Segment"}},
    ],
    "cnv_ascat3": [
        {"op": "=", "content": {"field": "data_type", "value": "Gene Level Copy Number"}},
        {"op": "=", "content": {"field": "analysis.workflow_type", "value": "ASCAT3"}},
    ],
    "rnaseq_star": [
        {"op": "=", "content": {"field": "data_category", "value": "Transcriptome Profiling"}},
        {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
        {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
    ],
    "mirna": [
        {"op": "=", "content": {"field": "data_type", "value": "miRNA Expression Quantification"}},
    ],
    "rppa": [
        {"op": "=", "content": {"field": "data_category", "value": "Proteome Profiling"}},
    ],
    "clinical_xml": [
        {"op": "=", "content": {"field": "data_category", "value": "Clinical"}},
        {"op": "=", "content": {"field": "data_format", "value": "BCR XML"}},
    ],
    "meth_beta": [
        {"op": "=", "content": {"field": "data_type", "value": "Methylation Beta Value"}},
    ],
}

# Supplementary consolidated clinical endpoint (Liu et al. Cell 2018 Pan-Cancer Clinical Data Resource)
EXTERNAL_REFERENCES = {
    "tcga_cdr_pfi": "https://gdc.cancer.gov/about-data/publications/pancanatlas (TCGA-CDR-SupplementalTableS1.xlsx)",
    "xena_toil_rnaseq": "https://xenabrowser.net/datapages/?cohort=TCGA%20Thyroid%20Cancer%20(THCA)",
}


def query_manifest_hits(modality: str) -> list[dict]:
    base = [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-THCA"]}},
        {"op": "=", "content": {"field": "access", "value": "open"}},
    ]
    r = requests.get(
        GDC_FILES,
        params={
            "filters": json.dumps({"op": "and", "content": base + MODALITY_FILTERS[modality]}),
            "fields": "file_id,file_name,md5sum,file_size,state",
            "size": 2000,
        },
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["data"]["hits"]


def write_gdc_manifest(hits: list[dict], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["id\tfilename\tmd5\tsize\tstate"]
    for h in hits:
        lines.append(
            f"{h['file_id']}\t{h['file_name']}\t{h.get('md5sum','')}\t{h.get('file_size',0)}\t{h.get('state','')}"
        )
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=["snv_maf", "cnv_segment", "cnv_ascat3", "rnaseq_star", "clinical_xml"],
        choices=sorted(MODALITY_FILTERS.keys()),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/tcga_thca"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/metadata/gdc_manifests"))
    parser.add_argument("--min-free-gb", type=float, default=5.0, help="Safety buffer left free on disk.")
    parser.add_argument("--confirm", action="store_true", help="Actually download files (otherwise dry-run).")
    args = parser.parse_args()

    free_gb = shutil.disk_usage(args.out_dir.anchor or "/").free / (1024**3)
    print(f"Free disk space: {free_gb:.2f} GiB (safety buffer: {args.min_free_gb:.2f} GiB)")

    total_all_gb = 0.0
    plan = {}
    for mod in args.modalities:
        hits = query_manifest_hits(mod)
        sz_gb = sum(h.get("file_size", 0) or 0 for h in hits) / (1024**3)
        total_all_gb += sz_gb
        mpath = args.manifest_dir / f"tcga_thca_{mod}_manifest.tsv"
        write_gdc_manifest(hits, mpath)
        plan[mod] = (hits, sz_gb, mpath)
        print(f"[PLAN] {mod:14s}: {len(hits):4d} files | {sz_gb:.3f} GiB | manifest -> {mpath}")

    print(f"Total selected size: {total_all_gb:.3f} GiB")
    print("Recommended external clinical/harmonized references:")
    for k, v in EXTERNAL_REFERENCES.items():
        print(f"  - {k}: {v}")

    if not args.confirm:
        print("\n[DRY-RUN] No files downloaded. Re-run with --confirm after reviewing sizes.")
        print("Tip for large sets (>2 GiB): gdc-client download -m <manifest.tsv> -d data/raw/tcga_thca/<mod>")
        return

    if free_gb - total_all_gb < args.min_free_gb:
        raise RuntimeError(
            f"Aborting download: free={free_gb:.2f} GiB, required={total_all_gb:.2f} GiB + "
            f"{args.min_free_gb:.2f} GiB buffer."
        )

    for mod, (hits, _, _) in plan.items():
        mod_dir = args.out_dir / mod
        mod_dir.mkdir(parents=True, exist_ok=True)
        # Batch download via POST /data (chunked to keep archives manageable)
        ids = [h["file_id"] for h in hits]
        batch_size = 50
        for i in range(0, len(ids), batch_size):
            chunk = ids[i : i + batch_size]
            tar_path = mod_dir / f"{mod}_part_{i // batch_size:03d}.tar.gz"
            if tar_path.exists():
                print(f"[SKIP] {tar_path} already exists.")
                continue
            print(f"[DOWNLOAD] {mod} batch {i // batch_size + 1} ({len(chunk)} files) -> {tar_path}")
            with requests.post(GDC_DATA, json={"ids": chunk}, stream=True, timeout=300) as resp:
                resp.raise_for_status()
                with open(tar_path, "wb") as fh:
                    for block in resp.iter_content(chunk_size=1024 * 1024):
                        if block:
                            fh.write(block)


if __name__ == "__main__":
    main()
