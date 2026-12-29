#!/usr/bin/env python3
"""Safe selective downloader for GEO thyroid scRNA-seq & spatial transcriptomics datasets.

Default mode is --dry-run (prints exact FTP URLs and sizes). Pass --confirm to download.
For GSE148673 (multi-cancer CopyKAT dataset), --only-atc downloads only the 5 ATC samples
instead of the full multi-cancer RAW.tar.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

GEO_CATALOG = {
    "GSE193581": {
        "desc": "Normal (6) + PTC (7) + ATC (10) scRNA-seq + 9 ATC cell line bulk + celltype annotations",
        "files": [
            "GSE193581_celltype_annotation.txt.gz",
            "GSE193581_ATC_cell_line_bulk_count.txt.gz",
            "GSE193581_RAW.tar",
        ],
        "approx_mb": 181.3,
    },
    "GSE232237": {
        "desc": "PTC (7) + ATC (5) scRNA-seq (note: 12 deposited count.tsv.gz files)",
        "files": ["GSE232237_RAW.tar"],
        "approx_mb": 224.0,
    },
    "GSE184362": {
        "desc": "PTC ecosystem: 158,577 cells, 23 samples (7 T, 6 P, 8 LN, 2 SC) 10x MTX",
        "files": ["GSE184362_RAW.tar"],
        "approx_mb": 926.0,
    },
    "GSE250521": {
        "desc": "Spatial Visium (16: 4N/4PTC/4LPTC/4ATC) + matched scRNA (9: 3N/3PTC/3LPTC)",
        "files": ["GSE250521_RAW.tar"],
        "approx_mb": 1228.8,
    },
    "GSE191288": {
        "desc": "Bilateral PTC (6) + NT (1), 29,561 cells, 10x .h5",
        "files": ["GSE191288_RAW.tar"],
        "approx_mb": 154.0,
    },
    "GSE148673": {
        "desc": "CopyKAT multi-cancer (5 ATC samples + 8 breast cancer samples)",
        "files": ["GSE148673_RAW.tar"],
        "atc_only_files": [
            "GSM4476491_combined_UMIcount_CellTypes_ATC1.txt.gz",
            "GSM4476492_combined_UMIcount_CellTypes_ATC2.txt.gz",
            "GSM4476493_combined_UMIcount_CellTypes_ATC3.txt.gz",
            "GSM4476494_combined_UMIcount_CellTypes_ATC4.txt.gz",
            "GSM4476495_combined_UMIcount_CellTypes_ATC5.txt.gz",
        ],
        "approx_mb": 124.0,
    },
}


def gse_prefix(gse: str) -> str:
    num = gse[3:]
    return "GSE" + num[:-3] + "nnn" if len(num) > 3 else "GSEnnn"


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[SKIP] {dest} already exists.")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(dest, "wb") as fh:
        shutil.copyfileobj(resp, fh, length=1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gse", nargs="+", default=["GSE193581", "GSE232237", "GSE184362"], choices=sorted(GEO_CATALOG.keys()))
    parser.add_argument("--only-atc", action="store_true", help="For GSE148673, download only the 5 ATC samples.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/raw/geo"))
    parser.add_argument("--min-free-gb", type=float, default=5.0)
    parser.add_argument("--confirm", action="store_true", help="Actually download files (otherwise dry-run).")
    args = parser.parse_args()

    total_mb = sum(GEO_CATALOG[g]["approx_mb"] for g in args.gse)
    free_gb = shutil.disk_usage(args.out_dir.anchor or "/").free / (1024**3)
    print(f"Free disk space: {free_gb:.2f} GiB | Estimated max download: {total_mb / 1024:.2f} GiB")

    jobs: list[tuple[str, Path]] = []
    for g in args.gse:
        entry = GEO_CATALOG[g]
        pref = gse_prefix(g)
        base_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{g}/suppl/"
        files = entry["atc_only_files"] if (g == "GSE148673" and args.only_atc) else entry["files"]
        print(f"\n[{g}] {entry['desc']} (~{entry['approx_mb']} MB full archive)")
        for fn in files:
            url = base_url + fn
            dest = args.out_dir / g / fn
            print(f"  {url} -> {dest}")
            jobs.append((url, dest))

    if not args.confirm:
        print("\n[DRY-RUN] No files downloaded. Re-run with --confirm to execute.")
        return

    if free_gb - (total_mb / 1024.0) < args.min_free_gb:
        raise RuntimeError(f"Insufficient disk buffer (free={free_gb:.2f} GiB, need buffer={args.min_free_gb:.2f} GiB).")

    for url, dest in jobs:
        print(f"[DOWNLOAD] {url}")
        download_file(url, dest)
        print(f"[DONE] {dest} ({dest.stat().st_size / (1024**2):.2f} MB)")


if __name__ == "__main__":
    main()
