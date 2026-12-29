#!/usr/bin/env python3
"""Inspect GEO thyroid scRNA-seq / spatial / bulk dataset metadata and supplementary file sizes."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path

DEFAULT_GSES = [
    "GSE184362",  # PTC ecosystems (158,577 cells, 23 samples, 926 MB)
    "GSE193581",  # Normal + PTC + ATC anaplastic transformation (23 scRNA + 9 bulk, 181 MB)
    "GSE232237",  # PTC + ATC metabolic multi-omics scRNA (12 deposited files, 224 MB)
    "GSE250521",  # Spatial Visium + matched scRNA Normal/PTC/LPTC/ATC (25 samples, 1.2 GB)
    "GSE148673",  # Multi-cancer CopyKAT (contains 5 ATC samples; 124 MB total)
    "GSE191288",  # Bilateral PTC + normal (7 h5 files, 29,561 cells, 154 MB)
]


def gse_prefix(gse: str) -> str:
    num = gse[3:]
    return "GSE" + num[:-3] + "nnn" if len(num) > 3 else "GSEnnn"


def parse_size_bytes(sz: str) -> int:
    if sz == "-":
        return 0
    mult = 1
    if sz.endswith("K"):
        mult, sz = 1024, sz[:-1]
    elif sz.endswith("M"):
        mult, sz = 1024**2, sz[:-1]
    elif sz.endswith("G"):
        mult, sz = 1024**3, sz[:-1]
    try:
        return int(float(sz) * mult)
    except ValueError:
        return 0


def fetch_url_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def inspect_gse(gse: str, save_filelists_dir: Path) -> dict:
    info: dict = {"gse": gse}
    brief_url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=brief"
    txt = fetch_url_text(brief_url)
    info["title"] = ""
    info["status"] = ""
    info["summary"] = ""
    info["overall_design"] = ""
    info["n_samples"] = 0
    info["pubmed_ids"] = []
    for line in txt.splitlines():
        if line.startswith("!Series_title = "):
            info["title"] = line.split(" = ", 1)[1]
        elif line.startswith("!Series_status = "):
            info["status"] = line.split(" = ", 1)[1]
        elif line.startswith("!Series_summary = "):
            info["summary"] += line.split(" = ", 1)[1] + " "
        elif line.startswith("!Series_overall_design = "):
            info["overall_design"] += line.split(" = ", 1)[1] + " "
        elif line.startswith("!Series_sample_id = "):
            info["n_samples"] += 1
        elif line.startswith("!Series_pubmed_id = "):
            info["pubmed_ids"].append(line.split(" = ", 1)[1])
    info["summary"] = info["summary"].strip()
    info["overall_design"] = info["overall_design"].strip()

    pref = gse_prefix(gse)
    suppl_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/suppl/"
    info["suppl_dir_url"] = suppl_url
    try:
        html = fetch_url_text(suppl_url)
        rows = []
        for m in re.finditer(
            r'<a href="([^"]+)">[^<]+</a>\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+([\d.]+[KMG]?|-)', html
        ):
            name, dt, sz = m.group(1), m.group(2), m.group(3)
            if name.startswith("?") or name.startswith("/") or name == "../":
                continue
            rows.append({"name": name, "date": dt, "size": sz})
        info["suppl_files"] = rows
        info["suppl_total_mb_approx"] = round(sum(parse_size_bytes(r["size"]) for r in rows) / (1024**2), 2)
    except Exception as exc:
        info["suppl_error"] = str(exc)

    try:
        fl_txt = fetch_url_text(suppl_url + "filelist.txt")
        save_filelists_dir.mkdir(parents=True, exist_ok=True)
        (save_filelists_dir / f"{gse}_filelist.txt").write_text(fl_txt, encoding="utf-8")
    except Exception as exc:
        info["filelist_error"] = str(exc)
    return info


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gse", nargs="+", default=DEFAULT_GSES)
    parser.add_argument("--out", type=Path, default=Path("data/metadata/geo_scrna_candidates.json"))
    args = parser.parse_args()
    fl_dir = args.out.parent / "geo_filelists"
    results = {}
    for gse in args.gse:
        try:
            res = inspect_gse(gse, fl_dir)
            results[gse] = res
            print(
                f"{gse} | samples={res.get('n_samples')} | size≈{res.get('suppl_total_mb_approx')} MB | "
                f"PMID={res.get('pubmed_ids')} | {res.get('title', '')[:70]}"
            )
        except Exception as exc:
            results[gse] = {"gse": gse, "error": str(exc)}
            print(f"{gse} | ERROR: {exc}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
