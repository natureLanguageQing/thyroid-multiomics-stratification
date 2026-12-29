#!/usr/bin/env python3
"""Query NCI GDC REST API for TCGA-THCA open-access file sizes, modality overlap, and clinical stats."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import requests

GDC_FILES = "https://api.gdc.cancer.gov/files"
GDC_CASES = "https://api.gdc.cancer.gov/cases"
GDC_PROJECT = "https://api.gdc.cancer.gov/projects/TCGA-THCA"


def fetch_modality_stats(filters: list[dict]) -> tuple[dict, set[str], set[str]]:
    r = requests.get(
        GDC_FILES,
        params={
            "filters": json.dumps({"op": "and", "content": filters}),
            "fields": "file_id,file_name,file_size,data_format,analysis.workflow_type,cases.submitter_id,cases.samples.sample_type",
            "size": 2000,
        },
        timeout=30,
    )
    r.raise_for_status()
    hits = r.json()["data"]["hits"]
    total_bytes = sum(h.get("file_size", 0) or 0 for h in hits)
    cases: set[str] = set()
    pt_cases: set[str] = set()
    sample_types: collections.Counter[str] = collections.Counter()
    workflows: collections.Counter[str] = collections.Counter()
    for h in hits:
        workflows[(h.get("analysis") or {}).get("workflow_type", "N/A")] += 1
        for c in h.get("cases", []):
            pid = c["submitter_id"]
            cases.add(pid)
            for s in c.get("samples", []):
                st = s.get("sample_type", "Unknown")
                sample_types[st] += 1
                if st == "Primary Tumor":
                    pt_cases.add(pid)
    info = {
        "file_count": len(hits),
        "unique_cases": len(cases),
        "primary_tumor_cases": len(pt_cases),
        "total_size_mb": round(total_bytes / (1024**2), 2),
        "total_size_gb": round(total_bytes / (1024**3), 4),
        "workflows": dict(workflows),
        "sample_types": dict(sample_types),
    }
    return info, cases, pt_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/metadata"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    proj = requests.get(
        GDC_PROJECT,
        params={"expand": "summary,summary.data_categories,summary.experimental_strategies"},
        timeout=30,
    )
    proj.raise_for_status()
    (args.out_dir / "tcga_thca_project_summary.json").write_text(
        json.dumps(proj.json()["data"], indent=2), encoding="utf-8"
    )

    base = [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-THCA"]}},
        {"op": "=", "content": {"field": "access", "value": "open"}},
    ]
    specs = {
        "rnaseq_star_counts": base
        + [
            {"op": "=", "content": {"field": "data_category", "value": "Transcriptome Profiling"}},
            {"op": "=", "content": {"field": "data_type", "value": "Gene Expression Quantification"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "STAR - Counts"}},
        ],
        "cnv_ascat3": base
        + [
            {"op": "=", "content": {"field": "data_type", "value": "Gene Level Copy Number"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "ASCAT3"}},
        ],
        "cnv_ascat2": base
        + [
            {"op": "=", "content": {"field": "data_type", "value": "Gene Level Copy Number"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "ASCAT2"}},
        ],
        "cnv_absolute_liftover": base
        + [
            {"op": "=", "content": {"field": "data_type", "value": "Gene Level Copy Number"}},
            {"op": "=", "content": {"field": "analysis.workflow_type", "value": "ABSOLUTE LiftOver"}},
        ],
        "cnv_masked_segment": base
        + [{"op": "=", "content": {"field": "data_type", "value": "Masked Copy Number Segment"}}],
        "snv_masked_maf": base
        + [{"op": "=", "content": {"field": "data_type", "value": "Masked Somatic Mutation"}}],
        "methylation_beta": base
        + [{"op": "=", "content": {"field": "data_type", "value": "Methylation Beta Value"}}],
        "mirna_isoform": base
        + [{"op": "=", "content": {"field": "data_type", "value": "miRNA Expression Quantification"}}],
        "rppa_protein": base
        + [{"op": "=", "content": {"field": "data_category", "value": "Proteome Profiling"}}],
        "clinical_bcr_xml": base
        + [
            {"op": "=", "content": {"field": "data_category", "value": "Clinical"}},
            {"op": "=", "content": {"field": "data_format", "value": "BCR XML"}},
        ],
    }

    summary: dict[str, dict] = {}
    pt_sets: dict[str, set[str]] = {}
    for name, flt in specs.items():
        info, _, pt = fetch_modality_stats(flt)
        summary[name] = info
        pt_sets[name] = pt
        print(f"{name:22s} | files={info['file_count']:4d} | pt_cases={info['primary_tumor_cases']:3d} | size={info['total_size_mb']:8.2f} MB")

    overlaps = {
        "rna_ascat3_snv_pt": len(pt_sets["rnaseq_star_counts"] & pt_sets["cnv_ascat3"] & pt_sets["snv_masked_maf"]),
        "rna_ascat2_snv_pt": len(pt_sets["rnaseq_star_counts"] & pt_sets["cnv_ascat2"] & pt_sets["snv_masked_maf"]),
        "rna_ascat3_snv_meth_pt": len(
            pt_sets["rnaseq_star_counts"] & pt_sets["cnv_ascat3"] & pt_sets["snv_masked_maf"] & pt_sets["methylation_beta"]
        ),
    }
    print("Primary Tumor overlaps:", overlaps)
    (args.out_dir / "tcga_thca_gdc_file_summary.json").write_text(
        json.dumps({"modalities": summary, "overlaps": overlaps}, indent=2), encoding="utf-8"
    )

    rc = requests.get(
        GDC_CASES,
        params={
            "filters": json.dumps({"op": "=", "content": {"field": "project.project_id", "value": "TCGA-THCA"}}),
            "fields": ",".join([
                "case_id", "submitter_id",
                "demographic.vital_status", "demographic.days_to_death", "demographic.gender", "demographic.age_at_index", "demographic.race",
                "diagnoses.primary_diagnosis", "diagnoses.tissue_or_organ_of_origin", "diagnoses.diagnosis_is_primary_disease",
                "diagnoses.ajcc_pathologic_stage", "diagnoses.ajcc_pathologic_t", "diagnoses.ajcc_pathologic_n", "diagnoses.ajcc_pathologic_m",
                "diagnoses.days_to_last_follow_up", "diagnoses.days_to_recurrence", "diagnoses.progression_or_recurrence",
                "follow_ups.days_to_follow_up", "follow_ups.progression_or_recurrence",
                "follow_ups.days_to_progression", "follow_ups.days_to_recurrence", "follow_ups.disease_response",
            ]),
            "size": 1000,
        },
        timeout=30,
    )
    rc.raise_for_status()
    hits = rc.json()["data"]["hits"]
    (args.out_dir / "tcga_thca_cases_raw.json").write_text(json.dumps(hits, indent=2), encoding="utf-8")
    print(f"Saved {len(hits)} clinical cases to {args.out_dir / 'tcga_thca_cases_raw.json'}")


if __name__ == "__main__":
    main()
