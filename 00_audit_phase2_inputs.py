from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PHASE2 = ROOT / "work" / "phase2_longterm"
PHASE3 = ROOT / "work" / "phase3_europe_release2"

MANIFEST_DIR = PHASE3 / "input_manifest"
QA_DIR = PHASE3 / "qa"

CANDIDATE_GROUPS = {
    "annual_city_panel": [
        "phase2*city*year*.parquet",
        "*multimetric*panel*.parquet",
        "*city_year*.parquet",
    ],
    "city_metric_trends": [
        "*city_metric_trends*1991*2025*.parquet",
        "*city*metric*trend*.parquet",
    ],
    "rank_mobility": [
        "*rank*mobility*.parquet",
        "*temporal*rank*stability*.parquet",
    ],
    "metric_disagreement": [
        "*metric*disagreement*.parquet",
        "*cross*metric*.parquet",
    ],
    "regional_heterogeneity": [
        "*regional*heterogeneity*.parquet",
        "*region*heterogeneity*.parquet",
    ],
    "typology_assignments": [
        "*city*typology*.parquet",
        "*cluster*assignment*.parquet",
        "*typology*assignment*.parquet",
    ],
    "typology_validation": [
        "*typology*validation*.parquet",
        "*cluster*validation*.parquet",
    ],
    "figure06_sources": ["fig06*.parquet", "fig06*.csv"],
    "figure07_sources": ["fig07*.parquet", "fig07*.csv"],
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def inspect_table(path: Path) -> dict:
    out = {"rows": None, "columns": None, "column_names": None, "error": None}
    try:
        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
        else:
            return out
        out["rows"] = int(len(df))
        out["columns"] = int(len(df.columns))
        out["column_names"] = list(map(str, df.columns))
    except Exception as exc:
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out

def find_candidates(patterns: list[str]) -> list[Path]:
    found = []
    if PHASE2.exists():
        for pattern in patterns:
            found.extend(PHASE2.rglob(pattern))
    unique = {str(p.resolve()).lower(): p.resolve() for p in found if p.is_file()}
    return sorted(unique.values(), key=lambda p: str(p).lower())

def score_candidate(group: str, path: Path, meta: dict) -> int:
    name = path.name.lower()
    score = 0
    if path.suffix.lower() == ".parquet":
        score += 5
    if "final" in name:
        score += 3
    if "phase2" in name:
        score += 2
    if "1991" in name and "2025" in name:
        score += 3
    if meta.get("rows") == 38500:
        score += 10
    if group == "city_metric_trends" and meta.get("rows") == 1100:
        score += 8
    if group.startswith("typology") and meta.get("rows") == 1100:
        score += 8
    if "source_tables" in str(path).lower():
        score += 2
    return score

def main() -> None:
    print("=" * 100)
    print("ORBIDENSE / PHASE 3 / EUROPE RELEASE 2")
    print("STEP 00 — PHASE-2 INPUT AUDIT")
    print("=" * 100)

    if not PHASE2.exists():
        raise SystemExit(f"Phase-2 directory not found: {PHASE2}")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    all_records = []
    groups_out = {}

    for group, patterns in CANDIDATE_GROUPS.items():
        records = []
        for path in find_candidates(patterns):
            meta = inspect_table(path)
            record = {
                "group": group,
                "path": str(path.relative_to(ROOT)),
                "filename": path.name,
                "suffix": path.suffix.lower(),
                "size_bytes": int(path.stat().st_size),
                "modified_utc": datetime.fromtimestamp(
                    path.stat().st_mtime, tz=timezone.utc
                ).isoformat(),
                "sha256": sha256(path),
                **meta,
            }
            record["candidate_score"] = score_candidate(group, path, record)
            records.append(record)
            all_records.append(record)

        records.sort(key=lambda x: (-x["candidate_score"], x["path"].lower()))
        groups_out[group] = {
            "patterns": patterns,
            "candidate_count": len(records),
            "candidates": records,
            "provisional_best_candidate": records[0]["path"] if records else None,
        }

    annual_38500 = [
        x for x in groups_out["annual_city_panel"]["candidates"]
        if x.get("rows") == 38500
    ]
    trend_1100 = [
        x for x in groups_out["city_metric_trends"]["candidates"]
        if x.get("rows") == 1100
    ]

    checks = {
        "phase2_directory_exists": PHASE2.exists(),
        "found_any_candidate_files": bool(all_records),
        "found_38500_row_city_year_candidate": bool(annual_38500),
        "found_1100_row_city_trend_candidate": bool(trend_1100),
        "found_metric_disagreement_candidate":
            groups_out["metric_disagreement"]["candidate_count"] > 0,
        "found_typology_candidate":
            groups_out["typology_assignments"]["candidate_count"] > 0
            or groups_out["figure06_sources"]["candidate_count"] > 0,
        "found_robustness_candidate":
            groups_out["figure07_sources"]["candidate_count"] > 0,
    }

    manifest = {
        "release": "Europe Release 2",
        "step": "00",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(ROOT),
        "phase2_root": str(PHASE2),
        "scientific_safeguards": {
            "trend_refitting": False,
            "hac_recomputation": False,
            "fdr_recomputation": False,
            "clustering_rerun": False,
            "phase2_files_modified": False,
        },
        "candidate_groups": groups_out,
    }

    qa = {
        "release": "Europe Release 2",
        "step": "00",
        "checks": checks,
        "candidate_files_total": len(all_records),
        "annual_38500_candidates": [x["path"] for x in annual_38500],
        "trend_1100_candidates": [x["path"] for x in trend_1100],
        "status": "PASS" if all(checks.values()) else "REVIEW_REQUIRED",
        "next_step": "Manually confirm canonical Phase-2 inputs before any new analysis.",
    }

    manifest_file = MANIFEST_DIR / "release2_input_manifest.json"
    qa_file = QA_DIR / "step00_phase2_input_audit.json"
    inventory_file = QA_DIR / "step00_phase2_inventory.csv"

    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    qa_file.write_text(json.dumps(qa, indent=2), encoding="utf-8")

    pd.DataFrame(all_records).to_csv(inventory_file, index=False)

    for group, content in groups_out.items():
        print(f"{group:28s}: {content['candidate_count']:3d} candidate(s)")
        print("  best:", content["provisional_best_candidate"])

    print("\nCORE CHECKS")
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'REVIEW'}] {name}")

    print("\nOUTPUTS")
    print(manifest_file)
    print(qa_file)
    print(inventory_file)
    print("\nSTEP 00 STATUS:", qa["status"])

if __name__ == "__main__":
    main()
