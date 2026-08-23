"""
ORBIDENSE / HEAT MODELING
STEP 50I — FINAL STEP-50 SCIENTIFIC PRODUCT AUDIT / MANIFEST

Purpose
-------
Final audit and freeze of the Step-50 scientific visual-product package.

This script DOES NOT:
    - recompute scientific analyses
    - recompute trends
    - recompute rank mobility
    - recompute typologies
    - modify frozen Step 44–47 scientific outputs
    - modify Step 50B–50H figures

It only:
    1. verifies primary figures,
    2. verifies vector PDFs,
    3. audits Step 50B–50H QA files,
    4. supports both historical and current QA schemas,
    5. audits captions,
    6. audits machine-readable source tables,
    7. inventories the Step-50 package,
    8. computes SHA-256 hashes,
    9. writes a final manifest,
    10. writes a final audit report,
    11. writes a final QA JSON,
    12. determines whether Step 50 can be scientifically frozen.

Important
---------
Missing captions for Figures 1–4 are currently NON-FATAL.
They can be completed during the later professional visual-production stage.

Scientific authority remains the frozen upstream Phase-2 outputs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# =============================================================================
# CONFIGURATION
# =============================================================================

STEP_NAME = "50I"
PROJECT_LABEL = "ORBIDENSE / HEAT MODELING"
STEP_LABEL = "FINAL STEP-50 SCIENTIFIC PRODUCT AUDIT / MANIFEST"

EXPECTED_QA_STEPS = [
    "50B",
    "50C",
    "50D",
    "50E",
    "50F",
    "50G",
    "50H",
]

EXPECTED_FIGURE_IDS = [
    "fig01",
    "fig02",
    "fig03",
    "fig04",
    "fig05",
    "fig06",
    "fig07",
]


# =============================================================================
# HELPERS
# =============================================================================

def banner(title: str) -> None:
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)
    print()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def locate_project_root() -> Path:
    """
    Locate project root robustly.

    Preferred:
        parent of scripts/phase2/

    Fallback:
        current working directory if expected work directory exists.
    """
    script_path = Path(__file__).resolve()

    candidate = script_path.parents[2]

    if (candidate / "work" / "phase2_longterm").exists():
        return candidate

    cwd = Path.cwd().resolve()

    if (cwd / "work" / "phase2_longterm").exists():
        return cwd

    raise RuntimeError(
        "Could not locate project root. "
        "Run this script from HEAT_Modeling_Research_Starter_v2."
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def human_size(num_bytes: int) -> str:
    value = float(num_bytes)

    units = ["B", "KB", "MB", "GB", "TB"]

    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{int(value)} {unit}"

            return f"{value:.2f} {unit}"

        value /= 1024.0

    return f"{num_bytes} B"


def safe_read_json(path: Path) -> tuple[dict | None, str | None]:
    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        if not isinstance(payload, dict):
            return None, "JSON root is not an object"

        return payload, None

    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def interpret_qa_status(payload: dict) -> tuple[bool, str, str]:
    """
    Interpret Step-50 QA records across both known schemas.

    Historical schema — Steps 50B–50E:
        hard_problem_count == 0
        hard_problems == []

    Current schema — Steps 50F–50H:
        status == "PASS"
        problems == []

    Unknown schemas NEVER silently pass.
    """

    # -------------------------------------------------------------------------
    # CURRENT EXPLICIT SCHEMA
    # -------------------------------------------------------------------------

    if "status" in payload:
        reported_status = str(
            payload.get("status", "")
        ).strip().upper()

        problems = payload.get("problems", [])

        if problems is None:
            problems = []

        if not isinstance(problems, list):
            return (
                False,
                "FAIL",
                "problems field is not a list",
            )

        if reported_status == "PASS" and len(problems) == 0:
            return (
                True,
                "PASS",
                "explicit PASS with zero listed problems",
            )

        if reported_status == "PASS" and len(problems) > 0:
            return (
                False,
                "FAIL",
                (
                    "reported PASS but "
                    f"{len(problems)} problem(s) are listed"
                ),
            )

        return (
            False,
            "FAIL",
            f"reported status {reported_status or 'MISSING'}",
        )

    # -------------------------------------------------------------------------
    # HISTORICAL SCHEMA
    # -------------------------------------------------------------------------

    if (
        "hard_problem_count" in payload
        or "hard_problems" in payload
    ):
        hard_problems = payload.get(
            "hard_problems",
            [],
        )

        if hard_problems is None:
            hard_problems = []

        if not isinstance(hard_problems, list):
            return (
                False,
                "FAIL",
                "hard_problems field is not a list",
            )

        hard_count = payload.get(
            "hard_problem_count",
            len(hard_problems),
        )

        try:
            hard_count = int(hard_count)

        except (TypeError, ValueError):
            return (
                False,
                "FAIL",
                "invalid hard_problem_count",
            )

        if (
            hard_count == 0
            and len(hard_problems) == 0
        ):
            return (
                True,
                "PASS",
                "historical QA schema with zero hard problems",
            )

        return (
            False,
            "FAIL",
            (
                f"{hard_count} hard problem(s); "
                f"{len(hard_problems)} listed"
            ),
        )

    # -------------------------------------------------------------------------
    # UNKNOWN SCHEMA
    # -------------------------------------------------------------------------

    return (
        False,
        "FAIL",
        "unrecognized QA schema",
    )


def classify_inventory_file(
    path: Path,
    figures_dir: Path,
    source_dir: Path,
    metadata_dir: Path,
    qa_dir: Path,
    captions_dir: Path,
) -> str:

    suffix = path.suffix.lower()

    try:
        path.relative_to(figures_dir)

        if suffix == ".png":
            return "figure_png"

        if suffix == ".pdf":
            return "figure_pdf"

        return "figure_other"

    except ValueError:
        pass

    try:
        path.relative_to(source_dir)
        return "source_table"

    except ValueError:
        pass

    try:
        path.relative_to(metadata_dir)
        return "metadata"

    except ValueError:
        pass

    try:
        path.relative_to(qa_dir)
        return "qa"

    except ValueError:
        pass

    try:
        path.relative_to(captions_dir)
        return "caption"

    except ValueError:
        pass

    return "other"


# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = locate_project_root()

STEP50_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "visual_products"
    / "step50"
)

FIGURES_DIR = STEP50_ROOT / "figures"
SOURCE_DIR = STEP50_ROOT / "source_tables"
METADATA_DIR = STEP50_ROOT / "metadata"
QA_DIR = STEP50_ROOT / "qa"
CAPTIONS_DIR = STEP50_ROOT / "captions"

FINAL_DIR = STEP50_ROOT / "final"

FINAL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# PRIMARY EXPECTED PRODUCTS
# =============================================================================

PRIMARY_FIGURES = {
    "Figure 1": {
        "id": "fig01",
        "png": "fig01_europe_historical_trends.png",
        "pdf": "fig01_europe_historical_trends.pdf",
    },
    "Figure 2": {
        "id": "fig02",
        "png": "fig02_europe_city_trend_maps.png",
        "pdf": "fig02_europe_city_trend_maps.pdf",
    },
    "Figure 3": {
        "id": "fig03",
        "png": "fig03_regional_heterogeneity.png",
        "pdf": "fig03_regional_heterogeneity.pdf",
    },
    "Figure 4": {
        "id": "fig04",
        "png": "fig04_metric_disagreement.png",
        "pdf": "fig04_metric_disagreement.pdf",
    },
    "Figure 5": {
        "id": "fig05",
        "png": "fig05_city_rank_mobility.png",
        "pdf": "fig05_city_rank_mobility.pdf",
    },
    "Figure 6": {
        "id": "fig06",
        "png": "fig06_europe_heat_typologies.png",
        "pdf": "fig06_europe_heat_typologies.pdf",
    },
    "Figure 7": {
        "id": "fig07",
        "png": "fig07_typology_validation.png",
        "pdf": "fig07_typology_validation.pdf",
    },
}


QA_FILES = {
    "50B": QA_DIR / "step50B_figure01_qa.json",
    "50C": QA_DIR / "step50C_figure02_qa.json",
    "50D": QA_DIR / "step50D_figure03_qa.json",
    "50E": QA_DIR / "step50E_figure04_qa.json",
    "50F": QA_DIR / "step50F_figure05_qa.json",
    "50G": QA_DIR / "step50G_figure06_qa.json",
    "50H": QA_DIR / "step50H_figure07_qa.json",
}


EXPECTED_CAPTIONS = {
    "Figure 1": CAPTIONS_DIR / "fig01_caption.txt",
    "Figure 2": CAPTIONS_DIR / "fig02_caption.txt",
    "Figure 3": CAPTIONS_DIR / "fig03_caption.txt",
    "Figure 4": CAPTIONS_DIR / "fig04_caption.txt",
    "Figure 5": CAPTIONS_DIR / "fig05_caption.txt",
    "Figure 6": CAPTIONS_DIR / "fig06_caption.txt",
    "Figure 7": CAPTIONS_DIR / "fig07_caption.txt",
}


# =============================================================================
# START
# =============================================================================

banner(
    f"{PROJECT_LABEL}\n"
    f"STEP {STEP_NAME} — {STEP_LABEL}"
)

print("Project root:")
print(PROJECT_ROOT)
print()

print("Step-50 root:")
print(STEP50_ROOT)
print()


# =============================================================================
# DIRECTORY AUDIT
# =============================================================================

banner("STEP-50 DIRECTORY AUDIT")

directory_records = []

for label, path in [
    ("figures", FIGURES_DIR),
    ("source_tables", SOURCE_DIR),
    ("metadata", METADATA_DIR),
    ("qa", QA_DIR),
    ("captions", CAPTIONS_DIR),
]:

    exists = path.exists()
    is_dir = path.is_dir()

    passed = bool(exists and is_dir)

    directory_records.append(
        {
            "directory": label,
            "path": str(path),
            "exists": exists,
            "is_directory": is_dir,
            "passed": passed,
        }
    )

    print(
        f"{label:<16}: "
        f"{'PASS' if passed else 'FAIL'}"
    )


directory_audit_df = pd.DataFrame(directory_records)

all_required_directories_present = bool(
    directory_audit_df["passed"].all()
)

if not all_required_directories_present:
    raise RuntimeError(
        "Required Step-50 directories are missing. "
        "Cannot safely continue final audit."
    )


# =============================================================================
# PRIMARY FIGURE AUDIT
# =============================================================================

banner("PRIMARY FIGURE AUDIT")

figure_records = []

for figure_label, spec in PRIMARY_FIGURES.items():

    png_path = FIGURES_DIR / spec["png"]
    pdf_path = FIGURES_DIR / spec["pdf"]

    png_exists = png_path.exists()
    pdf_exists = pdf_path.exists()

    png_size = (
        png_path.stat().st_size
        if png_exists
        else 0
    )

    pdf_size = (
        pdf_path.stat().st_size
        if pdf_exists
        else 0
    )

    png_pass = bool(
        png_exists
        and png_path.is_file()
        and png_size > 0
    )

    pdf_pass = bool(
        pdf_exists
        and pdf_path.is_file()
        and pdf_size > 0
    )

    figure_records.append(
        {
            "figure": figure_label,
            "figure_id": spec["id"],
            "png_file": spec["png"],
            "png_exists": png_exists,
            "png_bytes": png_size,
            "png_pass": png_pass,
            "pdf_file": spec["pdf"],
            "pdf_exists": pdf_exists,
            "pdf_bytes": pdf_size,
            "pdf_pass": pdf_pass,
        }
    )

    print(
        f"{figure_label:<10} PNG : "
        f"{'PASS' if png_pass else 'FAIL'} "
        f"| {spec['png']}"
    )


print()

for record in figure_records:

    print(
        f"{record['figure']:<10} PDF : "
        f"{'PASS' if record['pdf_pass'] else 'FAIL'} "
        f"| {record['pdf_file']}"
    )


figure_audit_df = pd.DataFrame(figure_records)

all_primary_figures_present = bool(
    figure_audit_df["png_pass"].all()
)

all_primary_pdfs_present = bool(
    figure_audit_df["pdf_pass"].all()
)


# =============================================================================
# QA AUDIT
# =============================================================================

banner("STEP 50B–50H QA AUDIT")

qa_records = []

for step in EXPECTED_QA_STEPS:

    qa_path = QA_FILES[step]

    if not qa_path.exists():

        record = {
            "step": step,
            "file": qa_path.name,
            "exists": False,
            "schema": "missing",
            "passed": False,
            "status": "FAIL",
            "reason": "QA file missing",
        }

        qa_records.append(record)

        print(
            f"{step}: FAIL — QA file missing"
        )

        continue

    payload, error = safe_read_json(qa_path)

    if error is not None or payload is None:

        record = {
            "step": step,
            "file": qa_path.name,
            "exists": True,
            "schema": "unreadable",
            "passed": False,
            "status": "FAIL",
            "reason": error or "unknown JSON read error",
        }

        qa_records.append(record)

        print(
            f"{step}: FAIL — {record['reason']}"
        )

        continue

    if "status" in payload:
        schema = "explicit_status"

    elif (
        "hard_problem_count" in payload
        or "hard_problems" in payload
    ):
        schema = "historical_hard_problem"

    else:
        schema = "unknown"

    passed, status, reason = interpret_qa_status(
        payload
    )

    record = {
        "step": step,
        "file": qa_path.name,
        "exists": True,
        "schema": schema,
        "passed": bool(passed),
        "status": status,
        "reason": reason,
    }

    qa_records.append(record)

    if passed:
        print(
            f"{step}: PASS"
        )

    else:
        print(
            f"{step}: FAIL — {reason}"
        )


qa_audit_df = pd.DataFrame(
    qa_records,
    columns=[
        "step",
        "file",
        "exists",
        "schema",
        "passed",
        "status",
        "reason",
    ],
)


qa_total_count = int(
    len(qa_audit_df)
)

qa_pass_count = int(
    qa_audit_df["passed"].sum()
)

qa_fail_count = int(
    qa_total_count - qa_pass_count
)

all_qa_pass = bool(
    qa_total_count == len(EXPECTED_QA_STEPS)
    and qa_pass_count == len(EXPECTED_QA_STEPS)
)


print()
print(
    f"QA passed: {qa_pass_count}/{qa_total_count}"
)


# =============================================================================
# CAPTION AUDIT
# =============================================================================

banner("CAPTION AUDIT")

caption_records = []

for figure_label, caption_path in EXPECTED_CAPTIONS.items():

    exists = caption_path.exists()

    size = (
        caption_path.stat().st_size
        if exists
        else 0
    )

    nonempty = bool(
        exists
        and caption_path.is_file()
        and size > 0
    )

    # Captions 1–4 remain non-fatal at this stage.
    required_now = figure_label in {
        "Figure 5",
        "Figure 6",
        "Figure 7",
    }

    passed = bool(
        nonempty
        if required_now
        else True
    )

    caption_records.append(
        {
            "figure": figure_label,
            "file": caption_path.name,
            "exists": exists,
            "bytes": size,
            "required_now": required_now,
            "passed": passed,
        }
    )


for record in caption_records:

    if record["exists"]:

        print(
            f"{record['figure']:<10}: PASS "
            f"| {record['file']}"
        )


print()

for record in caption_records:

    if not record["exists"]:

        if record["required_now"]:
            print(
                f"{record['figure']:<10}: "
                "MISSING (FATAL)"
            )

        else:
            print(
                f"{record['figure']:<10}: "
                "NOT YET PRESENT (non-fatal)"
            )


caption_audit_df = pd.DataFrame(caption_records)

required_caption_pass = bool(
    caption_audit_df.loc[
        caption_audit_df["required_now"],
        "passed",
    ].all()
)


# =============================================================================
# SOURCE-TABLE AUDIT
# =============================================================================

banner("SOURCE-TABLE AUDIT")

source_records = []

for figure_id in EXPECTED_FIGURE_IDS:

    matching_files = sorted(
        [
            p
            for p in SOURCE_DIR.glob(f"{figure_id}*")
            if p.is_file()
        ],
        key=lambda p: p.name.lower(),
    )

    nonempty_files = [
        p
        for p in matching_files
        if p.stat().st_size > 0
    ]

    passed = bool(
        len(nonempty_files) > 0
    )

    source_records.append(
        {
            "figure_id": figure_id,
            "source_files": len(matching_files),
            "nonempty_source_files": len(nonempty_files),
            "passed": passed,
            "files": [
                p.name
                for p in matching_files
            ],
        }
    )


for index, record in enumerate(
    source_records,
    start=1,
):

    print(
        f"Figure {index}: "
        f"{'PASS' if record['passed'] else 'FAIL'} "
        f"| {record['source_files']} source file(s)"
    )


source_audit_df = pd.DataFrame(source_records)

total_source_products = int(
    sum(
        record["source_files"]
        for record in source_records
    )
)

all_source_tables_present = bool(
    source_audit_df["passed"].all()
)

print()
print(
    f"Total source-table products: "
    f"{total_source_products}"
)


# =============================================================================
# BUILD FILE INVENTORY
# =============================================================================

banner("BUILDING FINAL FILE MANIFEST")

# Important:
# FINAL_DIR is deliberately excluded from inventory so rerunning 50I does not
# cause self-referential hashes or continuously increasing manifest contents.

inventory_paths = sorted(
    [
        path
        for path in STEP50_ROOT.rglob("*")
        if (
            path.is_file()
            and FINAL_DIR not in path.parents
        )
    ],
    key=lambda p: str(p).lower(),
)


inventory_records = []

total_files = len(inventory_paths)

for index, path in enumerate(
    inventory_paths,
    start=1,
):

    relative_path = path.relative_to(
        STEP50_ROOT
    )

    category = classify_inventory_file(
        path=path,
        figures_dir=FIGURES_DIR,
        source_dir=SOURCE_DIR,
        metadata_dir=METADATA_DIR,
        qa_dir=QA_DIR,
        captions_dir=CAPTIONS_DIR,
    )

    stat = path.stat()

    digest = sha256_file(path)

    inventory_records.append(
        {
            "relative_path": str(relative_path),
            "file_name": path.name,
            "category": category,
            "extension": path.suffix.lower(),
            "bytes": int(stat.st_size),
            "human_size": human_size(
                int(stat.st_size)
            ),
            "modified_utc": datetime.fromtimestamp(
                stat.st_mtime,
                tz=timezone.utc,
            ).isoformat(),
            "sha256": digest,
        }
    )

    if (
        index % 25 == 0
        or index == total_files
    ):
        print(
            f"Hashed {index}/{total_files} files"
        )


inventory_df = pd.DataFrame(inventory_records)


# =============================================================================
# PRODUCT COUNTS
# =============================================================================

banner("STEP-50 PRODUCT COUNTS")

category_counts = Counter(
    inventory_df["category"].tolist()
)

preferred_order = [
    "caption",
    "figure_pdf",
    "figure_png",
    "metadata",
    "qa",
    "source_table",
    "figure_other",
    "other",
]

for category in preferred_order:

    count = int(
        category_counts.get(
            category,
            0,
        )
    )

    if count > 0:
        print(
            f"{category:<20}: {count}"
        )


print()
print(
    f"TOTAL INVENTORIED FILES : "
    f"{len(inventory_df):,}"
)


# =============================================================================
# FINAL SCIENTIFIC AUDIT
# =============================================================================

banner("FINAL SCIENTIFIC PRODUCT AUDIT")

final_checks = [
    {
        "check": "required_directories",
        "passed": all_required_directories_present,
        "detail": (
            "All required Step-50 directories exist"
            if all_required_directories_present
            else "One or more required directories are missing"
        ),
    },
    {
        "check": "primary_png_figures",
        "passed": all_primary_figures_present,
        "detail": (
            "All seven primary PNG figures are present and non-empty"
            if all_primary_figures_present
            else "One or more primary PNG figures are missing or empty"
        ),
    },
    {
        "check": "primary_vector_pdfs",
        "passed": all_primary_pdfs_present,
        "detail": (
            "All seven primary vector PDFs are present and non-empty"
            if all_primary_pdfs_present
            else "One or more primary vector PDFs are missing or empty"
        ),
    },
    {
        "check": "step50B_to_50H_qa",
        "passed": all_qa_pass,
        "detail": (
            f"{qa_pass_count}/{qa_total_count} QA steps passed"
        ),
    },
    {
        "check": "machine_readable_sources",
        "passed": all_source_tables_present,
        "detail": (
            "Every primary figure has at least one machine-readable source"
            if all_source_tables_present
            else "One or more figures have no machine-readable source"
        ),
    },
    {
        "check": "required_current_captions",
        "passed": required_caption_pass,
        "detail": (
            "Required current captions are present"
            if required_caption_pass
            else "One or more required current captions are missing"
        ),
    },
]


final_checks_df = pd.DataFrame(final_checks)


for _, row in final_checks_df.iterrows():

    print(
        f"{row['check']:<30}: "
        f"{'PASS' if row['passed'] else 'FAIL'}"
    )

    print(
        f"  {row['detail']}"
    )


step50_pass = bool(
    final_checks_df["passed"].all()
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

banner("STEP-50 FINAL SUMMARY")

print(
    f"Primary PNG figures : "
    f"{int(figure_audit_df['png_pass'].sum())}/"
    f"{len(figure_audit_df)}"
)

print(
    f"Primary vector PDFs : "
    f"{int(figure_audit_df['pdf_pass'].sum())}/"
    f"{len(figure_audit_df)}"
)

print(
    f"QA steps passed     : "
    f"{qa_pass_count}/{qa_total_count}"
)

print(
    f"Source-table groups : "
    f"{int(source_audit_df['passed'].sum())}/"
    f"{len(source_audit_df)}"
)

print(
    f"Source-table files  : "
    f"{total_source_products}"
)

print(
    f"Inventoried files   : "
    f"{len(inventory_df)}"
)

print(
    "Captions 1–4       : "
    "non-fatal / professional-production stage"
)

print()

print(
    "FINAL STEP-50 STATUS: "
    + (
        "PASS"
        if step50_pass
        else "FAIL"
    )
)


# =============================================================================
# OUTPUT PATHS
# =============================================================================

MANIFEST_CSV = (
    FINAL_DIR
    / "step50_final_file_manifest.csv"
)

MANIFEST_PARQUET = (
    FINAL_DIR
    / "step50_final_file_manifest.parquet"
)

FIGURE_AUDIT_CSV = (
    FINAL_DIR
    / "step50_primary_figure_audit.csv"
)

QA_AUDIT_CSV = (
    FINAL_DIR
    / "step50_qa_audit.csv"
)

SOURCE_AUDIT_CSV = (
    FINAL_DIR
    / "step50_source_table_audit.csv"
)

CAPTION_AUDIT_CSV = (
    FINAL_DIR
    / "step50_caption_audit.csv"
)

FINAL_CHECKS_CSV = (
    FINAL_DIR
    / "step50_final_checks.csv"
)

FINAL_QA_JSON = (
    FINAL_DIR
    / "step50_final_qa.json"
)

FINAL_REPORT_TXT = (
    FINAL_DIR
    / "step50_final_audit_report.txt"
)

FREEZE_JSON = (
    FINAL_DIR
    / "step50_scientific_freeze.json"
)


# =============================================================================
# WRITE TABLES
# =============================================================================

inventory_df.to_csv(
    MANIFEST_CSV,
    index=False,
)

inventory_df.to_parquet(
    MANIFEST_PARQUET,
    index=False,
)

figure_audit_df.to_csv(
    FIGURE_AUDIT_CSV,
    index=False,
)

qa_audit_df.to_csv(
    QA_AUDIT_CSV,
    index=False,
)

source_audit_df.to_csv(
    SOURCE_AUDIT_CSV,
    index=False,
)

caption_audit_df.to_csv(
    CAPTION_AUDIT_CSV,
    index=False,
)

final_checks_df.to_csv(
    FINAL_CHECKS_CSV,
    index=False,
)


# =============================================================================
# FINAL QA JSON
# =============================================================================

final_qa_payload = {
    "step": STEP_NAME,
    "status": (
        "PASS"
        if step50_pass
        else "FAIL"
    ),
    "created_utc": utc_now_iso(),
    "project_root": str(PROJECT_ROOT),
    "step50_root": str(STEP50_ROOT),
    "scientific_action": (
        "audit_only_no_scientific_recomputation"
    ),
    "qa_schema_policy": {
        "historical_steps_50B_to_50E": (
            "PASS when hard_problem_count == 0 "
            "and hard_problems is empty"
        ),
        "current_steps_50F_to_50H": (
            "PASS when status == PASS "
            "and problems is empty"
        ),
        "unknown_schema": "FAIL",
    },
    "primary_figures": {
        "expected": 7,
        "png_passed": int(
            figure_audit_df["png_pass"].sum()
        ),
        "pdf_passed": int(
            figure_audit_df["pdf_pass"].sum()
        ),
    },
    "qa": {
        "expected_steps": EXPECTED_QA_STEPS,
        "total": qa_total_count,
        "passed": qa_pass_count,
        "failed": qa_fail_count,
        "all_pass": all_qa_pass,
        "records": qa_audit_df.to_dict(
            orient="records"
        ),
    },
    "source_tables": {
        "figure_groups_expected": 7,
        "figure_groups_passed": int(
            source_audit_df["passed"].sum()
        ),
        "total_source_products": (
            total_source_products
        ),
    },
    "captions": {
        "present": int(
            caption_audit_df["exists"].sum()
        ),
        "expected_eventually": 7,
        "figures_1_to_4_missing_is_nonfatal": True,
        "required_current_captions_pass": (
            required_caption_pass
        ),
    },
    "inventory": {
        "files": int(
            len(inventory_df)
        ),
        "category_counts": {
            str(key): int(value)
            for key, value
            in category_counts.items()
        },
    },
    "final_checks": (
        final_checks_df.to_dict(
            orient="records"
        )
    ),
    "problems": (
        []
        if step50_pass
        else final_checks_df.loc[
            ~final_checks_df["passed"],
            "detail",
        ].tolist()
    ),
}


with FINAL_QA_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        final_qa_payload,
        f,
        indent=2,
        ensure_ascii=False,
    )


# =============================================================================
# SCIENTIFIC FREEZE RECORD
# =============================================================================

freeze_payload = {
    "step": "50",
    "created_utc": utc_now_iso(),
    "status": (
        "SCIENTIFICALLY_FROZEN"
        if step50_pass
        else "NOT_FROZEN"
    ),
    "audit_step": STEP_NAME,
    "audit_status": (
        "PASS"
        if step50_pass
        else "FAIL"
    ),
    "scientific_recomputation_performed": False,
    "scientific_outputs_modified": False,
    "frozen_scope": (
        [
            "Figure 1 scientific values",
            "Figure 2 city trend values",
            "Figure 3 regional heterogeneity values",
            "Figure 4 metric disagreement values",
            "Figure 5 rank mobility values",
            "Figure 6 five-typology solution",
            "Figure 7 typology-validation values",
            "machine-readable figure source products",
        ]
        if step50_pass
        else []
    ),
    "allowed_future_actions": (
        [
            "professional visual redesign",
            "typography improvement",
            "layout improvement",
            "label placement improvement",
            "caption completion",
            "export-resolution improvement",
            "web/dashboard adaptation",
        ]
        if step50_pass
        else []
    ),
    "prohibited_without_new_scientific_step": (
        [
            "changing frozen trend estimates",
            "changing frozen city assignments",
            "changing frozen cluster membership",
            "changing frozen rank-mobility values",
            "silently replacing source data",
            "silently recomputing scientific outputs",
        ]
        if step50_pass
        else []
    ),
}


with FREEZE_JSON.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        freeze_payload,
        f,
        indent=2,
        ensure_ascii=False,
    )


# =============================================================================
# HUMAN-READABLE REPORT
# =============================================================================

report_lines = []

report_lines.append(
    "ORBIDENSE / HEAT MODELING"
)

report_lines.append(
    "STEP 50I — FINAL STEP-50 SCIENTIFIC PRODUCT AUDIT / MANIFEST"
)

report_lines.append(
    "=" * 90
)

report_lines.append("")

report_lines.append(
    f"Created UTC: {utc_now_iso()}"
)

report_lines.append(
    f"Project root: {PROJECT_ROOT}"
)

report_lines.append(
    f"Step-50 root: {STEP50_ROOT}"
)

report_lines.append("")

report_lines.append(
    "FINAL STATUS"
)

report_lines.append(
    "------------"
)

report_lines.append(
    "PASS"
    if step50_pass
    else "FAIL"
)

report_lines.append("")

report_lines.append(
    "PRIMARY FIGURES"
)

report_lines.append(
    "---------------"
)

report_lines.append(
    (
        "PNG figures: "
        f"{int(figure_audit_df['png_pass'].sum())}/"
        f"{len(figure_audit_df)}"
    )
)

report_lines.append(
    (
        "Vector PDFs: "
        f"{int(figure_audit_df['pdf_pass'].sum())}/"
        f"{len(figure_audit_df)}"
    )
)

report_lines.append("")

report_lines.append(
    "QA AUDIT"
)

report_lines.append(
    "--------"
)

for _, row in qa_audit_df.iterrows():

    report_lines.append(
        (
            f"{row['step']}: "
            f"{row['status']} | "
            f"{row['schema']} | "
            f"{row['reason']}"
        )
    )

report_lines.append("")

report_lines.append(
    (
        f"QA passed: "
        f"{qa_pass_count}/{qa_total_count}"
    )
)

report_lines.append("")

report_lines.append(
    "SOURCE PRODUCTS"
)

report_lines.append(
    "---------------"
)

report_lines.append(
    (
        f"Figure source groups passed: "
        f"{int(source_audit_df['passed'].sum())}/"
        f"{len(source_audit_df)}"
    )
)

report_lines.append(
    (
        f"Total source-table products: "
        f"{total_source_products}"
    )
)

report_lines.append("")

report_lines.append(
    "CAPTIONS"
)

report_lines.append(
    "--------"
)

for _, row in caption_audit_df.iterrows():

    if row["exists"]:

        report_lines.append(
            f"{row['figure']}: PRESENT"
        )

    elif row["required_now"]:

        report_lines.append(
            f"{row['figure']}: MISSING — FATAL"
        )

    else:

        report_lines.append(
            (
                f"{row['figure']}: "
                "NOT YET PRESENT — NON-FATAL"
            )
        )

report_lines.append("")

report_lines.append(
    "FILE INVENTORY"
)

report_lines.append(
    "--------------"
)

for category in preferred_order:

    count = int(
        category_counts.get(
            category,
            0,
        )
    )

    if count > 0:

        report_lines.append(
            f"{category}: {count}"
        )

report_lines.append(
    f"TOTAL: {len(inventory_df)}"
)

report_lines.append("")

report_lines.append(
    "FINAL CHECKS"
)

report_lines.append(
    "------------"
)

for _, row in final_checks_df.iterrows():

    report_lines.append(
        (
            f"{row['check']}: "
            f"{'PASS' if row['passed'] else 'FAIL'}"
        )
    )

    report_lines.append(
        f"  {row['detail']}"
    )

report_lines.append("")

if step50_pass:

    report_lines.append(
        "SCIENTIFIC FREEZE"
    )

    report_lines.append(
        "-----------------"
    )

    report_lines.append(
        (
            "Step 50 has passed the final scientific-product audit "
            "and can now be treated as scientifically frozen."
        )
    )

    report_lines.append("")

    report_lines.append(
        (
            "Future work may improve typography, layout, labels, "
            "visual hierarchy, export quality, captions, and web "
            "presentation without altering the frozen scientific values."
        )
    )

else:

    report_lines.append(
        "STEP 50 MUST NOT YET BE FROZEN."
    )

    report_lines.append("")

    report_lines.append(
        "Resolve the failed final checks before professional redesign."
    )


with FINAL_REPORT_TXT.open(
    "w",
    encoding="utf-8",
) as f:

    f.write(
        "\n".join(report_lines)
    )


# =============================================================================
# OUTPUT SUMMARY
# =============================================================================

banner("FINAL AUDIT PRODUCTS WRITTEN")

print("Manifest CSV:")
print(MANIFEST_CSV)
print()

print("Manifest Parquet:")
print(MANIFEST_PARQUET)
print()

print("Figure audit:")
print(FIGURE_AUDIT_CSV)
print()

print("QA audit:")
print(QA_AUDIT_CSV)
print()

print("Source-table audit:")
print(SOURCE_AUDIT_CSV)
print()

print("Caption audit:")
print(CAPTION_AUDIT_CSV)
print()

print("Final checks:")
print(FINAL_CHECKS_CSV)
print()

print("Final QA:")
print(FINAL_QA_JSON)
print()

print("Scientific freeze record:")
print(FREEZE_JSON)
print()

print("Human-readable audit report:")
print(FINAL_REPORT_TXT)
print()


# =============================================================================
# FINAL TERMINAL STATUS
# =============================================================================

if step50_pass:

    banner("STEP 50I — PASS")

    print(
        "All seven primary figures passed."
    )

    print(
        "All seven vector PDFs passed."
    )

    print(
        "All Step 50B–50H QA records passed."
    )

    print(
        "Every primary figure has machine-readable source products."
    )

    print(
        "Figures 1–4 captions remain non-fatal and may be completed "
        "during professional visual production."
    )

    print()

    print(
        "STEP 50 IS NOW SCIENTIFICALLY FROZEN."
    )

    print()

    print(
        "READY FOR PROFESSIONAL VISUAL-PRODUCTION STAGE."
    )

    sys.exit(0)

else:

    banner("STEP 50I — FAIL")

    print(
        "Step 50 cannot yet be scientifically frozen."
    )

    print()

    print(
        "Failed checks:"
    )

    failed_checks = final_checks_df.loc[
        ~final_checks_df["passed"]
    ]

    for _, row in failed_checks.iterrows():

        print(
            f" - {row['check']}: "
            f"{row['detail']}"
        )

    sys.exit(1)