"""
ORBIDENSE / HEAT Modeling
STEP 50A — Freeze Scientific Visualisation Specification

Purpose
-------
1. Verify every authoritative input needed by Step 50.
2. Inspect schemas before plotting.
3. Create the Step 50 output architecture.
4. Freeze a machine-readable visualisation specification.
5. Create a reproducibility manifest.

IMPORTANT
---------
This step does NOT calculate new scientific results.
It does NOT modify Steps 1–49.
It only establishes the reproducible visualisation/release layer.
"""

from pathlib import Path
import json
import hashlib
import platform
import sys
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = ROOT / "work" / "phase2_longterm"

ANALYSIS = PHASE2 / "analysis"
VALIDATION = PHASE2 / "validation"
PROCESSED = PHASE2 / "processed"

STEP50 = PHASE2 / "visual_products" / "step50"

FIGURES = STEP50 / "figures"
SOURCE_TABLES = STEP50 / "source_tables"
METADATA = STEP50 / "metadata"
QA = STEP50 / "qa"

for directory in [STEP50, FIGURES, SOURCE_TABLES, METADATA, QA]:
    directory.mkdir(parents=True, exist_ok=True)


# ============================================================
# AUTHORITATIVE INPUTS
# ============================================================

INPUTS = {
    "multimetric_panel":
        PROCESSED / "multimetric" /
        "phase2_full_multimetric_city_year_1991_2025.parquet",

    "city_trends":
        ANALYSIS / "trends" /
        "phase2_city_metric_trends_1991_2025.parquet",

    "europe_annual_metrics":
        ANALYSIS / "trends" /
        "phase2_europe_annual_heat_metrics_1991_2025.parquet",

    "europe_metric_trends":
        ANALYSIS / "trends" /
        "phase2_europe_metric_trends_1991_2025.parquet",

    "metric_trend_summary":
        ANALYSIS / "trends" /
        "phase2_metric_trend_summary.parquet",

    "divergence_year_summary":
        ANALYSIS / "divergence" /
        "phase2_divergence_europe_year_summary.parquet",

    "divergence_trends":
        ANALYSIS / "divergence" /
        "phase2_divergence_europe_trends.parquet",

    "city_divergence":
        ANALYSIS / "divergence" /
        "phase2_city_divergence_trends.parquet",

    "rank_mobility":
        ANALYSIS / "rank_mobility" /
        "phase2_city_metric_rank_mobility.parquet",

    "crossmetric_rank_mobility":
        ANALYSIS / "rank_mobility" /
        "phase2_city_crossmetric_rank_mobility.parquet",

    "subregion_trends":
        ANALYSIS / "regional" /
        "phase2_subregion_metric_trend_summary.parquet",

    "city_crossmetric_trends":
        ANALYSIS / "regional" /
        "phase2_city_crossmetric_trend_differences.parquet",

    "typology_clusters":
        ANALYSIS / "typology" /
        "phase2_city_typology_clusters.parquet",

    "typology_profiles":
        ANALYSIS / "typology" /
        "phase2_city_typology_cluster_profiles.parquet",

    "typology_centroids":
        ANALYSIS / "typology" /
        "phase2_city_typology_standardized_centroids.parquet",

    "validation_features":
        ANALYSIS / "typology_validation" /
        "phase2_typology_city_validation_features.parquet",

    "representative_cities":
        ANALYSIS / "typology_validation" /
        "phase2_typology_representative_cities.parquet",

    "boundary_cities":
        ANALYSIS / "typology_validation" /
        "phase2_typology_boundary_cities.parquet",

    "confidence_sensitivity":
        ANALYSIS / "typology_validation" /
        "phase2_typology_confidence_sensitivity_profiles.parquet",
}


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def dataframe_schema(path):
    df = pd.read_parquet(path)

    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "column_names": list(df.columns),
        "dtypes": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },
    }


# ============================================================
# INPUT AUDIT
# ============================================================

print("=" * 78)
print("ORBIDENSE / HEAT MODELING")
print("STEP 50A — FREEZE SCIENTIFIC VISUALISATION SPECIFICATION")
print("=" * 78)
print()

manifest_rows = []
missing = []

for name, path in INPUTS.items():

    exists = path.exists()

    print(f"{name:32s} : {'FOUND' if exists else 'MISSING'}")
    print(f"  {path}")

    if not exists:
        missing.append(name)
        continue

    schema = dataframe_schema(path)

    manifest_rows.append({
        "input_name": name,
        "relative_path": str(path.relative_to(ROOT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "rows": schema["rows"],
        "columns": schema["columns"],
    })

    schema_path = METADATA / f"{name}_schema.json"

    with schema_path.open("w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    print(
        f"  rows={schema['rows']:,} | "
        f"columns={schema['columns']}"
    )


# ============================================================
# HARD STOP IF AUTHORITATIVE INPUTS ARE MISSING
# ============================================================

if missing:

    print()
    print("=" * 78)
    print("STEP 50A — FAIL")
    print("=" * 78)
    print("Missing authoritative inputs:")

    for name in missing:
        print(" -", name)

    print()
    print(
        "Do NOT continue to plotting until these paths are "
        "checked against the real filesystem."
    )

    raise SystemExit(1)


# ============================================================
# CORE SCIENTIFIC INVARIANTS
# ============================================================

panel = pd.read_parquet(INPUTS["multimetric_panel"])
clusters = pd.read_parquet(INPUTS["typology_clusters"])

hard_problems = []


# ---------- historical panel ----------

if len(panel) != 38_500:
    hard_problems.append(
        f"Multimetric panel rows = {len(panel)}, expected 38,500."
    )

if "city_id" not in panel.columns:
    hard_problems.append("city_id missing from multimetric panel.")

if "year" not in panel.columns:
    hard_problems.append("year missing from multimetric panel.")


if "city_id" in panel.columns:

    n_cities = panel["city_id"].nunique()

    if n_cities != 1100:
        hard_problems.append(
            f"Multimetric city count = {n_cities}, expected 1,100."
        )


if "year" in panel.columns:

    year_min = int(panel["year"].min())
    year_max = int(panel["year"].max())

    if year_min != 1991 or year_max != 2025:
        hard_problems.append(
            f"Year range = {year_min}-{year_max}, expected 1991-2025."
        )


# ---------- typology ----------

if len(clusters) != 1100:
    hard_problems.append(
        f"Typology rows = {len(clusters)}, expected 1,100."
    )

if "cluster_id" not in clusters.columns:
    hard_problems.append("cluster_id missing from typology table.")

else:

    observed_counts = (
        clusters["cluster_id"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    expected_counts = {
        1: 235,
        2: 132,
        3: 121,
        4: 467,
        5: 145,
    }

    if observed_counts != expected_counts:
        hard_problems.append(
            "Frozen cluster counts changed. "
            f"Observed={observed_counts}; "
            f"Expected={expected_counts}"
        )


# ============================================================
# FREEZE FIGURE ARCHITECTURE
# ============================================================

figure_spec = {
    "project": "ORBIDENSE / HEAT Modeling",
    "release_stage": "Step 50",
    "historical_period": "1991-2025",
    "season": "JJA",

    "principles": [
        "Figures must read frozen analytical outputs.",
        "Every figure must have a machine-readable source table.",
        "No scientific result may be recalculated in frontend JavaScript.",
        "No manual transcription of analytical values into figures.",
        "City maps use city points rather than unjustified raster interpolation.",
        "Low-confidence typology assignments must remain visible.",
        "Study exception cities are not a fifth comparable European macroregion.",
        "Step 49 heat validation is described as out-of-feature validation, not independent observational validation."
    ],

    "figures": [
        {
            "id": "fig01",
            "step": "50B",
            "title": "Europe-wide historical heat trends",
            "outputs": [
                "fig01_europe_historical_trends.png",
                "fig01_europe_historical_trends.pdf",
                "fig01_source.parquet"
            ]
        },
        {
            "id": "fig02",
            "step": "50C",
            "title": "European city heat trend maps",
            "outputs": [
                "fig02_utci_trend_map.png",
                "fig02_t2m_trend_map.png",
                "fig02_night_trend_map.png",
                "fig02_source.parquet"
            ]
        },
        {
            "id": "fig03",
            "step": "50D",
            "title": "Regional heterogeneity of city warming",
            "outputs": [
                "fig03_regional_heterogeneity.png",
                "fig03_regional_heterogeneity.pdf",
                "fig03_source.parquet"
            ]
        },
        {
            "id": "fig04",
            "step": "50E",
            "title": "Metric disagreement through time",
            "outputs": [
                "fig04_metric_disagreement.png",
                "fig04_metric_disagreement.pdf",
                "fig04_source.parquet"
            ]
        },
        {
            "id": "fig05",
            "step": "50F",
            "title": "City rank mobility",
            "outputs": [
                "fig05_rank_mobility.png",
                "fig05_rank_mobility.pdf",
                "fig05_source.parquet"
            ]
        },
        {
            "id": "fig06",
            "step": "50G",
            "title": "Five-cluster European heat typology",
            "outputs": [
                "fig06_typology_map.png",
                "fig06_typology_map.pdf",
                "fig06_source.parquet"
            ]
        },
        {
            "id": "fig07",
            "step": "50H",
            "title": "Standardized typology profiles",
            "outputs": [
                "fig07_cluster_profile_heatmap.png",
                "fig07_cluster_profile_heatmap.pdf",
                "fig07_source.parquet"
            ]
        },
        {
            "id": "fig08",
            "step": "50I",
            "title": "Absolute heat outcomes by typology",
            "outputs": [
                "fig08_absolute_heat_validation.png",
                "fig08_absolute_heat_validation.pdf",
                "fig08_source.parquet"
            ]
        },
        {
            "id": "fig09",
            "step": "50J",
            "title": "Representative city trajectories",
            "outputs": [
                "fig09_representative_city_trajectories.png",
                "fig09_representative_city_trajectories.pdf",
                "fig09_source.parquet"
            ]
        },
        {
            "id": "fig10",
            "step": "50J",
            "title": "Typology assignment-confidence sensitivity",
            "outputs": [
                "fig10_typology_confidence_sensitivity.png",
                "fig10_typology_confidence_sensitivity.pdf",
                "fig10_source.parquet"
            ]
        }
    ]
}


with (METADATA / "step50_figure_specification.json").open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        figure_spec,
        f,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# INPUT MANIFEST
# ============================================================

manifest = pd.DataFrame(manifest_rows)

manifest.to_parquet(
    METADATA / "step50_input_manifest.parquet",
    index=False
)

manifest.to_csv(
    METADATA / "step50_input_manifest.csv",
    index=False
)


# ============================================================
# ENVIRONMENT / PROVENANCE
# ============================================================

environment = {
    "created_utc":
        datetime.now(timezone.utc).isoformat(),

    "python":
        sys.version,

    "platform":
        platform.platform(),

    "pandas":
        pd.__version__,

    "project_root":
        str(ROOT),

    "step50_directory":
        str(STEP50),
}


with (METADATA / "step50_environment.json").open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        environment,
        f,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# QA
# ============================================================

qa = {
    "step": "50A",
    "authoritative_inputs_expected": len(INPUTS),
    "authoritative_inputs_found": len(INPUTS) - len(missing),
    "hard_problem_count": len(hard_problems),
    "hard_problems": hard_problems,
    "multimetric_rows": int(len(panel)),
    "multimetric_cities":
        int(panel["city_id"].nunique())
        if "city_id" in panel.columns else None,
    "year_min":
        int(panel["year"].min())
        if "year" in panel.columns else None,
    "year_max":
        int(panel["year"].max())
        if "year" in panel.columns else None,
    "typology_rows": int(len(clusters)),
}


with (QA / "step50A_qa.json").open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        qa,
        f,
        indent=2,
        ensure_ascii=False
    )


# ============================================================
# FINAL STATUS
# ============================================================

print()
print("=" * 78)

if hard_problems:

    print("STEP 50A — FAIL")
    print("=" * 78)

    for problem in hard_problems:
        print(" -", problem)

    raise SystemExit(1)

else:

    print("STEP 50A — PASS")
    print("=" * 78)

    print(f"Authoritative inputs : {len(INPUTS)} / {len(INPUTS)}")
    print(f"Historical rows      : {len(panel):,}")
    print(f"Cities               : {panel['city_id'].nunique():,}")
    print(
        f"Years                : "
        f"{panel['year'].min()}–{panel['year'].max()}"
    )

    print()
    print("Frozen cluster counts:")

    print(
        clusters["cluster_id"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print()
    print("Step 50 workspace:")
    print(STEP50)

    print()
    print("Schemas:")
    print(METADATA)

    print()
    print(
        "READY FOR STEP 50B — "
        "EUROPE-WIDE HISTORICAL HEAT TREND FIGURE"
    )