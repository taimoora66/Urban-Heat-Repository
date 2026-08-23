"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B2B1 — CORRECTED GSHHG VALIDATION

Purpose
-------
Correct one overly strict QA assumption in Step 09B2B.

Step 09B2B required the GSHHG Level-1 layer to extend south of -80°.
That assumption is scientifically incorrect for GSHHG v2.3.7:

- Level 1 = land-ocean boundary, EXCEPT Antarctica.
- Level 5 = Antarctica ice-front boundary.
- Level 6 = Antarctica grounding-line boundary.

Therefore GSHHS_h_L1 ending around ~69°S is expected.

This step:
- reuses the already-downloaded archive;
- verifies SHA256 and source files;
- reopens GSHHS_h_L1;
- applies Antarctica-aware bounds QA;
- preserves the single invalid/empty feature count without source modification;
- writes corrected validation + QA records.

NO DOWNLOAD.
NO GEOMETRY REPAIR.
NO CITY DISTANCE CALCULATION.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

OUT_DIR = P3 / "covariates" / "coast_distance"
RAW_DIR = OUT_DIR / "raw"
EXTRACT_DIR = OUT_DIR / "gshhg_v2.3.7_high_L1"
QA_DIR = P3 / "qa"

ARCHIVE = RAW_DIR / "gshhg-shp-2.3.7.zip"
SHP = EXTRACT_DIR / "GSHHS_h_L1.shp"

QA09B2A = P3 / "qa" / "step09B2A_gshhg_coastline_preflight_qa.json"

CORRECTED_VALIDATION_OUT = (
    OUT_DIR / "gshhg_high_L1_validation_CORRECTED.json"
)

CORRECTED_SOURCE_OUT = (
    OUT_DIR / "gshhg_acquired_source_metadata_CORRECTED.json"
)

QA_OUT = (
    QA_DIR / "step09B2B1_corrected_gshhg_validation_qa.json"
)

EXPECTED_SHA256 = (
    "8dbbe7e071e77e9e75f2d639239099ebca8d5c16d6a07df8169729d49f15cf41"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B2B1 — CORRECTED GSHHG VALIDATION")
    print("=" * 100)

    for p, label in [
        (QA09B2A, "09B2A QA"),
        (ARCHIVE, "GSHHG archive"),
        (SHP, "GSHHG high-resolution Level-1 shapefile"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q2a = json.loads(QA09B2A.read_text(encoding="utf-8"))
    if q2a.get("status") != "PASS":
        raise RuntimeError("09B2A must PASS before 09B2B1.")

    QA_DIR.mkdir(parents=True, exist_ok=True)

    print("\nA. SOURCE INTEGRITY")
    print("-" * 100)

    digest = sha256_file(ARCHIVE)

    print("Archive :", ARCHIVE)
    print("SHA-256 :", digest)
    print("Matches previously acquired archive:", digest == EXPECTED_SHA256)

    if digest != EXPECTED_SHA256:
        raise RuntimeError(
            "Archive SHA256 differs from the archive acquired in Step 09B2B."
        )

    # ------------------------------------------------------------------
    # Load exact frozen source layer
    # ------------------------------------------------------------------

    print("\nB. LEVEL-1 LAYER INSPECTION")
    print("-" * 100)

    gdf = gpd.read_file(SHP)

    feature_count = int(len(gdf))

    geom_types = sorted(
        set(
            gdf.geometry.geom_type
            .dropna()
            .astype(str)
        )
    )

    good_geom = (
        gdf.geometry.notna()
        & ~gdf.geometry.is_empty
        & gdf.geometry.is_valid
    )

    valid_count = int(good_geom.sum())
    invalid_count = feature_count - valid_count
    valid_fraction = valid_count / feature_count

    bounds = [float(x) for x in gdf.total_bounds]
    west, south, east, north = bounds

    print("Features        :", feature_count)
    print("CRS             :", gdf.crs)
    print("Geometry types  :", geom_types)
    print("Valid features  :", valid_count)
    print("Invalid/empty   :", invalid_count)
    print("Valid fraction  :", valid_fraction)
    print("Bounds          :", bounds)

    # ------------------------------------------------------------------
    # Correct GSHHG-specific semantics
    # ------------------------------------------------------------------

    print("\nC. CORRECTED ANTARCTICA-AWARE BOUNDS QA")
    print("-" * 100)

    print(
        "GSHHG Level 1 is the land-ocean boundary EXCEPT Antarctica."
    )
    print(
        "Antarctica is encoded separately as Level 5 (ice front) "
        "and Level 6 (grounding line)."
    )
    print(
        "Therefore a Level-1 southern bound near ~69°S is expected."
    )

    longitude_global = (
        west <= -179.9
        and east >= 179.9
    )

    northern_coverage = (
        north >= 80.0
    )

    # Antarctica-aware expectation:
    # L1 should reach high southern latitudes but need not contain Antarctica.
    southern_coverage_plausible = (
        south <= -60.0
        and south > -80.0
    )

    bounds_plausible_corrected = (
        longitude_global
        and northern_coverage
        and southern_coverage_plausible
    )

    print("Global longitude coverage     :", longitude_global)
    print("Northern coverage >= 80°N     :", northern_coverage)
    print("L1 south between 60–80°S      :", southern_coverage_plausible)
    print("Corrected bounds verdict      :", bounds_plausible_corrected)

    # ------------------------------------------------------------------
    # Source geometry policy
    # ------------------------------------------------------------------

    print("\nD. GEOMETRY POLICY")
    print("-" * 100)

    print(
        f"{invalid_count} of {feature_count} source polygons are invalid/empty "
        f"({100*(1-valid_fraction):.6f}% of features)."
    )
    print(
        "Policy: preserve the source unchanged. Step 09B2C will exclude only "
        "null/empty/unusable geometry from distance indexing and report that count."
    )
    print(
        "We will NOT run blanket buffer(0), make_valid(), simplification, "
        "or any source-geometry mutation."
    )

    polygon_types_only = all(
        t in {"Polygon", "MultiPolygon"}
        for t in geom_types
    )

    crs_epsg4326 = (
        gdf.crs is not None
        and gdf.crs.to_epsg() == 4326
    )

    # ------------------------------------------------------------------
    # Corrected records
    # ------------------------------------------------------------------

    validation = {
        "release": "Europe Release 2",
        "step": "09B2B1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "correction": (
            "Step 09B2B incorrectly required Level-1 global bounds to extend "
            "south of -80 degrees. GSHHG v2.3.7 Level 1 excludes Antarctica; "
            "Antarctic shorelines are Levels 5 and 6."
        ),
        "source": {
            "dataset": "GSHHG",
            "version": "2.3.7",
            "selected_layer": "GSHHS_h_L1",
            "resolution": "high",
            "shoreline_level": 1,
            "level_semantics": "land-ocean boundary except Antarctica",
            "archive_sha256": digest,
        },
        "observed": {
            "feature_count": feature_count,
            "crs": str(gdf.crs),
            "geometry_types": geom_types,
            "valid_count": valid_count,
            "invalid_or_empty_count": invalid_count,
            "valid_fraction": valid_fraction,
            "bounds": bounds,
        },
        "corrected_bounds_tests": {
            "longitude_global": bool(longitude_global),
            "northern_coverage_ge_80N": bool(northern_coverage),
            "southern_L1_coverage_between_60S_and_80S": bool(
                southern_coverage_plausible
            ),
            "overall": bool(bounds_plausible_corrected),
        },
        "geometry_policy": (
            "Preserve source geometry. Exclude only null/empty/unusable features "
            "during distance indexing; do not alter source polygons."
        ),
        "distance_semantics_for_next_step": (
            "Use the BOUNDARY of valid Level-1 land polygons as coastline. "
            "Do not use polygon interior distance."
        ),
    }

    CORRECTED_VALIDATION_OUT.write_text(
        json.dumps(validation, indent=2),
        encoding="utf-8",
    )

    CORRECTED_SOURCE_OUT.write_text(
        json.dumps(
            {
                "dataset": "GSHHG",
                "version": "2.3.7",
                "layer": "GSHHS_h_L1",
                "archive_sha256": digest,
                "crs": str(gdf.crs),
                "feature_count": feature_count,
                "valid_feature_count": valid_count,
                "invalid_or_empty_count": invalid_count,
                "bounds": bounds,
                "antarctica_note": (
                    "L1 excludes Antarctica. L5 = Antarctica ice-front; "
                    "L6 = Antarctica grounding line."
                ),
                "source_modified": False,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    qa = {
        "09B2A_pass": q2a.get("status") == "PASS",
        "archive_sha256_matches_acquired_source": digest == EXPECTED_SHA256,
        "features_nonzero": feature_count > 0,
        "crs_epsg4326": crs_epsg4326,
        "polygon_geometry_types_only": polygon_types_only,
        "valid_fraction_ge_99pct": valid_fraction >= 0.99,
        "global_longitude_coverage": longitude_global,
        "northern_coverage_plausible": northern_coverage,
        "antarctica_aware_southern_coverage_plausible":
            southern_coverage_plausible,
        "corrected_global_bounds_plausible":
            bounds_plausible_corrected,
        "source_not_modified": True,
        "no_city_distance_computed": True,
        "no_city_coordinates_changed": True,
        "no_model_fitted": True,
    }

    qa = {k: bool(v) for k, v in qa.items()}

    failed = [k for k, v in qa.items() if not v]

    if failed:
        raise RuntimeError(
            "STEP 09B2B1 QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B2B1",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "corrected_validation":
                        str(CORRECTED_VALIDATION_OUT.relative_to(ROOT)),
                    "corrected_source_metadata":
                        str(CORRECTED_SOURCE_OUT.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nE. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-" * 100)

    print(CORRECTED_VALIDATION_OUT)
    print(CORRECTED_SOURCE_OUT)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B2B1 COMPLETE — CORRECTED GSHHG VALIDATION")
    print("=" * 100)


if __name__ == "__main__":
    main()
