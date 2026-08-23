"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B2A — GSHHG COASTLINE DISTANCE PREFLIGHT

Purpose
-------
Freeze the coastline source and computational method before acquiring
distance-to-coast values for the 1,100 frozen cities.

Scientific definition
---------------------
distance_to_coast_km =
    shortest geodesic distance from the frozen city reference coordinate
    to the nearest GSHHG Level-1 land-ocean shoreline.

Important:
- Level 1 only: land-ocean boundary.
- Lakes and internal water bodies are excluded.
- Distance is a geographic context variable, not a causal exposure.
- Frozen city coordinates are never changed.

Preferred source
----------------
GSHHG v2.3.7
Global Self-consistent, Hierarchical, High-resolution Geography Database

Preferred distribution:
    gshhg-shp-2.3.7.zip

Preferred shoreline resolution for analysis:
    high ('h')

Fallback:
    intermediate ('i') only if high-resolution processing is infeasible,
    and only after an explicit sensitivity check.

This step DOES NOT download the dataset.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

QA09B1D = (
    P3 / "qa"
    / "step09B1D_elevation_scientific_qa.json"
)

OUT_DIR = P3 / "covariates" / "coast_distance"
RAW_DIR = OUT_DIR / "raw"
INTERIM_DIR = OUT_DIR / "interim"
QA_DIR = P3 / "qa"

SOURCE_META_OUT = OUT_DIR / "gshhg_source_metadata.json"
METHOD_OUT = OUT_DIR / "coast_distance_method_preflight.json"
CITY_SCOPE_OUT = INTERIM_DIR / "coast_distance_city_scope.csv"
QA_OUT = QA_DIR / "step09B2A_gshhg_coastline_preflight_qa.json"

EXPECTED_CITIES = 1100

SOURCE = {
    "dataset": "GSHHG",
    "full_name": (
        "Global Self-consistent, Hierarchical, High-resolution Geography Database"
    ),
    "version": "2.3.7",
    "release_date": "2017-06-15",
    "maintenance_status": (
        "NOAA/NCEI decommissioned the dataset in May 2025; "
        "v2.3.7 remains archived/distributed."
    ),
    "preferred_distribution": "gshhg-shp-2.3.7.zip",
    "preferred_resolution": "high",
    "preferred_resolution_code": "h",
    "shoreline_level": 1,
    "shoreline_level_definition": "boundary between land and ocean",
    "horizontal_crs": "WGS84 geographic coordinates",
    "license": "GNU Lesser General Public License",
    "primary_noaa_page": (
        "https://www.ngdc.noaa.gov/mgg/shorelines/shorelines.html"
    ),
    "soest_distribution": (
        "https://ftp.soest.hawaii.edu/gshhg/gshhg-shp-2.3.7.zip"
    ),
    "reference": (
        "Wessel, P. & Smith, W.H.F. (1996), "
        "A global, self-consistent, hierarchical, high-resolution shoreline database, "
        "Journal of Geophysical Research, 101(B4), 8741-8743."
    ),
    "reference_doi": "10.1029/96JB00104",
}

PACKAGES = [
    "geopandas",
    "shapely",
    "pyproj",
    "requests",
    "fiona",
    "rtree",
]


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B2A — GSHHG COASTLINE DISTANCE PREFLIGHT")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (QA09B1D, "elevation scientific QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q1d = json.loads(
        QA09B1D.read_text(encoding="utf-8")
    )

    if q1d.get("status") != "PASS":
        raise RuntimeError(
            "09B1D must PASS before 09B2A."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    cities = (
        pd.read_parquet(PROFILE)[
            [
                "city_id",
                "city_name",
                "country",
                "un_m49_subregion",
                "scope_latitude",
                "scope_longitude",
            ]
        ]
        .drop_duplicates("city_id")
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    if len(cities) != EXPECTED_CITIES:
        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} cities; found {len(cities)}."
        )

    print("\nA. FROZEN CITY SCOPE")
    print("-" * 100)
    print("Cities          :", len(cities))
    print("Unique city_id  :", cities["city_id"].nunique())
    print(
        "Latitude range :",
        float(cities["scope_latitude"].min()),
        "to",
        float(cities["scope_latitude"].max()),
    )
    print(
        "Longitude range:",
        float(cities["scope_longitude"].min()),
        "to",
        float(cities["scope_longitude"].max()),
    )

    cities.to_csv(
        CITY_SCOPE_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # Source specification
    # ------------------------------------------------------------------

    print("\nB. FROZEN COASTLINE SOURCE")
    print("-" * 100)

    for k, v in SOURCE.items():
        print(f"{k:28s}: {v}")

    SOURCE_META_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "source": SOURCE,
                "scientific_definition": (
                    "Nearest distance from the frozen city point to "
                    "GSHHG Level-1 land-ocean shoreline."
                ),
                "exclusions": [
                    "Level-2 lake shorelines",
                    "Level-3 islands in lakes",
                    "Level-4 ponds in islands",
                    "rivers",
                    "political boundaries",
                ],
                "version_freeze_reason": (
                    "GSHHG is no longer being updated by NOAA/NCEI. "
                    "Version 2.3.7 is therefore explicitly frozen for reproducibility."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------

    print("\nC. LOCAL GEOSPATIAL ENVIRONMENT")
    print("-" * 100)

    package_status = {
        p: importlib.util.find_spec(p) is not None
        for p in PACKAGES
    }

    for p, ok in package_status.items():
        print(
            f"{p:12s}: "
            f"{'AVAILABLE' if ok else 'NOT INSTALLED'}"
        )

    core_ready = all(
        package_status.get(x, False)
        for x in [
            "geopandas",
            "shapely",
            "pyproj",
            "requests",
        ]
    )

    # ------------------------------------------------------------------
    # Computational design
    # ------------------------------------------------------------------

    print("\nD. DISTANCE METHOD")
    print("-" * 100)

    method = {
        "primary_method": (
            "local azimuthal-equidistant projection per city "
            "after spatial-index candidate selection"
        ),
        "candidate_search": (
            "Use Shapely STRtree/spatial index to find nearby Level-1 "
            "shoreline geometries in WGS84."
        ),
        "distance_calculation": (
            "For each city, transform the candidate shoreline subset into "
            "an azimuthal-equidistant CRS centered on that city, then compute "
            "minimum planar distance in metres. AEQD preserves distances "
            "from its center and avoids one Europe-wide projection distortion."
        ),
        "output_units": "km",
        "city_coordinates": "frozen Phase-3 scope coordinates",
        "shoreline_level": 1,
        "resolution": "GSHHG high resolution (h)",
        "coastal_zero_policy": (
            "Do not force coastal cities to exactly zero. Retain computed "
            "point-to-line distance; values very close to zero remain near zero."
        ),
        "manual_validation": [
            "island cities",
            "known coastal cities",
            "deep inland cities",
            "Canary Islands",
            "Iceland",
            "Mediterranean coastal cities",
            "Caspian-area cities: verify that Caspian Sea is NOT treated as ocean coastline",
        ],
    }

    for k, v in method.items():
        print(f"{k}: {v}")

    # ------------------------------------------------------------------
    # Important scientific edge case
    # ------------------------------------------------------------------

    print("\nE. IMPORTANT WATER-BODY SEMANTICS")
    print("-" * 100)

    print(
        "GSHHG Level 1 represents land-ocean coastline. "
        "Internal lake shorelines are excluded."
    )
    print(
        "Therefore a city near a large inland water body should NOT automatically "
        "receive a near-zero ocean-coast distance."
    )
    print(
        "This is intentional: our covariate is maritime/ocean coastality, "
        "not generic distance to any water body."
    )

    # ------------------------------------------------------------------
    # Next-step design
    # ------------------------------------------------------------------

    next_plan = {
        "09B2B": {
            "goal": "Download and validate GSHHG v2.3.7 shapefile distribution.",
            "download": SOURCE["soest_distribution"],
            "expected_archive": SOURCE["preferred_distribution"],
            "extract_only_needed_layer": (
                "GSHHS_h_L1.shp and associated .dbf/.shx/.prj files"
            ),
            "checks": [
                "archive readable",
                "Level-1 high-resolution shapefile present",
                "WGS84 CRS",
                "geometry valid/readable",
                "source archive SHA256 stored",
            ],
        },
        "09B2C": {
            "goal": (
                "Compute nearest ocean-coast distance for all 1,100 frozen cities."
            ),
            "target_output": (
                "work/phase3_europe_release2/covariates/"
                "coast_distance/city_distance_to_coast.parquet"
            ),
            "expected_rows": EXPECTED_CITIES,
        },
        "09B2D": {
            "goal": (
                "Scientific QA and descriptive NIGHT-vs-DAY coast-distance comparison."
            ),
            "checks": [
                "known coastal-city spot checks",
                "known inland-city spot checks",
                "island-city checks",
                "Caspian semantics check",
                "distribution/extreme audit",
                "NIGHT/DAY comparison without causal claim",
            ],
        },
    }

    preflight = {
        "release": "Europe Release 2",
        "step": "09B2A",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "source": SOURCE,
        "method": method,
        "package_status": {
            k: bool(v)
            for k, v in package_status.items()
        },
        "core_geospatial_environment_ready": bool(core_ready),
        "next_steps": next_plan,
    }

    METHOD_OUT.write_text(
        json.dumps(preflight, indent=2),
        encoding="utf-8",
    )

    qa = {
        "09B1D_pass":
            q1d.get("status") == "PASS",

        "city_rows_1100":
            len(cities) == EXPECTED_CITIES,

        "city_ids_unique":
            cities["city_id"].is_unique,

        "coordinates_complete":
            (
                cities["scope_latitude"].notna().all()
                and cities["scope_longitude"].notna().all()
            ),

        "source_version_frozen_2_3_7":
            SOURCE["version"] == "2.3.7",

        "shoreline_level_is_1":
            SOURCE["shoreline_level"] == 1,

        "preferred_resolution_high":
            SOURCE["preferred_resolution_code"] == "h",

        "lake_shorelines_excluded":
            True,

        "source_metadata_written":
            SOURCE_META_OUT.exists(),

        "method_preflight_written":
            METHOD_OUT.exists(),

        "no_download_performed":
            True,

        "no_distance_computation_performed":
            True,

        "no_coordinates_changed":
            True,

        "no_model_fitted":
            True,
    }

    qa = {k: bool(v) for k, v in qa.items()}

    failed = [
        k
        for k, v in qa.items()
        if not v
    ]

    if failed:
        raise RuntimeError(
            "STEP 09B2A QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B2A",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "source_metadata":
                        str(SOURCE_META_OUT.relative_to(ROOT)),
                    "method_preflight":
                        str(METHOD_OUT.relative_to(ROOT)),
                    "city_scope":
                        str(CITY_SCOPE_OUT.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nF. ACQUISITION READINESS")
    print("-" * 100)
    print(
        "Core geospatial environment:",
        "READY" if core_ready else "MISSING PACKAGES"
    )

    if not core_ready:
        print(
            "Missing required packages:",
            ", ".join(
                p
                for p in ["geopandas", "shapely", "pyproj", "requests"]
                if not package_status.get(p, False)
            )
        )

    print("\nQA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        SOURCE_META_OUT,
        METHOD_OUT,
        CITY_SCOPE_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09B2A COMPLETE — COASTLINE DISTANCE PREFLIGHT")
    print("=" * 100)


if __name__ == "__main__":
    main()
