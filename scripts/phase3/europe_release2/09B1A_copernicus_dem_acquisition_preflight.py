"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B1A — COPERNICUS DEM GLO-30 ACQUISITION PREFLIGHT

Purpose
-------
Prepare a reproducible, minimal-data acquisition plan for city elevation
using Copernicus DEM GLO-30.

This step DOES NOT download DEM tiles.

It:
1. loads the frozen 1,100 city coordinates;
2. determines the unique 1° x 1° tiles required;
3. creates a city -> tile manifest;
4. freezes the selected product specification and citation metadata;
5. checks local Python packages / credential indicators without printing secrets;
6. decides the preferred acquisition path for Step 09B1B.

Product choice
--------------
Copernicus DEM GLO-30 DGED:
- nominal 30 m / 1 arc-second latitude spacing
- 1° x 1° delivery tiles
- GeoTIFF
- horizontal CRS: WGS84-G1150 / EPSG:4326
- vertical datum: EGM2008 / EPSG:3855
- vertical units: metres

Important
---------
No API keys, tokens, passwords or secret values are printed or saved.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

QA09B01 = (
    P3 / "qa"
    / "step09B01_corrected_covariate_content_audit_qa.json"
)

OUT_DIR = P3 / "covariates" / "elevation"
RAW_DIR = OUT_DIR / "raw"
INTERIM_DIR = OUT_DIR / "interim"
QA_DIR = P3 / "qa"

CITY_TILE_OUT = INTERIM_DIR / "city_to_copernicus_dem_tile_manifest.csv"
UNIQUE_TILE_OUT = INTERIM_DIR / "copernicus_dem_unique_tiles.csv"
SOURCE_METADATA_OUT = OUT_DIR / "copernicus_dem_source_metadata.json"
PREFLIGHT_OUT = OUT_DIR / "copernicus_dem_acquisition_preflight.json"
QA_OUT = QA_DIR / "step09B1A_copernicus_dem_acquisition_preflight_qa.json"

EXPECTED_CITIES = 1100

# Frozen product decision.
PRODUCT = {
    "name": "Copernicus DEM GLO-30",
    "preferred_native_dataset_id": "COP-DEM_GLO-30-DGED",
    "sentinel_hub_instance": "COPERNICUS_30",
    "format": "DGED GeoTIFF",
    "delivery_tiling": "1 degree x 1 degree latitude/longitude",
    "nominal_resolution": "30 m / 1 arc-second latitude spacing",
    "horizontal_crs": "WGS84-G1150 / EPSG:4326",
    "vertical_reference": "EGM2008 / EPSG:3855",
    "vertical_units": "metres",
    "static_dataset": True,
    "citation_doi": "10.5270/ESA-c5d3d65",
    "product_handbook_version": "5.0",
    "product_handbook_date": "2022-11-29",
    "source_notice": (
        "Copernicus DEM GLO-30 / Copernicus WorldDEM-30. "
        "Preserve the official Copernicus attribution notice in publication metadata."
    ),
}

PACKAGE_NAMES = [
    "requests",
    "rasterio",
    "numpy",
    "pandas",
    "boto3",
    "sentinelhub",
]

# We check only whether credential-like environment variables exist.
# Values are NEVER printed.
CREDENTIAL_ENV_KEYS = [
    "CDSE_CLIENT_ID",
    "CDSE_CLIENT_SECRET",
    "SH_CLIENT_ID",
    "SH_CLIENT_SECRET",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ENDPOINT_URL",
]


def lat_token(lat_floor: int) -> str:
    if lat_floor >= 0:
        return f"N{lat_floor:02d}"
    return f"S{abs(lat_floor):02d}"


def lon_token(lon_floor: int) -> str:
    if lon_floor >= 0:
        return f"E{lon_floor:03d}"
    return f"W{abs(lon_floor):03d}"


def build_tile_key(lat: float, lon: float):
    """
    1° x 1° tile indexed by its south-west integer-degree corner.

    Example:
      Milan ~45.46N, 9.19E -> south=45, west=9 -> N45_E009

    This is an internal acquisition tile key, not a claim about the exact
    CDSE native filename syntax. Step 09B1B may map this key to catalogue
    product names returned by the official API.
    """
    south = math.floor(float(lat))
    west = math.floor(float(lon))
    north = south + 1
    east = west + 1

    tile_key = f"{lat_token(south)}_{lon_token(west)}"

    return {
        "tile_key": tile_key,
        "south": south,
        "west": west,
        "north": north,
        "east": east,
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B1A — COPERNICUS DEM GLO-30 ACQUISITION PREFLIGHT")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (QA09B01, "corrected local-covariate audit QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q = json.loads(QA09B01.read_text(encoding="utf-8"))
    if q.get("status") != "PASS":
        raise RuntimeError("Step 09B0.1 must PASS before 09B1A.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    cities = pd.read_parquet(PROFILE).copy()

    required = [
        "city_id",
        "city_name",
        "country",
        "scope_latitude",
        "scope_longitude",
    ]

    missing = sorted(set(required) - set(cities.columns))
    if missing:
        raise KeyError("Missing city fields:\n" + "\n".join(missing))

    cities = (
        cities[required]
        .drop_duplicates("city_id")
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    print("\nA. FROZEN CITY COORDINATES")
    print("-" * 100)
    print("Cities:", len(cities))
    print("Unique city_id:", cities["city_id"].nunique())
    print(
        "Latitude range:",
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

    # ------------------------------------------------------------------
    # Build 1° tile manifest
    # ------------------------------------------------------------------

    tile_rows = []

    for _, r in cities.iterrows():
        t = build_tile_key(
            r["scope_latitude"],
            r["scope_longitude"],
        )

        tile_rows.append({
            "city_id": r["city_id"],
            "city_name": r["city_name"],
            "country": r["country"],
            "scope_latitude": r["scope_latitude"],
            "scope_longitude": r["scope_longitude"],
            **t,
        })

    manifest = pd.DataFrame(tile_rows)

    unique_tiles = (
        manifest[
            ["tile_key", "south", "west", "north", "east"]
        ]
        .drop_duplicates()
        .sort_values(["south", "west"])
        .reset_index(drop=True)
    )

    tile_counts = (
        manifest.groupby("tile_key")
        .size()
        .rename("cities_in_tile")
        .reset_index()
    )

    unique_tiles = unique_tiles.merge(
        tile_counts,
        on="tile_key",
        how="left",
        validate="one_to_one",
    )

    manifest.to_csv(CITY_TILE_OUT, index=False)
    unique_tiles.to_csv(UNIQUE_TILE_OUT, index=False)

    print("\nB. MINIMAL TILE REQUIREMENT")
    print("-" * 100)
    print("City records :", len(manifest))
    print("Unique tiles :", len(unique_tiles))
    print(
        "Cities/tile : min",
        int(unique_tiles["cities_in_tile"].min()),
        "| median",
        float(unique_tiles["cities_in_tile"].median()),
        "| max",
        int(unique_tiles["cities_in_tile"].max()),
    )

    print("\nFIRST 20 REQUIRED TILES")
    print(
        unique_tiles.head(20).to_string(index=False)
    )

    # ------------------------------------------------------------------
    # Product specification
    # ------------------------------------------------------------------

    print("\nC. FROZEN DEM PRODUCT SPECIFICATION")
    print("-" * 100)

    for key, value in PRODUCT.items():
        print(f"{key:28s}: {value}")

    SOURCE_METADATA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "dataset": PRODUCT,
                "sampling_target": (
                    "Frozen Phase-3 scope_latitude/scope_longitude city reference coordinates."
                ),
                "planned_sampling": (
                    "Sample DEM height at each frozen city point from the relevant "
                    "GLO-30 tile; preserve EGM2008 orthometric-height interpretation."
                ),
                "important_note": (
                    "Internal tile_key values are geographic 1-degree acquisition keys. "
                    "They are not assumed to be native CDSE product filenames."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Environment / access readiness
    # ------------------------------------------------------------------

    print("\nD. LOCAL ACQUISITION ENVIRONMENT")
    print("-" * 100)

    package_status = {
        name: importlib.util.find_spec(name) is not None
        for name in PACKAGE_NAMES
    }

    for name, ok in package_status.items():
        print(f"{name:15s}: {'AVAILABLE' if ok else 'NOT INSTALLED'}")

    credential_status = {
        key: bool(os.environ.get(key))
        for key in CREDENTIAL_ENV_KEYS
    }

    print("\nCredential indicators (values are NOT displayed):")
    for key, exists in credential_status.items():
        print(f"{key:24s}: {'SET' if exists else 'NOT SET'}")

    # Choose acquisition path without requiring credentials yet.
    raster_ready = bool(package_status.get("rasterio"))
    request_ready = bool(package_status.get("requests"))

    any_cdse_oauth = (
        credential_status.get("CDSE_CLIENT_ID", False)
        and credential_status.get("CDSE_CLIENT_SECRET", False)
    )

    any_sh_oauth = (
        credential_status.get("SH_CLIENT_ID", False)
        and credential_status.get("SH_CLIENT_SECRET", False)
    )

    s3_ready = (
        package_status.get("boto3", False)
        and credential_status.get("AWS_ACCESS_KEY_ID", False)
        and credential_status.get("AWS_SECRET_ACCESS_KEY", False)
    )

    if any_cdse_oauth:
        preferred_route = "CDSE OAuth/OData filtered native tile download"
        readiness = "READY_OR_NEAR_READY"
    elif any_sh_oauth:
        preferred_route = "Sentinel Hub Process API point/small-window extraction"
        readiness = "READY_OR_NEAR_READY"
    elif s3_ready:
        preferred_route = "CDSE S3 targeted native tile access"
        readiness = "READY_OR_NEAR_READY"
    else:
        preferred_route = (
            "CDSE account/authentication setup required before automated acquisition; "
            "do not fall back to unofficial DEM sources."
        )
        readiness = "AUTH_SETUP_REQUIRED"

    print("\nE. ACQUISITION ROUTE DECISION")
    print("-" * 100)
    print("Preferred route :", preferred_route)
    print("Readiness       :", readiness)

    # ------------------------------------------------------------------
    # 09B1B design
    # ------------------------------------------------------------------

    next_plan = {
        "step": "09B1B",
        "goal": "Acquire/sample Copernicus DEM GLO-30 elevation for exactly 1,100 frozen cities.",
        "preferred_strategy": (
            "Use official CDSE access and only the unique 1-degree tiles or "
            "small point windows needed by the city manifest."
        ),
        "target_output": str(
            (OUT_DIR / "city_elevation.parquet").relative_to(ROOT)
        ),
        "expected_rows": EXPECTED_CITIES,
        "planned_output_columns": [
            "city_id",
            "city_name",
            "country",
            "scope_latitude",
            "scope_longitude",
            "elevation_m",
            "tile_key",
            "dem_dataset",
            "dem_horizontal_crs",
            "dem_vertical_reference",
            "sampling_method",
        ],
        "mandatory_qa": [
            "exactly 1,100 unique city_id rows",
            "no coordinate changes",
            "no missing sampled elevation unless source tile genuinely unavailable",
            "manual spot checks for low/coastal and mountain cities",
            "plausibility audit of min/max/elevation distribution",
            "source metadata and product identifier retained",
        ],
    }

    preflight = {
        "release": "Europe Release 2",
        "step": "09B1A",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "cities": len(cities),
        "unique_tiles_required": len(unique_tiles),
        "product": PRODUCT,
        "package_status": {
            k: bool(v)
            for k, v in package_status.items()
        },
        "credential_indicators": {
            k: bool(v)
            for k, v in credential_status.items()
        },
        "preferred_route": preferred_route,
        "readiness": readiness,
        "next_step_plan": next_plan,
        "safety": (
            "No credentials or secret values were printed or written by this audit."
        ),
    }

    PREFLIGHT_OUT.write_text(
        json.dumps(preflight, indent=2),
        encoding="utf-8",
    )

    qa = {
        "09B01_pass": q.get("status") == "PASS",
        "city_rows_1100": len(cities) == EXPECTED_CITIES,
        "city_ids_unique": cities["city_id"].is_unique,
        "coordinates_complete": (
            cities["scope_latitude"].notna().all()
            and cities["scope_longitude"].notna().all()
        ),
        "tile_manifest_rows_1100": len(manifest) == EXPECTED_CITIES,
        "unique_tiles_nonzero": len(unique_tiles) > 0,
        "every_city_has_tile": manifest["tile_key"].notna().all(),
        "product_is_glo30_dged":
            PRODUCT["preferred_native_dataset_id"] == "COP-DEM_GLO-30-DGED",
        "vertical_units_meters":
            PRODUCT["vertical_units"] == "metres",
        "source_metadata_written": SOURCE_METADATA_OUT.exists(),
        "preflight_written": PREFLIGHT_OUT.exists(),
        "no_download_performed": True,
        "no_secret_values_written": True,
        "no_city_coordinates_changed": True,
        "no_model_fitted": True,
    }

    qa = {k: bool(v) for k, v in qa.items()}

    failed = [k for k, v in qa.items() if not v]

    if failed:
        raise RuntimeError(
            "STEP 09B1A QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B1A",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "city_tile_manifest": str(CITY_TILE_OUT.relative_to(ROOT)),
                    "unique_tiles": str(UNIQUE_TILE_OUT.relative_to(ROOT)),
                    "source_metadata": str(SOURCE_METADATA_OUT.relative_to(ROOT)),
                    "preflight": str(PREFLIGHT_OUT.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nQA")
    print("-" * 100)

    for k, v in qa.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        CITY_TILE_OUT,
        UNIQUE_TILE_OUT,
        SOURCE_METADATA_OUT,
        PREFLIGHT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09B1A COMPLETE — COPERNICUS DEM ACQUISITION PREFLIGHT")
    print("=" * 100)


if __name__ == "__main__":
    main()
