"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09A — EXTERNAL COVARIATE SOURCE AUDIT

Purpose
-------
Prepare, but DO NOT YET DOWNLOAD, the external geographic/climate covariates
needed to investigate the NIGHT-dominant vs DAY-dominant persistent
disagreement profiles.

Primary candidate covariates
----------------------------
1. Elevation
2. Distance to coastline
3. Köppen-Geiger climate class
4. Moisture / humidity context derived from 2m temperature + dewpoint

Design principles
-----------------
- Prefer authoritative, reproducible, Europe-wide/global datasets.
- Prefer covariates that can be sampled consistently for all 1,100 cities.
- Avoid adding many weakly justified variables before core geography/climate
  context is established.
- This step does not download, merge, model, or make causal claims.

Outputs
-------
work/phase3_europe_release2/covariates/
    external_covariate_registry.csv
    external_covariate_acquisition_plan.csv
    existing_covariate_file_inventory.csv
    external_covariate_source_audit.json

work/phase3_europe_release2/qa/
    step09A_external_covariate_source_audit_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

QA08D = (
    P3 / "qa"
    / "step08D_two_regime_robustness_qa.json"
)

OUT_DIR = P3 / "covariates"
QA_DIR = P3 / "qa"

REGISTRY_OUT = OUT_DIR / "external_covariate_registry.csv"
PLAN_OUT = OUT_DIR / "external_covariate_acquisition_plan.csv"
INVENTORY_OUT = OUT_DIR / "existing_covariate_file_inventory.csv"
AUDIT_OUT = OUT_DIR / "external_covariate_source_audit.json"
QA_OUT = QA_DIR / "step09A_external_covariate_source_audit_qa.json"

EXPECTED_CITIES = 1100

# Authoritative source registry frozen for the next acquisition step.
SOURCES = [
    {
        "covariate_id": "elevation_m",
        "covariate_group": "terrain",
        "priority": "core",
        "recommended_dataset": "Copernicus DEM GLO-30",
        "provider": "Copernicus / European Union",
        "product_resolution": "30 m public global DEM (GLO-30; GLO-90 fallback where applicable)",
        "temporal_character": "static",
        "proposed_city_statistic": "elevation at city reference coordinate",
        "units": "m",
        "scientific_role": "topographic context; controls broad thermal/elevation differences",
        "recommended_method": "sample DEM at frozen city scope_latitude/scope_longitude",
        "source_identifier": "Copernicus DEM / COPERNICUS_30",
        "source_reference": "Copernicus Data Space DEM documentation",
        "license_note": "check Copernicus DEM product terms in acquisition step",
        "essential_for_09B": True,
    },
    {
        "covariate_id": "distance_to_coast_km",
        "covariate_group": "geography",
        "priority": "core",
        "recommended_dataset": "GSHHG shoreline",
        "provider": "NOAA / University of Hawai'i",
        "product_resolution": "multiple shoreline resolutions; use high or intermediate for Europe",
        "temporal_character": "static",
        "proposed_city_statistic": "geodesic distance from city coordinate to nearest ocean coastline",
        "units": "km",
        "scientific_role": "tests maritime/coastal context without visually inferring coastality",
        "recommended_method": "nearest distance to GSHHG level-1 ocean shoreline only",
        "source_identifier": "GSHHG",
        "source_reference": "Wessel & Smith shoreline database; NOAA NCEI distribution",
        "license_note": "GNU LGPL according to NOAA resource page",
        "essential_for_09B": True,
    },
    {
        "covariate_id": "koppen_geiger_1991_2020",
        "covariate_group": "climate_class",
        "priority": "core",
        "recommended_dataset": "Köppen-Geiger v2 historical 1991-2020",
        "provider": "Beck et al. / Scientific Data",
        "product_resolution": "0.01 degree (~1 km) recommended",
        "temporal_character": "1991-2020 climatological class",
        "proposed_city_statistic": "climate subclass at city reference coordinate",
        "units": "categorical",
        "scientific_role": "broad climate-regime context",
        "recommended_method": "sample 1991-2020 historical 0.01-degree raster at city coordinate",
        "source_identifier": "Beck et al. 2023; Scientific Data 10:724",
        "source_reference": "doi:10.1038/s41597-023-02549-6",
        "license_note": "open data; preserve dataset citation and class confidence if used",
        "essential_for_09B": True,
    },
    {
        "covariate_id": "era5land_dewpoint_context",
        "covariate_group": "moisture",
        "priority": "core",
        "recommended_dataset": "ERA5-Land hourly",
        "provider": "Copernicus Climate Change Service / ECMWF",
        "product_resolution": "0.1 degree distributed; native ~9 km",
        "temporal_character": "hourly, 1950-present",
        "proposed_city_statistic": "1991-2025 dewpoint/humidity climatology matched to city coordinates",
        "units": "K/degC plus derived humidity quantities",
        "scientific_role": "moisture context relevant to nighttime cooling and apparent heat",
        "recommended_method": (
            "extract 2m temperature and 2m dewpoint for 1991-2025; "
            "derive a small pre-specified set such as mean warm-season dewpoint "
            "and/or relative humidity; avoid many redundant humidity metrics"
        ),
        "source_identifier": "ERA5-Land DOI 10.24381/cds.e2161bac",
        "source_reference": "Copernicus Climate Data Store",
        "license_note": "CC-BY",
        "essential_for_09B": True,
    },
    {
        "covariate_id": "population_2025",
        "covariate_group": "existing",
        "priority": "existing",
        "recommended_dataset": "already frozen in project city identity",
        "provider": "existing Phase-2 dataset",
        "product_resolution": "city",
        "temporal_character": "2025",
        "proposed_city_statistic": "existing population_2025",
        "units": "persons",
        "scientific_role": "city-size context; not treated as climate mechanism",
        "recommended_method": "reuse only; do not reacquire",
        "source_identifier": "existing project field",
        "source_reference": "Phase-2 frozen city identity",
        "license_note": "inherit Phase-2 provenance",
        "essential_for_09B": False,
    },
    {
        "covariate_id": "latitude_longitude",
        "covariate_group": "existing",
        "priority": "existing",
        "recommended_dataset": "already frozen city scope coordinates",
        "provider": "existing Phase-2 dataset",
        "product_resolution": "city point",
        "temporal_character": "static",
        "proposed_city_statistic": "scope_latitude, scope_longitude",
        "units": "degrees",
        "scientific_role": "basic geographic adjustment and extraction coordinates",
        "recommended_method": "reuse exactly; do not geocode again",
        "source_identifier": "existing project fields",
        "source_reference": "Phase-2 frozen city identity",
        "license_note": "inherit Phase-2 provenance",
        "essential_for_09B": False,
    },
]

SEARCH_TOKENS = {
    "elevation": ["dem", "elev", "elevation", "copernicus"],
    "coast": ["coast", "shore", "gshhg", "shoreline"],
    "koppen": ["koppen", "koeppen", "kg_class"],
    "moisture": ["dewpoint", "dew_point", "humidity", "relative_humidity", "era5"],
}


def main():
    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09A — EXTERNAL COVARIATE SOURCE AUDIT")
    print("=" * 100)

    if not PROFILE.exists():
        raise FileNotFoundError(PROFILE)
    if not QA08D.exists():
        raise FileNotFoundError(QA08D)

    q8d = json.loads(QA08D.read_text(encoding="utf-8"))
    if q8d.get("status") != "PASS":
        raise RuntimeError("Step 08D must PASS before Step 09A.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    profile = pd.read_parquet(PROFILE)

    print("\nA. FROZEN CITY FRAME")
    print("-" * 100)
    print("Cities:", len(profile))
    print("Unique city_id:", profile["city_id"].nunique())
    print("Latitude missing:", int(profile["scope_latitude"].isna().sum()))
    print("Longitude missing:", int(profile["scope_longitude"].isna().sum()))

    # ------------------------------------------------------------------
    # Source registry
    # ------------------------------------------------------------------
    registry = pd.DataFrame(SOURCES)
    registry.to_csv(REGISTRY_OUT, index=False)

    print("\nB. RECOMMENDED COVARIATE SOURCES")
    print("-" * 100)
    print(
        registry[
            [
                "covariate_id",
                "priority",
                "recommended_dataset",
                "product_resolution",
                "proposed_city_statistic",
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # Search local project for possible pre-existing files.
    # ------------------------------------------------------------------
    print("\nC. EXISTING PROJECT FILE AUDIT")
    print("-" * 100)

    inventory_rows = []

    extensions = {
        ".tif", ".tiff", ".gpkg", ".shp", ".geojson",
        ".nc", ".grib", ".grib2", ".parquet", ".csv", ".zip"
    }

    # Exclude .venv and web output bulk.
    excluded_parts = {
        ".venv",
        "__pycache__",
        "ORBIDENSE_Final_Web_Redesign",
    }

    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in extensions:
            continue
        if any(part in excluded_parts for part in p.parts):
            continue

        name_lower = p.name.lower()

        matches = []
        for group, tokens in SEARCH_TOKENS.items():
            if any(t in name_lower for t in tokens):
                matches.append(group)

        if matches:
            inventory_rows.append({
                "path": str(p.relative_to(ROOT)),
                "filename": p.name,
                "suffix": p.suffix.lower(),
                "matched_covariate_groups": ";".join(matches),
                "size_mb": round(p.stat().st_size / (1024**2), 3),
            })

    inventory = pd.DataFrame(
        inventory_rows,
        columns=[
            "path", "filename", "suffix",
            "matched_covariate_groups", "size_mb"
        ]
    )

    inventory.to_csv(INVENTORY_OUT, index=False)

    if len(inventory):
        print(inventory.to_string(index=False))
    else:
        print("No clearly named existing external-covariate files found.")

    # ------------------------------------------------------------------
    # Acquisition plan
    # ------------------------------------------------------------------
    print("\nD. 09B ACQUISITION PLAN")
    print("-" * 100)

    local_groups = set()
    if len(inventory):
        for cell in inventory["matched_covariate_groups"]:
            local_groups.update(str(cell).split(";"))

    plan_rows = [
        {
            "sequence": 1,
            "covariate": "Elevation",
            "registry_id": "elevation_m",
            "status": "audit_existing_first" if "elevation" in local_groups else "acquire",
            "target_output": "city_elevation.parquet",
            "city_rows_expected": EXPECTED_CITIES,
            "qa_requirement": "all cities sampled; plausible elevation range; source/version recorded",
        },
        {
            "sequence": 2,
            "covariate": "Distance to ocean coastline",
            "registry_id": "distance_to_coast_km",
            "status": "audit_existing_first" if "coast" in local_groups else "acquire",
            "target_output": "city_distance_to_coast.parquet",
            "city_rows_expected": EXPECTED_CITIES,
            "qa_requirement": (
                "GSHHG level-1 only; geodesic/projected distance method documented; "
                "islands/coastal cities manually spot-checked"
            ),
        },
        {
            "sequence": 3,
            "covariate": "Köppen-Geiger 1991-2020",
            "registry_id": "koppen_geiger_1991_2020",
            "status": "audit_existing_first" if "koppen" in local_groups else "acquire",
            "target_output": "city_koppen_geiger.parquet",
            "city_rows_expected": EXPECTED_CITIES,
            "qa_requirement": "all land cities classified; class legend/version/confidence retained",
        },
        {
            "sequence": 4,
            "covariate": "ERA5-Land moisture context",
            "registry_id": "era5land_dewpoint_context",
            "status": "audit_existing_first" if "moisture" in local_groups else "acquire",
            "target_output": "city_moisture_context_1991_2025.parquet",
            "city_rows_expected": EXPECTED_CITIES,
            "qa_requirement": (
                "same frozen coordinates; exact 1991-2025 period; "
                "temperature/dewpoint units checked; derived humidity formula documented"
            ),
        },
        {
            "sequence": 5,
            "covariate": "Integrated covariate table",
            "registry_id": "integrated",
            "status": "after_core_acquisition",
            "target_output": "city_external_covariates.parquet",
            "city_rows_expected": EXPECTED_CITIES,
            "qa_requirement": "one row per city; no changed city IDs/coordinates; missingness report",
        },
    ]

    plan = pd.DataFrame(plan_rows)
    plan.to_csv(PLAN_OUT, index=False)
    print(plan.to_string(index=False))

    # ------------------------------------------------------------------
    # Explicit exclusions for this stage
    # ------------------------------------------------------------------
    deferred = [
        "imperviousness / built-up intensity",
        "NDVI / vegetation",
        "urban morphology",
        "local climate zone",
        "anthropogenic heat",
        "income / vulnerability / health outcomes",
    ]

    audit = {
        "release": "Europe Release 2",
        "step": "09A",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "purpose": (
            "Freeze defensible external geographic/climate covariate sources "
            "before acquisition and mechanism analysis."
        ),
        "core_covariates": [
            "elevation_m",
            "distance_to_coast_km",
            "koppen_geiger_1991_2020",
            "era5land_dewpoint_context",
        ],
        "deferred_until_core_context_is_tested": deferred,
        "source_decisions": {
            x["covariate_id"]: {
                "dataset": x["recommended_dataset"],
                "provider": x["provider"],
                "resolution": x["product_resolution"],
                "reference": x["source_reference"],
            }
            for x in SOURCES
        },
        "methodological_rules": [
            "Reuse frozen city coordinates; never geocode cities again.",
            "Do not infer coastality from city names or visual inspection.",
            "Keep Köppen class categorical; do not assign arbitrary numeric order.",
            "Use only a small pre-specified moisture set to avoid feature proliferation.",
            "Do not add urban-form variables until core geographic/climate context is evaluated.",
            "External-covariate associations remain observational and non-causal.",
        ],
        "existing_candidate_files_found": int(len(inventory)),
    }

    AUDIT_OUT.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    qa = {
        "08D_pass": q8d.get("status") == "PASS",
        "profile_rows_1100": len(profile) == EXPECTED_CITIES,
        "profile_unique_city_id": profile["city_id"].is_unique,
        "coordinates_complete": (
            profile["scope_latitude"].notna().all()
            and profile["scope_longitude"].notna().all()
        ),
        "four_core_external_covariates_defined":
            int(registry["essential_for_09B"].sum()) == 4,
        "registry_written": REGISTRY_OUT.exists(),
        "acquisition_plan_written": PLAN_OUT.exists(),
        "inventory_written": INVENTORY_OUT.exists(),
        "no_download_performed": True,
        "no_model_fitted": True,
        "no_causal_claim": True,
    }
# Convert NumPy/Pandas scalar booleans to native Python bool
    qa = {k: bool(v) for k, v in qa.items()}

    failed = [k for k, v in qa.items() if not bool(v)]
    if failed:
        raise RuntimeError(
            "STEP 09A QA FAILED:\n" + "\n".join(f"  - {x}" for x in failed)
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09A",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "registry": str(REGISTRY_OUT.relative_to(ROOT)),
                    "acquisition_plan": str(PLAN_OUT.relative_to(ROOT)),
                    "existing_inventory": str(INVENTORY_OUT.relative_to(ROOT)),
                    "audit": str(AUDIT_OUT.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nE. DEFERRED VARIABLES")
    print("-" * 100)
    for x in deferred:
        print(" -", x)

    print("\nQA")
    print("-" * 100)
    for k, v in qa.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-" * 100)
    for p in [REGISTRY_OUT, PLAN_OUT, INVENTORY_OUT, AUDIT_OUT, QA_OUT]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09A COMPLETE — EXTERNAL COVARIATE SOURCE AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
