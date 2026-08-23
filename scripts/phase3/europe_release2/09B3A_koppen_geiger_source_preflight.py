"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B3A — KÖPPEN-GEIGER SOURCE / VERSION PREFLIGHT

Purpose
-------
Freeze the climate-classification source, historical period, spatial
resolution, sampling semantics and version handling before downloading
or assigning Köppen-Geiger classes to the 1,100 frozen cities.

Scientific choice
-----------------
Historical Köppen-Geiger climate classification:
    period      = 1991-2020
    resolution  = 0.01 degree (~1 km)
    source      = Beck et al. (2023) / GloH2O distribution
    license     = CC BY 4.0

Important version note
----------------------
The Beck et al. (2023) Scientific Data paper introduced the modern
high-resolution dataset. The GloH2O distribution page now labels the
latest downloadable package as V3.

Therefore:
- We cite Beck et al. (2023).
- We record the exact downloaded archive/version separately.
- We do NOT assume "paper version" and "download package version" are
  identical labels.
- The exact GeoTIFF filename and archive SHA256 are frozen in 09B3B.

This step DOES NOT download data and DOES NOT assign climate classes.
"""

from __future__ import annotations

import importlib.util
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

QA09B2E = (
    P3 / "qa"
    / "step09B2E_coast_distance_scientific_qa.json"
)

OUT_DIR = P3 / "covariates" / "koppen_geiger"
RAW_DIR = OUT_DIR / "raw"
INTERIM_DIR = OUT_DIR / "interim"
QA_DIR = P3 / "qa"

SOURCE_META_OUT = OUT_DIR / "koppen_geiger_source_preflight.json"
CITY_SCOPE_OUT = INTERIM_DIR / "koppen_geiger_city_scope.csv"
QA_OUT = QA_DIR / "step09B3A_koppen_geiger_source_preflight_qa.json"

EXPECTED_CITIES = 1100

SOURCE = {
    "dataset_name": "High-resolution Köppen-Geiger climate classification maps",
    "scientific_reference": (
        "Beck, H.E., McVicar, T.R., Vergopolan, N., Berg, A., Lutsko, N.J., "
        "Dufour, A., Zeng, Z., Jiang, X., van Dijk, A.I.J.M., Miralles, D.G. "
        "(2023). High-resolution (1 km) Köppen-Geiger maps for 1901-2099 "
        "based on constrained CMIP6 projections. Scientific Data 10, 724."
    ),
    "doi": "10.1038/s41597-023-02549-6",
    "distribution_site": "https://www.gloh2o.org/koppen/",
    "distribution_current_label": "V3",
    "historical_period_selected": "1991-2020",
    "preferred_resolution": "0.01 degree (~1 km)",
    "data_type": "categorical raster GeoTIFF",
    "license": "CC BY 4.0",
    "sampling_rule": "sample raster class at frozen city reference coordinate",
    "confidence_policy": (
        "If a matching confidence raster is distributed for 1991-2020, "
        "retain the confidence value as a separate QA/context field."
    ),
}

PACKAGES = [
    "requests",
    "rasterio",
    "numpy",
    "pandas",
]


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B3A — KÖPPEN-GEIGER SOURCE / VERSION PREFLIGHT")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (QA09B2E, "coast-distance scientific QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q2e = json.loads(
        QA09B2E.read_text(encoding="utf-8")
    )

    if q2e.get("status") != "PASS":
        raise RuntimeError(
            "09B2E must PASS before 09B3A."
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

    cities.to_csv(
        CITY_SCOPE_OUT,
        index=False,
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

    print("\nB. FROZEN SCIENTIFIC SOURCE")
    print("-" * 100)

    for k, v in SOURCE.items():
        print(f"{k:30s}: {v}")

    package_status = {
        p: importlib.util.find_spec(p) is not None
        for p in PACKAGES
    }

    print("\nC. LOCAL RASTER ENVIRONMENT")
    print("-" * 100)

    for p, ok in package_status.items():
        print(
            f"{p:12s}: "
            f"{'AVAILABLE' if ok else 'NOT INSTALLED'}"
        )

    core_ready = all(
        package_status.values()
    )

    print("\nD. SAMPLING / INTERPRETATION RULES")
    print("-" * 100)

    rules = [
        "Use historical 1991-2020 classification only.",
        "Prefer the 0.01-degree (~1 km) raster.",
        "Sample at the existing frozen city coordinate; never geocode again.",
        "Köppen-Geiger class remains categorical.",
        "Do not encode subclasses as ordinal numeric severity.",
        "Retain both numeric raster code and decoded class symbol where possible.",
        "Retain class confidence if a matching confidence raster is available.",
        "Do not infer class from country, latitude, elevation or city name.",
        "Do not use future SSP maps in the present historical mechanism analysis.",
        "Record exact archive SHA256 and raster filename in 09B3B.",
    ]

    for r in rules:
        print(" -", r)

    next_steps = {
        "09B3B": {
            "goal": (
                "Download the current official GloH2O Köppen-Geiger archive, "
                "hash it, inspect archive structure, locate the exact "
                "1991-2020 0.01-degree raster and legend, and validate CRS/nodata."
            ),
            "no_city_sampling_yet": True,
        },
        "09B3C": {
            "goal": (
                "Sample the validated historical Köppen-Geiger raster at all "
                "1,100 frozen city coordinates and decode climate classes."
            ),
            "expected_rows": EXPECTED_CITIES,
        },
        "09B3D": {
            "goal": (
                "Scientific QA: class frequencies, geographic plausibility, "
                "NIGHT/DAY class composition and overlap with elevation/coast distance."
            ),
        },
    }

    record = {
        "release": "Europe Release 2",
        "step": "09B3A",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "source": SOURCE,
        "package_status": {
            k: bool(v)
            for k, v in package_status.items()
        },
        "core_environment_ready": bool(core_ready),
        "rules": rules,
        "next_steps": next_steps,
        "version_guardrail": (
            "The current GloH2O download package label (V3) is recorded "
            "separately from the Beck et al. (2023) publication citation. "
            "The exact acquired archive becomes authoritative only after 09B3B."
        ),
    }

    SOURCE_META_OUT.write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )

    qa = {
        "09B2E_pass":
            q2e.get("status") == "PASS",

        "city_rows_1100":
            len(cities) == EXPECTED_CITIES,

        "city_ids_unique":
            cities["city_id"].is_unique,

        "coordinates_complete":
            (
                cities["scope_latitude"].notna().all()
                and cities["scope_longitude"].notna().all()
            ),

        "historical_period_1991_2020":
            SOURCE["historical_period_selected"] == "1991-2020",

        "preferred_resolution_001_degree":
            SOURCE["preferred_resolution"].startswith("0.01"),

        "categorical_sampling_rule_frozen":
            True,

        "future_maps_excluded":
            True,

        "version_label_separated_from_citation":
            True,

        "source_metadata_written":
            SOURCE_META_OUT.exists(),

        "city_scope_written":
            CITY_SCOPE_OUT.exists(),

        "no_download_performed":
            True,

        "no_climate_class_assigned":
            True,

        "no_city_coordinates_changed":
            True,

        "no_model_fitted":
            True,
    }

    qa = {k: bool(v) for k, v in qa.items()}

    failed = [
        k for k, v in qa.items()
        if not v
    ]

    if failed:
        raise RuntimeError(
            "STEP 09B3A QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B3A",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "source_preflight":
                        str(SOURCE_META_OUT.relative_to(ROOT)),
                    "city_scope":
                        str(CITY_SCOPE_OUT.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nE. ACQUISITION READINESS")
    print("-" * 100)

    print(
        "Raster environment:",
        "READY"
        if core_ready
        else "MISSING REQUIRED PACKAGE(S)"
    )

    print("\nQA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    print("\nOUTPUTS")
    print("-" * 100)

    print(SOURCE_META_OUT)
    print(CITY_SCOPE_OUT)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B3A COMPLETE — KÖPPEN-GEIGER SOURCE PREFLIGHT")
    print("=" * 100)


if __name__ == "__main__":
    main()
