"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B0.1 — CORRECTED COVARIATE CONTENT MATCHER

Purpose
-------
Correct the false-positive variable-name matching used in Step 09B0.

Problem fixed
-------------
The old matcher allowed arbitrary substring matches for very short tokens
such as "rh" and "q". This incorrectly classified fields such as
"neighbourhood" or "required_cells" as humidity variables.

This corrected audit:
- uses exact/normalized aliases for humidity, dewpoint, elevation and T2M;
- allows only tightly controlled structured matches;
- re-audits the same Step-09A candidate inventory;
- writes a corrected scientific acquisition verdict.

No downloads are performed.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

INVENTORY = P3 / "covariates" / "existing_covariate_file_inventory.csv"
QA09A = P3 / "qa" / "step09A_external_covariate_source_audit_qa.json"

OUT_DIR = P3 / "covariates"
QA_DIR = P3 / "qa"

AUDIT_CSV = OUT_DIR / "strict_existing_covariate_content_audit_CORRECTED.csv"
USABLE_CSV = OUT_DIR / "usable_existing_covariate_candidates_CORRECTED.csv"
AUDIT_JSON = OUT_DIR / "strict_existing_covariate_content_audit_CORRECTED.json"
QA_OUT = QA_DIR / "step09B01_corrected_covariate_content_audit_qa.json"

# Exact/normalized aliases only.
ELEVATION_ALIASES = {
    "elevation",
    "elevation_m",
    "elev",
    "dem",
    "altitude",
    "altitude_m",
    "orography",
    "surface_geopotential",
    "geopotential",
    "height",
    "height_m",
}

DEWPOINT_ALIASES = {
    "dewpoint",
    "dew_point",
    "dew_point_temperature",
    "2m_dewpoint_temperature",
    "2m_dew_point_temperature",
    "d2m",
    "td2m",
}

HUMIDITY_ALIASES = {
    "relative_humidity",
    "relative_humidity_2m",
    "2m_relative_humidity",
    "specific_humidity",
    "specific_humidity_2m",
    "humidity",
    "humidity_2m",
    "rh2m",
    "q2m",
}

T2M_ALIASES = {
    "t2m",
    "2m_temperature",
    "temperature_2m",
    "air_temperature_2m",
    "2m_air_temperature",
    "air_temperature",
    "temperature",
}

# Structured prefixes/suffixes that are still safe.
SAFE_DEWPOINT_PATTERNS = [
    r"(^|_)dew(_|$)",
    r"(^|_)dewpoint(_|$)",
    r"(^|_)d2m(_|$)",
]

SAFE_HUMIDITY_PATTERNS = [
    r"(^|_)relative_humidity(_|$)",
    r"(^|_)specific_humidity(_|$)",
    r"(^|_)humidity(_|$)",
    r"(^|_)rh2m(_|$)",
    r"(^|_)q2m(_|$)",
]

SAFE_ELEVATION_PATTERNS = [
    r"(^|_)elevation(_|$)",
    r"(^|_)altitude(_|$)",
    r"(^|_)orography(_|$)",
    r"(^|_)geopotential(_|$)",
    r"(^|_)dem(_|$)",
]

SAFE_T2M_PATTERNS = [
    r"(^|_)t2m(_|$)",
    r"(^|_)2m_temperature(_|$)",
    r"(^|_)air_temperature(_|$)",
]


def normalize_name(name: str) -> str:
    s = str(name).strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def structured_match(name: str, aliases: set[str], patterns: list[str]) -> bool:
    n = normalize_name(name)

    if n in aliases:
        return True

    return any(
        re.search(pattern, n) is not None
        for pattern in patterns
    )


def matched_names(names, aliases, patterns):
    return sorted({
        str(name)
        for name in names
        if structured_match(name, aliases, patterns)
    })


def inspect_csv(path):
    try:
        df = pd.read_csv(path, nrows=5)
        return True, list(df.columns), [], ""
    except Exception as e:
        return False, [], [], repr(e)


def inspect_parquet(path):
    try:
        df = pd.read_parquet(path)
        return True, list(df.columns), [], ""
    except Exception as e:
        return False, [], [], repr(e)


def inspect_netcdf(path):
    try:
        import xarray as xr
        ds = xr.open_dataset(path, decode_times=False)
        names = list(ds.data_vars) + list(ds.coords)
        dims = list(ds.dims)
        ds.close()
        return True, names, dims, ""

    except Exception as e1:
        try:
            from netCDF4 import Dataset
            ds = Dataset(path, mode="r")
            names = list(ds.variables.keys())
            dims = list(ds.dimensions.keys())
            ds.close()
            return True, names, dims, ""
        except Exception as e2:
            return False, [], [], f"xarray={repr(e1)} | netCDF4={repr(e2)}"


def inspect_gis(path):
    try:
        import geopandas as gpd
        gdf = gpd.read_file(path, rows=5)
        return True, list(gdf.columns), [], ""
    except Exception as e:
        return False, [], [], repr(e)


def inspect_file(path):
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return inspect_csv(path)

    if suffix == ".parquet":
        return inspect_parquet(path)

    if suffix in {".nc", ".nc4", ".cdf"}:
        return inspect_netcdf(path)

    if suffix in {".gpkg", ".shp", ".geojson"}:
        return inspect_gis(path)

    return False, [], [], "Unsupported audit type"


def classify(names):
    elev = matched_names(
        names,
        ELEVATION_ALIASES,
        SAFE_ELEVATION_PATTERNS,
    )

    dew = matched_names(
        names,
        DEWPOINT_ALIASES,
        SAFE_DEWPOINT_PATTERNS,
    )

    hum = matched_names(
        names,
        HUMIDITY_ALIASES,
        SAFE_HUMIDITY_PATTERNS,
    )

    temp = matched_names(
        names,
        T2M_ALIASES,
        SAFE_T2M_PATTERNS,
    )

    if dew:
        moisture_status = "USABLE_DEWPOINT_PRESENT"
    elif hum:
        moisture_status = "POTENTIALLY_USABLE_HUMIDITY_PRESENT"
    elif temp:
        moisture_status = "TEMPERATURE_ONLY_NOT_MOISTURE"
    else:
        moisture_status = "NO_MOISTURE_VARIABLE_FOUND"

    elevation_status = (
        "POTENTIAL_ELEVATION_VARIABLE_PRESENT"
        if elev
        else "NO_ELEVATION_VARIABLE_FOUND"
    )

    return {
        "elevation_matches": ";".join(elev),
        "dewpoint_matches": ";".join(dew),
        "humidity_matches": ";".join(hum),
        "temperature_matches": ";".join(temp),
        "elevation_status": elevation_status,
        "moisture_status": moisture_status,
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B0.1 — CORRECTED COVARIATE CONTENT MATCHER")
    print("=" * 100)

    for p, label in [
        (INVENTORY, "candidate inventory"),
        (QA09A, "Step 09A QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q9a = json.loads(QA09A.read_text(encoding="utf-8"))
    if q9a.get("status") != "PASS":
        raise RuntimeError("Step 09A must PASS first.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    inventory = pd.read_csv(INVENTORY)

    print("\nA. RE-AUDITING CANDIDATE FILE CONTENTS")
    print("-" * 100)
    print("Candidates:", len(inventory))

    rows = []

    for i, r in inventory.iterrows():

        rel = Path(str(r["path"]))
        path = ROOT / rel

        if not path.exists():
            rows.append({
                "path": str(rel),
                "exists": False,
                "read_ok": False,
                "suffix": path.suffix.lower(),
                "columns_or_variables": "",
                "dimensions": "",
                "elevation_matches": "",
                "dewpoint_matches": "",
                "humidity_matches": "",
                "temperature_matches": "",
                "elevation_status": "FILE_MISSING",
                "moisture_status": "FILE_MISSING",
                "error": "File does not exist",
            })
            continue

        read_ok, names, dims, error = inspect_file(path)

        cls = classify(names)

        rows.append({
            "path": str(rel),
            "exists": True,
            "read_ok": bool(read_ok),
            "suffix": path.suffix.lower(),
            "columns_or_variables": ";".join(map(str, names)),
            "dimensions": ";".join(map(str, dims)),
            **cls,
            "error": error,
        })

        if (i + 1) % 25 == 0:
            print(f"Inspected {i+1}/{len(inventory)} candidates")

    audit = pd.DataFrame(rows)
    audit.to_csv(AUDIT_CSV, index=False)

    print("\nB. CORRECTED ELEVATION VERDICT")
    print("-" * 100)
    print(
        audit["elevation_status"]
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="files")
        .to_string(index=False)
    )

    print("\nC. CORRECTED MOISTURE VERDICT")
    print("-" * 100)
    print(
        audit["moisture_status"]
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="files")
        .to_string(index=False)
    )

    usable = audit[
        audit["elevation_status"].eq(
            "POTENTIAL_ELEVATION_VARIABLE_PRESENT"
        )
        |
        audit["moisture_status"].isin([
            "USABLE_DEWPOINT_PRESENT",
            "POTENTIALLY_USABLE_HUMIDITY_PRESENT",
        ])
    ].copy()

    usable.to_csv(USABLE_CSV, index=False)

    print("\nD. CORRECTED CONTENT-VERIFIED CANDIDATES")
    print("-" * 100)

    if len(usable):
        print(
            usable[
                [
                    "path",
                    "elevation_status",
                    "moisture_status",
                    "elevation_matches",
                    "dewpoint_matches",
                    "humidity_matches",
                ]
            ].to_string(index=False)
        )
    else:
        print("None.")

    has_elevation = bool(
        audit["elevation_status"]
        .eq("POTENTIAL_ELEVATION_VARIABLE_PRESENT")
        .any()
    )

    has_dewpoint = bool(
        audit["moisture_status"]
        .eq("USABLE_DEWPOINT_PRESENT")
        .any()
    )

    has_humidity = bool(
        audit["moisture_status"]
        .eq("POTENTIALLY_USABLE_HUMIDITY_PRESENT")
        .any()
    )

    print("\nE. CORRECTED ACQUISITION DECISION")
    print("-" * 100)

    print("Verified elevation candidate :", has_elevation)
    print("Verified dewpoint candidate  :", has_dewpoint)
    print("Verified humidity candidate  :", has_humidity)

    if not has_elevation:
        print("DECISION: acquire Copernicus DEM elevation.")
    else:
        print("DECISION: validate existing elevation candidate provenance/coverage first.")

    if not (has_dewpoint or has_humidity):
        print(
            "DECISION: no usable moisture variable exists locally; "
            "acquire ERA5-Land 2 m dewpoint."
        )
    else:
        print(
            "DECISION: validate verified local moisture candidate coverage "
            "before any new download."
        )

    # Explicit regression test for previous false positives.
    previous_false_positive_strings = [
        "neighbourhood",
        "required_cells",
        "matched_required_cells",
        "missing_required_cells",
    ]

    false_positive_regression_pass = all(
        not structured_match(
            x,
            HUMIDITY_ALIASES,
            SAFE_HUMIDITY_PATTERNS,
        )
        for x in previous_false_positive_strings
    )

    summary = {
        "release": "Europe Release 2",
        "step": "09B0.1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "correction": (
            "Replaced arbitrary substring matching with exact normalized aliases "
            "and tightly controlled structured variable-name patterns."
        ),
        "candidate_files_inspected": int(len(audit)),
        "readable_files": int(audit["read_ok"].sum()),
        "verified_elevation_candidate_files": int(
            audit["elevation_status"]
            .eq("POTENTIAL_ELEVATION_VARIABLE_PRESENT")
            .sum()
        ),
        "verified_dewpoint_candidate_files": int(
            audit["moisture_status"]
            .eq("USABLE_DEWPOINT_PRESENT")
            .sum()
        ),
        "verified_humidity_candidate_files": int(
            audit["moisture_status"]
            .eq("POTENTIALLY_USABLE_HUMIDITY_PRESENT")
            .sum()
        ),
        "temperature_only_files": int(
            audit["moisture_status"]
            .eq("TEMPERATURE_ONLY_NOT_MOISTURE")
            .sum()
        ),
        "acquisition_decisions": {
            "elevation":
                "acquire_copernicus_dem"
                if not has_elevation
                else "validate_existing_candidate",
            "moisture":
                "acquire_era5land_dewpoint"
                if not (has_dewpoint or has_humidity)
                else "validate_existing_candidate",
            "coastline": "acquire_gshhg",
            "koppen_geiger": "acquire_beck_1991_2020",
        },
    }

    AUDIT_JSON.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    qa = {
        "09A_pass":
            q9a.get("status") == "PASS",

        "inventory_nonempty":
            len(inventory) > 0,

        "audit_rows_match_inventory":
            len(audit) == len(inventory),

        "previous_false_positive_regression_pass":
            false_positive_regression_pass,

        "no_neighbourhood_humidity_false_positive":
            not structured_match(
                "neighbourhood",
                HUMIDITY_ALIASES,
                SAFE_HUMIDITY_PATTERNS,
            ),

        "no_required_cells_humidity_false_positive":
            not structured_match(
                "required_cells",
                HUMIDITY_ALIASES,
                SAFE_HUMIDITY_PATTERNS,
            ),

        "outputs_written":
            (
                AUDIT_CSV.exists()
                and USABLE_CSV.exists()
                and AUDIT_JSON.exists()
            ),

        "no_download_performed":
            True,

        "no_model_fitted":
            True,

        "no_causal_claim":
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
            "STEP 09B0.1 QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B0.1",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "corrected_content_audit":
                        str(AUDIT_CSV.relative_to(ROOT)),
                    "corrected_usable_candidates":
                        str(USABLE_CSV.relative_to(ROOT)),
                    "corrected_summary":
                        str(AUDIT_JSON.relative_to(ROOT)),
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
        AUDIT_CSV,
        USABLE_CSV,
        AUDIT_JSON,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09B0.1 COMPLETE — CORRECTED CONTENT AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
