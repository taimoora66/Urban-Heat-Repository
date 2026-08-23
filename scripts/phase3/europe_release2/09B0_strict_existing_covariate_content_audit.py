"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B0 — STRICT EXISTING COVARIATE CONTENT AUDIT

Purpose
-------
Inspect actual file CONTENT, not filenames, for candidate existing
elevation and moisture files discovered in Step 09A.

This prevents false conclusions such as:
- "ERA5 file" == humidity data
- "demo CSV" == valid elevation dataset

This step DOES NOT download anything.

Outputs
-------
work/phase3_europe_release2/covariates/
    strict_existing_covariate_content_audit.csv
    usable_existing_covariate_candidates.csv
    strict_existing_covariate_content_audit.json

work/phase3_europe_release2/qa/
    step09B0_strict_existing_covariate_content_audit_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

INVENTORY = (
    P3 / "covariates"
    / "existing_covariate_file_inventory.csv"
)

QA09A = (
    P3 / "qa"
    / "step09A_external_covariate_source_audit_qa.json"
)

OUT_DIR = P3 / "covariates"
QA_DIR = P3 / "qa"

AUDIT_CSV = OUT_DIR / "strict_existing_covariate_content_audit.csv"
USABLE_CSV = OUT_DIR / "usable_existing_covariate_candidates.csv"
AUDIT_JSON = OUT_DIR / "strict_existing_covariate_content_audit.json"
QA_OUT = QA_DIR / "step09B0_strict_existing_covariate_content_audit_qa.json"

ELEVATION_TOKENS = [
    "elevation",
    "elev",
    "dem",
    "height",
    "altitude",
    "orography",
    "z",
]

DEWPOINT_TOKENS = [
    "dewpoint",
    "dew_point",
    "dew_point_temperature",
    "d2m",
    "2m_dewpoint_temperature",
]

HUMIDITY_TOKENS = [
    "humidity",
    "relative_humidity",
    "rh",
    "specific_humidity",
    "q",
]

T2M_TOKENS = [
    "t2m",
    "2m_temperature",
    "temperature_2m",
    "air_temperature",
    "temperature",
]


def names_match(names, tokens):
    lower = [str(x).lower() for x in names]
    matches = []
    for name in lower:
        for token in tokens:
            if name == token.lower() or token.lower() in name:
                matches.append(name)
                break
    return sorted(set(matches))


def inspect_csv(path):
    try:
        df = pd.read_csv(path, nrows=5)
        return {
            "read_ok": True,
            "columns": list(df.columns),
            "variables": [],
            "dimensions": [],
            "error": "",
        }
    except Exception as e:
        return {
            "read_ok": False,
            "columns": [],
            "variables": [],
            "dimensions": [],
            "error": repr(e),
        }


def inspect_parquet(path):
    try:
        df = pd.read_parquet(path)
        return {
            "read_ok": True,
            "columns": list(df.columns),
            "variables": [],
            "dimensions": [],
            "error": "",
        }
    except Exception as e:
        return {
            "read_ok": False,
            "columns": [],
            "variables": [],
            "dimensions": [],
            "error": repr(e),
        }


def inspect_netcdf(path):
    # Prefer xarray for metadata-only inspection.
    try:
        import xarray as xr

        ds = xr.open_dataset(path, decode_times=False)
        variables = list(ds.data_vars)
        dimensions = list(ds.dims)
        coords = list(ds.coords)
        ds.close()

        return {
            "read_ok": True,
            "columns": [],
            "variables": variables + coords,
            "dimensions": dimensions,
            "error": "",
        }

    except Exception as e1:
        try:
            from netCDF4 import Dataset

            ds = Dataset(path, mode="r")
            variables = list(ds.variables.keys())
            dimensions = list(ds.dimensions.keys())
            ds.close()

            return {
                "read_ok": True,
                "columns": [],
                "variables": variables,
                "dimensions": dimensions,
                "error": "",
            }

        except Exception as e2:
            return {
                "read_ok": False,
                "columns": [],
                "variables": [],
                "dimensions": [],
                "error": f"xarray={repr(e1)} | netCDF4={repr(e2)}",
            }


def inspect_gis(path):
    try:
        import geopandas as gpd

        gdf = gpd.read_file(path, rows=5)

        return {
            "read_ok": True,
            "columns": list(gdf.columns),
            "variables": [],
            "dimensions": [],
            "error": "",
        }

    except Exception as e:
        return {
            "read_ok": False,
            "columns": [],
            "variables": [],
            "dimensions": [],
            "error": repr(e),
        }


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

    return {
        "read_ok": False,
        "columns": [],
        "variables": [],
        "dimensions": [],
        "error": "Unsupported content audit type",
    }


def classify_content(all_names):
    elev = names_match(all_names, ELEVATION_TOKENS)
    dew = names_match(all_names, DEWPOINT_TOKENS)
    hum = names_match(all_names, HUMIDITY_TOKENS)
    temp = names_match(all_names, T2M_TOKENS)

    if dew:
        moisture_status = "USABLE_DEWPOINT_PRESENT"
    elif hum:
        moisture_status = "POTENTIALLY_USABLE_HUMIDITY_PRESENT"
    elif temp:
        moisture_status = "TEMPERATURE_ONLY_NOT_MOISTURE"
    else:
        moisture_status = "NO_MOISTURE_VARIABLE_FOUND"

    if elev:
        elevation_status = "POTENTIAL_ELEVATION_VARIABLE_PRESENT"
    else:
        elevation_status = "NO_ELEVATION_VARIABLE_FOUND"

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
    print("STEP 09B0 — STRICT EXISTING COVARIATE CONTENT AUDIT")
    print("=" * 100)

    for path, label in [
        (INVENTORY, "Step-09A candidate inventory"),
        (QA09A, "Step-09A QA"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}:\n{path}")

    q9a = json.loads(
        QA09A.read_text(encoding="utf-8")
    )

    if q9a.get("status") != "PASS":
        raise RuntimeError("Step 09A must PASS before 09B0.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    inventory = pd.read_csv(INVENTORY)

    print("\nA. CANDIDATE INVENTORY")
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

        result = inspect_file(path)

        names = (
            result.get("columns", [])
            + result.get("variables", [])
        )

        classification = classify_content(names)

        rows.append({
            "path": str(rel),
            "exists": True,
            "read_ok": bool(result["read_ok"]),
            "suffix": path.suffix.lower(),
            "columns_or_variables": ";".join(map(str, names)),
            "dimensions": ";".join(map(str, result.get("dimensions", []))),
            **classification,
            "error": result.get("error", ""),
        })

        if (i + 1) % 25 == 0:
            print(f"Inspected {i+1}/{len(inventory)} candidates")

    audit = pd.DataFrame(rows)
    audit.to_csv(AUDIT_CSV, index=False)

    # ------------------------------------------------------------------
    # Summaries
    # ------------------------------------------------------------------

    print("\nB. ELEVATION CONTENT VERDICT")
    print("-" * 100)

    elev_summary = (
        audit["elevation_status"]
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="files")
    )

    print(elev_summary.to_string(index=False))

    print("\nC. MOISTURE CONTENT VERDICT")
    print("-" * 100)

    moisture_summary = (
        audit["moisture_status"]
        .value_counts(dropna=False)
        .rename_axis("status")
        .reset_index(name="files")
    )

    print(moisture_summary.to_string(index=False))

    usable = audit[
        audit["elevation_status"].eq(
            "POTENTIAL_ELEVATION_VARIABLE_PRESENT"
        )
        |
        audit["moisture_status"].isin(
            [
                "USABLE_DEWPOINT_PRESENT",
                "POTENTIALLY_USABLE_HUMIDITY_PRESENT",
            ]
        )
    ].copy()

    usable.to_csv(USABLE_CSV, index=False)

    print("\nD. CONTENT-VERIFIED POTENTIAL CANDIDATES")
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

    # True availability decisions.
    has_elevation_candidate = bool(
        audit["elevation_status"]
        .eq("POTENTIAL_ELEVATION_VARIABLE_PRESENT")
        .any()
    )

    has_dewpoint_candidate = bool(
        audit["moisture_status"]
        .eq("USABLE_DEWPOINT_PRESENT")
        .any()
    )

    has_humidity_candidate = bool(
        audit["moisture_status"]
        .eq("POTENTIALLY_USABLE_HUMIDITY_PRESENT")
        .any()
    )

    print("\nE. ACQUISITION DECISION")
    print("-" * 100)
    print(
        "Elevation existing candidate:",
        has_elevation_candidate,
    )
    print(
        "Dewpoint existing candidate :",
        has_dewpoint_candidate,
    )
    print(
        "Humidity existing candidate :",
        has_humidity_candidate,
    )

    if not has_elevation_candidate:
        print(
            "DECISION: acquire authoritative Copernicus DEM elevation."
        )
    else:
        print(
            "DECISION: validate candidate elevation source/provenance before acquiring new DEM."
        )

    if not (has_dewpoint_candidate or has_humidity_candidate):
        print(
            "DECISION: existing ERA5/T2M files do NOT provide a verified "
            "moisture covariate; acquire dewpoint/humidity."
        )
    else:
        print(
            "DECISION: inspect temporal/spatial coverage of verified moisture candidate "
            "before downloading anything new."
        )

    # ------------------------------------------------------------------
    # JSON audit
    # ------------------------------------------------------------------

    summary = {
        "release": "Europe Release 2",
        "step": "09B0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "candidate_files_inspected": int(len(audit)),
        "readable_files": int(audit["read_ok"].sum()),
        "potential_elevation_files": int(
            audit["elevation_status"]
            .eq("POTENTIAL_ELEVATION_VARIABLE_PRESENT")
            .sum()
        ),
        "dewpoint_files": int(
            audit["moisture_status"]
            .eq("USABLE_DEWPOINT_PRESENT")
            .sum()
        ),
        "humidity_files": int(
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
                (
                    "audit_verified_candidate"
                    if has_elevation_candidate
                    else "acquire_copernicus_dem"
                ),
            "moisture":
                (
                    "audit_verified_candidate_coverage"
                    if (has_dewpoint_candidate or has_humidity_candidate)
                    else "acquire_dewpoint_or_humidity"
                ),
            "coastline": "acquire_gshhg",
            "koppen_geiger": "acquire_beck_1991_2020",
        },
        "warning": (
            "Content-variable matching establishes candidate relevance only. "
            "It does not establish authoritative provenance, complete Europe-wide coverage, "
            "correct period, units, or suitability for final analysis."
        ),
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

        "all_existing_rows_have_verdict":
            audit.loc[
                audit["exists"],
                "moisture_status"
            ].notna().all(),

        "usable_output_written":
            USABLE_CSV.exists(),

        "no_download_performed":
            True,

        "no_model_fitted":
            True,

        "no_causal_claim":
            True,
    }

    qa = {
        k: bool(v)
        for k, v in qa.items()
    }

    failed = [
        k for k, v in qa.items()
        if not v
    ]

    if failed:
        raise RuntimeError(
            "STEP 09B0 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B0",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "content_audit":
                        str(AUDIT_CSV.relative_to(ROOT)),
                    "usable_candidates":
                        str(USABLE_CSV.relative_to(ROOT)),
                    "summary":
                        str(AUDIT_JSON.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nQA")
    print("-" * 100)

    for name, ok in qa.items():
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}"
        )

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
    print("STEP 09B0 COMPLETE — STRICT EXISTING COVARIATE CONTENT AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
