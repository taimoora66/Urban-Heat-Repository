"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B3C2 — FINALIZE KÖPPEN-GEIGER CITY LAND-CLIMATE CLASSES

Publication-facing terminology:
- "study cities"
- "city reference locations"
- "city land-climate assignment"

The word "frozen" is retained only where needed internally for QA provenance,
not as scientific terminology in outputs intended for interpretation.

Method
------
1. Re-sample all 1,100 study-city reference locations from the validated
   1991-2020 Köppen-Geiger 0.01° raster.
2. Direct valid land cells retain their directly sampled class.
3. Raster nodata cases are finalized ONLY from the previously audited
   09B3C1 city-land candidate, and only when:
      - the direct city reference cell is nodata,
      - a nearby valid land cell was identified,
      - nearest valid class equals the locally stable modal class,
      - local support >= 0.70,
      - the 09B3C1 audit itself passed.
4. Preserve assignment provenance and distance.
5. Never alter the study-city reference coordinates.
6. Keep Köppen-Geiger categorical.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = P3 / "analysis" / "two_regime_audit" / "two_regime_city_profiles.parquet"

KG_DIR = P3 / "covariates" / "koppen_geiger"
RASTER = KG_DIR / "historical_1991_2020_0p01" / "koppen_geiger_0p01.tif"
LEGEND = KG_DIR / "historical_1991_2020_0p01" / "legend.txt"

AUDIT = KG_DIR / "qa" / "koppen_geiger_nodata_boundary_audit.parquet"
QA_C1 = P3 / "qa" / "step09B3C1_koppen_nodata_boundary_audit_qa.json"

OUT_PARQUET = KG_DIR / "city_koppen_geiger.parquet"
OUT_CSV = KG_DIR / "city_koppen_geiger.csv"

QA_SUB = KG_DIR / "qa"
CLASS_FREQ = QA_SUB / "koppen_geiger_final_class_frequency.csv"
METHOD_SUMMARY = QA_SUB / "koppen_geiger_assignment_method_summary.csv"
PROFILE_SUMMARY = QA_SUB / "koppen_geiger_by_disagreement_profile.csv"
BOUNDARY_FINAL = QA_SUB / "koppen_geiger_audited_city_land_assignments.csv"
SUMMARY_JSON = QA_SUB / "koppen_geiger_finalization_summary.json"
QA_OUT = P3 / "qa" / "step09B3C2_koppen_city_land_finalization_qa.json"

EXPECTED_CITIES = 1100
MIN_LOCAL_SUPPORT = 0.70


def parse_legend(path: Path) -> pd.DataFrame:
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = re.compile(
        r"^\s*(\d+)\s*:\s*([A-Za-z]+)\s+(.+?)\s*\[(\d+)\s+(\d+)\s+(\d+)\]\s*$"
    )
    rows = []
    for line in text.splitlines():
        m = pattern.match(line)
        if m:
            symbol = m.group(2).strip()
            rows.append({
                "koppen_code": int(m.group(1)),
                "koppen_class": symbol,
                "koppen_description": m.group(3).strip(),
                "koppen_family": symbol[0],
            })
    df = pd.DataFrame(rows)
    if df.empty or not df["koppen_code"].is_unique:
        raise RuntimeError("Köppen-Geiger legend parsing failed.")
    return df


def main():
    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B3C2 — FINALIZE KÖPPEN-GEIGER CITY LAND-CLIMATE CLASSES")
    print("=" * 100)

    for p in [PROFILE, RASTER, LEGEND, AUDIT, QA_C1]:
        if not p.exists():
            raise FileNotFoundError(str(p))

    qac1 = json.loads(QA_C1.read_text(encoding="utf-8"))
    if qac1.get("status") != "PASS":
        raise RuntimeError("09B3C1 must PASS before finalization.")

    cities = (
        pd.read_parquet(PROFILE)[[
            "city_id", "city_name", "country", "un_m49_subregion",
            "population_2025", "scope_latitude", "scope_longitude", "regime"
        ]]
        .drop_duplicates("city_id")
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    if len(cities) != EXPECTED_CITIES or not cities["city_id"].is_unique:
        raise RuntimeError("Study-city scope integrity failure.")

    legend = parse_legend(LEGEND)
    audit = pd.read_parquet(AUDIT).copy()

    # Normalize IDs for safe merge.
    cities["_join_id"] = cities["city_id"].astype(str)
    audit["_join_id"] = audit["city_id"].astype(str)

    print("\nA. DIRECT RASTER SAMPLING")
    print("-" * 100)

    coords = list(zip(
        cities["scope_longitude"].astype(float),
        cities["scope_latitude"].astype(float)
    ))

    with rasterio.open(RASTER) as src:
        nodata = src.nodata
        values = [float(x[0]) for x in src.sample(coords, indexes=1)]

    direct_codes = []
    direct_nodata = []

    for value in values:
        is_nd = (
            (not np.isfinite(value))
            or (nodata is not None and value == nodata)
            or value <= 0
        )
        direct_nodata.append(bool(is_nd))
        direct_codes.append(np.nan if is_nd else int(value))

    cities["direct_koppen_code"] = direct_codes
    cities["reference_location_was_nodata"] = direct_nodata

    print("Study cities       :", len(cities))
    print("Direct land cells  :", int((~cities["reference_location_was_nodata"]).sum()))
    print("Nodata references  :", int(cities["reference_location_was_nodata"].sum()))
    print("Audited cases      :", len(audit))

    # Validate audit before using it.
    audit["audit_eligible"] = (
        audit["direct_is_nodata"].astype(bool)
        & audit["nearest_valid_code"].notna()
        & audit["nearest_valid_class"].notna()
        & audit["stable_mode_code"].notna()
        & audit["nearest_matches_stable_mode"].astype(bool)
        & audit["stable_mode_share"].ge(MIN_LOCAL_SUPPORT)
    )

    print("\nB. AUDITED CITY-LAND ASSIGNMENT ELIGIBILITY")
    print("-" * 100)
    print("Eligible audited cases :", int(audit["audit_eligible"].sum()))
    print("Ineligible audited cases:", int((~audit["audit_eligible"]).sum()))

    if not audit["audit_eligible"].all():
        print(
            audit.loc[~audit["audit_eligible"], [
                "city_name", "country", "nearest_valid_distance_km",
                "nearest_valid_class", "stable_mode_class",
                "stable_mode_share", "review_class"
            ]].to_string(index=False)
        )
        raise RuntimeError("At least one audited nodata case is not eligible for finalization.")

    merged = cities.merge(
        audit[[
            "_join_id",
            "nearest_valid_distance_km",
            "nearest_valid_code",
            "nearest_valid_class",
            "stable_mode_code",
            "stable_mode_class",
            "stable_mode_share",
            "nearest_matches_stable_mode",
            "review_class",
            "audit_eligible",
        ]],
        on="_join_id",
        how="left",
        validate="one_to_one",
    )

    nodata_ids = set(
        merged.loc[merged["reference_location_was_nodata"], "_join_id"]
    )
    audit_ids = set(audit["_join_id"])

    if nodata_ids != audit_ids:
        missing = sorted(nodata_ids - audit_ids)
        extra = sorted(audit_ids - nodata_ids)
        raise RuntimeError(
            f"Direct nodata set and audited set differ.\nMissing audits: {missing}\nUnexpected audits: {extra}"
        )

    # Final code:
    # direct land sample for ordinary cases;
    # audited city-land class for direct nodata cases.
    merged["koppen_code"] = merged["direct_koppen_code"]

    nd = merged["reference_location_was_nodata"]

    merged.loc[nd, "koppen_code"] = merged.loc[nd, "nearest_valid_code"]

    merged["koppen_code"] = merged["koppen_code"].astype("Int64")

    merged["koppen_assignment_method"] = np.where(
        nd,
        "AUDITED_CITY_LAND_CELL",
        "DIRECT_CITY_LAND_CELL",
    )

    merged["city_land_cell_distance_km"] = np.where(
        nd,
        merged["nearest_valid_distance_km"],
        0.0,
    )

    merged["city_land_assignment_locally_stable"] = np.where(
        nd,
        merged["nearest_matches_stable_mode"].fillna(False),
        True,
    )

    merged["city_land_local_class_share"] = np.where(
        nd,
        merged["stable_mode_share"],
        1.0,
    )

    merged = merged.merge(
        legend,
        on="koppen_code",
        how="left",
        validate="many_to_one",
    )

    print("\nC. FINAL ASSIGNMENT METHOD")
    print("-" * 100)

    method_summary = (
        merged.groupby("koppen_assignment_method")
        .agg(
            cities=("city_id", "nunique"),
            median_land_cell_distance_km=("city_land_cell_distance_km", "median"),
            max_land_cell_distance_km=("city_land_cell_distance_km", "max"),
        )
        .reset_index()
    )
    method_summary["share"] = method_summary["cities"] / EXPECTED_CITIES
    print(method_summary.to_string(index=False))

    print("\nD. AUDITED COASTAL / NODATA CITY-LAND ASSIGNMENTS")
    print("-" * 100)

    boundary_final = merged.loc[nd, [
        "city_id", "city_name", "country", "un_m49_subregion",
        "scope_latitude", "scope_longitude",
        "koppen_code", "koppen_class", "koppen_description",
        "koppen_assignment_method",
        "city_land_cell_distance_km",
        "city_land_assignment_locally_stable",
        "city_land_local_class_share",
        "review_class",
    ]].sort_values(
        ["city_land_cell_distance_km", "city_name"],
        ascending=[False, True],
    )

    print(boundary_final.to_string(index=False))

    print("\nE. FINAL CLASS FREQUENCY")
    print("-" * 100)

    class_freq = (
        merged.groupby(
            ["koppen_code", "koppen_class", "koppen_description", "koppen_family"],
            dropna=False,
        )
        .agg(cities=("city_id", "nunique"))
        .reset_index()
        .sort_values(["cities", "koppen_code"], ascending=[False, True])
    )
    class_freq["share"] = class_freq["cities"] / EXPECTED_CITIES
    print(class_freq.to_string(index=False))

    print("\nF. DISAGREEMENT-PROFILE CLASS INVENTORY")
    print("-" * 100)

    profile_summary = (
        merged.groupby(["regime", "koppen_class"], dropna=False)
        .agg(cities=("city_id", "nunique"))
        .reset_index()
    )
    profile_totals = (
        merged.groupby("regime")["city_id"]
        .nunique()
        .rename("regime_total")
        .reset_index()
    )
    profile_summary = profile_summary.merge(
        profile_totals, on="regime", how="left", validate="many_to_one"
    )
    profile_summary["within_regime_share"] = (
        profile_summary["cities"] / profile_summary["regime_total"]
    )

    strict = profile_summary[
        profile_summary["regime"].isin([
            "STRICT_NIGHT_DOMINANT",
            "STRICT_DAY_DOMINANT",
        ])
    ].sort_values(["regime", "cities"], ascending=[True, False])

    print(strict.to_string(index=False))

    # Coordinate integrity check.
    coord = merged[[
        "city_id", "scope_latitude", "scope_longitude"
    ]].merge(
        cities[[
            "city_id", "scope_latitude", "scope_longitude"
        ]],
        on="city_id",
        suffixes=("_final", "_source"),
        validate="one_to_one",
    )

    coords_same = bool(
        np.allclose(
            coord["scope_latitude_final"],
            coord["scope_latitude_source"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            coord["scope_longitude_final"],
            coord["scope_longitude_source"],
            rtol=0,
            atol=1e-12,
        )
    )

    qa = {
        "09B3C1_pass": qac1.get("status") == "PASS",
        "study_city_rows_1100": len(merged) == EXPECTED_CITIES,
        "study_city_ids_unique": merged["city_id"].is_unique,
        "direct_plus_audited_equals_1100": (
            int((~nd).sum()) + int(nd.sum()) == EXPECTED_CITIES
        ),
        "all_direct_nodata_cases_have_audit": nodata_ids == audit_ids,
        "all_audited_cases_eligible": bool(audit["audit_eligible"].all()),
        "all_final_codes_present": merged["koppen_code"].notna().all(),
        "all_final_classes_present": merged["koppen_class"].notna().all(),
        "all_final_descriptions_present": merged["koppen_description"].notna().all(),
        "all_assignment_methods_present": merged["koppen_assignment_method"].notna().all(),
        "all_land_cell_distances_nonnegative": merged["city_land_cell_distance_km"].ge(0).all(),
        "all_assignments_locally_stable": merged["city_land_assignment_locally_stable"].astype(bool).all(),
        "coordinates_unchanged": coords_same,
        "classes_kept_categorical": True,
        "no_ordinal_climate_score_created": True,
        "no_city_regeocoding": True,
        "no_model_fitted": True,
        "no_causal_claim": True,
    }

    qa = {k: bool(v) for k, v in qa.items()}
    failed = [k for k, v in qa.items() if not v]

    print("\nG. QA")
    print("-" * 100)
    for k, v in qa.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    if failed:
        raise RuntimeError(
            "STEP 09B3C2 QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    # Publication-facing final output.
    final_cols = [
        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "scope_latitude",
        "scope_longitude",
        "koppen_code",
        "koppen_class",
        "koppen_description",
        "koppen_family",
        "koppen_assignment_method",
        "reference_location_was_nodata",
        "city_land_cell_distance_km",
        "city_land_assignment_locally_stable",
        "city_land_local_class_share",
    ]

    final = merged[final_cols].copy()

    QA_SUB.mkdir(parents=True, exist_ok=True)
    QA_OUT.parent.mkdir(parents=True, exist_ok=True)

    final.to_parquet(OUT_PARQUET, index=False)
    final.to_csv(OUT_CSV, index=False)
    class_freq.to_csv(CLASS_FREQ, index=False)
    method_summary.to_csv(METHOD_SUMMARY, index=False)
    profile_summary.to_csv(PROFILE_SUMMARY, index=False)
    boundary_final.to_csv(BOUNDARY_FINAL, index=False)

    summary = {
        "release": "Europe Release 2",
        "step": "09B3C2",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "study_cities": int(len(final)),
        "direct_city_land_assignments": int((~nd).sum()),
        "audited_city_land_assignments": int(nd.sum()),
        "maximum_audited_land_cell_distance_km": float(
            boundary_final["city_land_cell_distance_km"].max()
        ),
        "minimum_local_support_for_audited_assignment": MIN_LOCAL_SUPPORT,
        "method_statement": (
            "Köppen-Geiger classes were sampled at the geographic reference "
            "locations of 1,100 study cities. Where a coastal city reference "
            "location intersected an ocean/nodata raster cell, the city's "
            "land-climate class was assigned from the nearest valid land cell "
            "only after a boundary audit confirmed local class stability. "
            "Original study-city reference coordinates were retained unchanged."
        ),
        "terminology_note": (
            "Publication-facing reporting should refer to 'study cities', "
            "'city reference locations', and 'city land-climate assignments'. "
            "Internal data-freezing terminology is a reproducibility concept, "
            "not a scientific description of the cities."
        ),
    }

    SUMMARY_JSON.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps({
            "release": "Europe Release 2",
            "step": "09B3C2",
            "status": "PASS",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "qa_checks": qa,
            "outputs": {
                "city_koppen_geiger_parquet": str(OUT_PARQUET.relative_to(ROOT)),
                "city_koppen_geiger_csv": str(OUT_CSV.relative_to(ROOT)),
                "class_frequency": str(CLASS_FREQ.relative_to(ROOT)),
                "assignment_method_summary": str(METHOD_SUMMARY.relative_to(ROOT)),
                "profile_summary": str(PROFILE_SUMMARY.relative_to(ROOT)),
                "audited_city_land_assignments": str(BOUNDARY_FINAL.relative_to(ROOT)),
                "summary": str(SUMMARY_JSON.relative_to(ROOT)),
            },
        }, indent=2),
        encoding="utf-8",
    )

    print("\nFINAL OUTPUTS")
    print("-" * 100)
    print(OUT_PARQUET)
    print(OUT_CSV)
    print(CLASS_FREQ)
    print(METHOD_SUMMARY)
    print(PROFILE_SUMMARY)
    print(BOUNDARY_FINAL)
    print(SUMMARY_JSON)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B3C2 COMPLETE — KÖPPEN-GEIGER CITY LAND-CLIMATE LAYER FINALIZED")
    print("=" * 100)


if __name__ == "__main__":
    main()
