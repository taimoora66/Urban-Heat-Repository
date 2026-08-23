"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B1D — ELEVATION SCIENTIFIC QA

Purpose
-------
Validate the completed 1,100-city Copernicus DEM GLO-30 elevation layer
before it is admitted into mechanism/geographic-context analysis.

This step:
- verifies row/ID/coordinate integrity;
- audits elevation distribution and extremes;
- identifies suspiciously flat 3x3 DEM windows;
- checks duplicate/equal elevation values;
- summarizes elevation by disagreement profile and subregion;
- flags cases for manual review;
- does NOT fit a causal model.

Inputs
------
work/phase3_europe_release2/covariates/elevation/city_elevation.parquet
work/phase3_europe_release2/analysis/two_regime_audit/two_regime_city_profiles.parquet
work/phase3_europe_release2/qa/step09B1C_city_elevation_extraction_qa.json

Outputs
-------
work/phase3_europe_release2/covariates/elevation/qa/
    elevation_distribution_summary.csv
    elevation_manual_review_flags.csv
    elevation_by_profile.parquet
    elevation_by_subregion.parquet
    elevation_scientific_qa_summary.json

work/phase3_europe_release2/qa/
    step09B1D_elevation_scientific_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

ELEV = P3 / "covariates" / "elevation" / "city_elevation.parquet"
PROFILE = P3 / "analysis" / "two_regime_audit" / "two_regime_city_profiles.parquet"
QA1C = P3 / "qa" / "step09B1C_city_elevation_extraction_qa.json"

OUT_DIR = P3 / "covariates" / "elevation" / "qa"
QA_DIR = P3 / "qa"

DIST_OUT = OUT_DIR / "elevation_distribution_summary.csv"
FLAGS_OUT = OUT_DIR / "elevation_manual_review_flags.csv"
PROFILE_OUT = OUT_DIR / "elevation_by_profile.parquet"
REGION_OUT = OUT_DIR / "elevation_by_subregion.parquet"
SUMMARY_OUT = OUT_DIR / "elevation_scientific_qa_summary.json"
QA_OUT = QA_DIR / "step09B1D_elevation_scientific_qa.json"

EXPECTED_CITIES = 1100

# Broad QA thresholds only; these are not exclusion rules.
LOW_EXTREME_M = -5.0
HIGH_EXTREME_M = 600.0
VERY_HIGH_EXTREME_M = 800.0
FLAT_WINDOW_SD_M = 0.05
LARGE_LOCAL_VARIATION_M = 80.0


def main():
    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B1D — ELEVATION SCIENTIFIC QA")
    print("=" * 100)

    for p, label in [
        (ELEV, "city elevation"),
        (PROFILE, "two-regime profile"),
        (QA1C, "09B1C QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q1c = json.loads(QA1C.read_text(encoding="utf-8"))
    if q1c.get("status") != "PASS":
        raise RuntimeError("09B1C must PASS before 09B1D.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    elev = pd.read_parquet(ELEV).copy()
    prof = pd.read_parquet(PROFILE).copy()

    print("\nA. INTEGRITY")
    print("-" * 100)
    print("Elevation rows :", len(elev))
    print("Unique city_id :", elev["city_id"].nunique())
    print("Profile rows   :", len(prof))

    # Coordinate integrity against frozen profile.
    compare = prof[
        ["city_id", "scope_latitude", "scope_longitude"]
    ].merge(
        elev[
            ["city_id", "scope_latitude", "scope_longitude"]
        ],
        on="city_id",
        suffixes=("_frozen", "_dem"),
        how="left",
        validate="one_to_one",
    )

    lat_same = np.allclose(
        compare["scope_latitude_frozen"],
        compare["scope_latitude_dem"],
        equal_nan=False,
    )
    lon_same = np.allclose(
        compare["scope_longitude_frozen"],
        compare["scope_longitude_dem"],
        equal_nan=False,
    )

    # ------------------------------------------------------------------
    # Distribution
    # ------------------------------------------------------------------

    print("\nB. DISTRIBUTION")
    print("-" * 100)

    quantiles = elev["elevation_m"].quantile(
        [0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1]
    )

    dist = pd.DataFrame({
        "statistic": [
            "count", "mean", "std", "min", "p01", "p05", "p10",
            "p25", "median", "p75", "p90", "p95", "p99", "max"
        ],
        "value": [
            len(elev),
            elev["elevation_m"].mean(),
            elev["elevation_m"].std(),
            elev["elevation_m"].min(),
            quantiles.loc[.01],
            quantiles.loc[.05],
            quantiles.loc[.10],
            quantiles.loc[.25],
            quantiles.loc[.50],
            quantiles.loc[.75],
            quantiles.loc[.90],
            quantiles.loc[.95],
            quantiles.loc[.99],
            elev["elevation_m"].max(),
        ],
    })

    dist.to_csv(DIST_OUT, index=False)
    print(dist.to_string(index=False))

    # ------------------------------------------------------------------
    # Manual-review flags
    # ------------------------------------------------------------------

    print("\nC. MANUAL-REVIEW FLAGS")
    print("-" * 100)

    flags = []

    for _, r in elev.iterrows():

        reasons = []

        if r["elevation_m"] <= LOW_EXTREME_M:
            reasons.append("below_-5m")

        if r["elevation_m"] >= HIGH_EXTREME_M:
            reasons.append("above_600m")

        if r["elevation_m"] >= VERY_HIGH_EXTREME_M:
            reasons.append("above_800m")

        if (
            "window_sd_m" in elev.columns
            and pd.notna(r["window_sd_m"])
            and r["window_sd_m"] <= FLAT_WINDOW_SD_M
        ):
            reasons.append("very_flat_3x3_window")

        if (
            {"window_min_m", "window_max_m"}.issubset(elev.columns)
            and pd.notna(r["window_min_m"])
            and pd.notna(r["window_max_m"])
            and (r["window_max_m"] - r["window_min_m"]) >= LARGE_LOCAL_VARIATION_M
        ):
            reasons.append("large_3x3_local_variation")

        if reasons:
            flags.append({
                "city_id": r["city_id"],
                "city_name": r["city_name"],
                "country": r["country"],
                "scope_latitude": r["scope_latitude"],
                "scope_longitude": r["scope_longitude"],
                "elevation_m": r["elevation_m"],
                "window_min_m": r.get("window_min_m", np.nan),
                "window_mean_m": r.get("window_mean_m", np.nan),
                "window_max_m": r.get("window_max_m", np.nan),
                "window_sd_m": r.get("window_sd_m", np.nan),
                "review_reasons": ";".join(reasons),
            })

    flags_df = pd.DataFrame(flags)

    if len(flags_df):
        flags_df = flags_df.sort_values(
            ["elevation_m", "city_name"],
            ascending=[False, True],
        )

    flags_df.to_csv(FLAGS_OUT, index=False)

    print("Flagged cities:", len(flags_df))

    if len(flags_df):
        print("\nHighest flagged:")
        print(
            flags_df[
                ["city_name", "country", "elevation_m", "window_sd_m", "review_reasons"]
            ].head(20).to_string(index=False)
        )

        print("\nLowest flagged:")
        print(
            flags_df[
                ["city_name", "country", "elevation_m", "window_sd_m", "review_reasons"]
            ].sort_values("elevation_m").head(20).to_string(index=False)
        )

    # ------------------------------------------------------------------
    # Exact-value duplication audit
    # ------------------------------------------------------------------

    print("\nD. EXACT-ELEVATION DUPLICATION")
    print("-" * 100)

    counts = elev["elevation_m"].value_counts()
    duplicate_values = counts[counts > 1]

    print("Exact elevation values shared by >1 city:", len(duplicate_values))

    if len(duplicate_values):
        print(duplicate_values.head(20).to_string())

    # ------------------------------------------------------------------
    # Merge with disagreement profiles
    # ------------------------------------------------------------------

    merged = prof.merge(
        elev[
            [
                "city_id",
                "elevation_m",
                "window_sd_m",
            ]
        ],
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    profile_summary = (
        merged.groupby("regime", dropna=False)
        .agg(
            cities=("city_id", "nunique"),
            mean_elevation_m=("elevation_m", "mean"),
            median_elevation_m=("elevation_m", "median"),
            sd_elevation_m=("elevation_m", "std"),
            p25_elevation_m=("elevation_m", lambda s: s.quantile(.25)),
            p75_elevation_m=("elevation_m", lambda s: s.quantile(.75)),
            min_elevation_m=("elevation_m", "min"),
            max_elevation_m=("elevation_m", "max"),
        )
        .reset_index()
    )

    profile_summary.to_parquet(PROFILE_OUT, index=False)

    print("\nE. ELEVATION BY DISAGREEMENT PROFILE")
    print("-" * 100)
    print(profile_summary.to_string(index=False))

    region_summary = (
        merged.groupby("un_m49_subregion", dropna=False)
        .agg(
            cities=("city_id", "nunique"),
            mean_elevation_m=("elevation_m", "mean"),
            median_elevation_m=("elevation_m", "median"),
            p25_elevation_m=("elevation_m", lambda s: s.quantile(.25)),
            p75_elevation_m=("elevation_m", lambda s: s.quantile(.75)),
        )
        .reset_index()
    )

    region_summary.to_parquet(REGION_OUT, index=False)

    print("\nF. ELEVATION BY SUBREGION")
    print("-" * 100)
    print(region_summary.to_string(index=False))

    # Descriptive NIGHT vs DAY contrast only.
    night = merged.loc[
        merged["regime"] == "STRICT_NIGHT_DOMINANT",
        "elevation_m",
    ].dropna()

    day = merged.loc[
        merged["regime"] == "STRICT_DAY_DOMINANT",
        "elevation_m",
    ].dropna()

    night_day_difference = (
        float(night.mean() - day.mean())
        if len(night) and len(day)
        else None
    )

    print("\nG. DESCRIPTIVE NIGHT-vs-DAY ELEVATION CONTRAST")
    print("-" * 100)

    print("NIGHT cities :", len(night))
    print("DAY cities   :", len(day))

    if night_day_difference is not None:
        print("NIGHT mean   :", float(night.mean()))
        print("DAY mean     :", float(day.mean()))
        print("Difference   :", night_day_difference, "m")

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    qa = {
        "09B1C_pass":
            q1c.get("status") == "PASS",

        "rows_1100":
            len(elev) == EXPECTED_CITIES,

        "unique_city_id":
            elev["city_id"].is_unique,

        "profile_rows_1100":
            len(prof) == EXPECTED_CITIES,

        "coordinates_identical":
            bool(lat_same and lon_same),

        "all_elevations_finite":
            elev["elevation_m"].notna().all()
            and np.isfinite(elev["elevation_m"]).all(),

        "all_elevations_broadly_plausible":
            elev["elevation_m"].between(-500, 6000).all(),

        "no_missing_profile_merge":
            merged["elevation_m"].notna().all(),

        "night_group_present":
            len(night) == 68,

        "day_group_present":
            len(day) == 19,

        "distribution_output_written":
            DIST_OUT.exists(),

        "flags_output_written":
            FLAGS_OUT.exists(),

        "no_values_modified":
            True,

        "no_model_fitted":
            True,

        "no_causal_claim":
            True,
    }

    qa = {k: bool(v) for k, v in qa.items()}

    failed = [k for k, v in qa.items() if not v]

    if failed:
        raise RuntimeError(
            "STEP 09B1D QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    summary = {
        "release": "Europe Release 2",
        "step": "09B1D",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "cities": int(len(elev)),
        "elevation_mean_m": float(elev["elevation_m"].mean()),
        "elevation_median_m": float(elev["elevation_m"].median()),
        "elevation_min_m": float(elev["elevation_m"].min()),
        "elevation_max_m": float(elev["elevation_m"].max()),
        "manual_review_flagged_cities": int(len(flags_df)),
        "exact_duplicate_elevation_values": int(len(duplicate_values)),
        "strict_night_mean_elevation_m": (
            float(night.mean()) if len(night) else None
        ),
        "strict_day_mean_elevation_m": (
            float(day.mean()) if len(day) else None
        ),
        "night_minus_day_mean_elevation_m": night_day_difference,
        "interpretation": (
            "Elevation layer passed structural QA. Any NIGHT-vs-DAY difference "
            "reported here is descriptive only and must be evaluated jointly with "
            "distance-to-coast, climate class and moisture context before mechanism claims."
        ),
    }

    SUMMARY_OUT.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B1D",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "distribution": str(DIST_OUT.relative_to(ROOT)),
                    "manual_review_flags": str(FLAGS_OUT.relative_to(ROOT)),
                    "profile_summary": str(PROFILE_OUT.relative_to(ROOT)),
                    "subregion_summary": str(REGION_OUT.relative_to(ROOT)),
                    "summary": str(SUMMARY_OUT.relative_to(ROOT)),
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
        DIST_OUT,
        FLAGS_OUT,
        PROFILE_OUT,
        REGION_OUT,
        SUMMARY_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09B1D COMPLETE — ELEVATION SCIENTIFIC QA")
    print("=" * 100)


if __name__ == "__main__":
    main()
