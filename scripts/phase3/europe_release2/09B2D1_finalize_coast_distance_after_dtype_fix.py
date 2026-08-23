"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B2D1 — FINALIZE COAST DISTANCE AFTER CITY_ID DTYPE FIX

Purpose
-------
Step 09B2D successfully computed and checkpointed all 1,100 city coast
distances, but failed during post-extraction pilot reproduction because
city_id was int64 in one table and string/object in the other.

This correction:
- DOES NOT recompute any coast distances;
- reads the completed 1,100-row checkpoint;
- normalizes city_id safely for joins only;
- reproduces the known-city pilot comparison;
- checks frozen coordinate integrity;
- writes final authoritative Parquet/CSV;
- writes corrected QA and summary.

No source geometry is modified.
No city coordinates are changed.
No model is fitted.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

CHECKPOINT = (
    P3 / "covariates" / "coast_distance" / "interim"
    / "coast_distance_checkpoint.parquet"
)

VALIDATION_CSV = (
    P3 / "covariates" / "coast_distance" / "validation"
    / "known_city_coast_distance_validation.csv"
)

QA09B2C = (
    P3 / "qa"
    / "step09B2C_known_city_coast_distance_validation_qa.json"
)

OUT_DIR = P3 / "covariates" / "coast_distance"
QA_DIR = P3 / "qa"

FINAL_PARQUET = OUT_DIR / "city_distance_to_coast.parquet"
FINAL_CSV = OUT_DIR / "city_distance_to_coast.csv"
SUMMARY_OUT = OUT_DIR / "city_distance_to_coast_extraction_summary_CORRECTED.json"
QA_OUT = QA_DIR / "step09B2D1_city_coast_distance_finalize_qa.json"

EXPECTED_CITIES = 1100
VALIDATION_TOLERANCE_KM = 0.25


def canonical_city_id(series: pd.Series) -> pd.Series:
    """
    Normalize identifiers only for matching.

    Handles values such as:
      1498
      "1498"
      "1498.0"

    without altering the authoritative city_id column in output.
    """
    s = series.astype(str).str.strip()
    s = s.str.replace(r"\.0$", "", regex=True)
    return s


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B2D1 — FINALIZE COAST DISTANCE AFTER CITY_ID DTYPE FIX")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (CHECKPOINT, "completed coast-distance checkpoint"),
        (VALIDATION_CSV, "known-city pilot validation"),
        (QA09B2C, "09B2C QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    QA_DIR.mkdir(parents=True, exist_ok=True)

    q2c = json.loads(QA09B2C.read_text(encoding="utf-8"))

    if q2c.get("status") != "PASS":
        raise RuntimeError("09B2C must PASS before 09B2D1.")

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

    result = (
        pd.read_parquet(CHECKPOINT)
        .drop_duplicates("city_id", keep="last")
        .reset_index(drop=True)
    )

    pilot = pd.read_csv(VALIDATION_CSV)

    print("\nA. CHECKPOINT INTEGRITY")
    print("-" * 100)

    print("Frozen cities      :", len(cities))
    print("Checkpoint rows    :", len(result))
    print("Checkpoint city IDs:", result["city_id"].nunique())
    print("Pilot rows         :", len(pilot))
    print("Result city_id dtype:", result["city_id"].dtype)
    print("Pilot city_id dtype :", pilot["city_id"].dtype)

    if len(result) != EXPECTED_CITIES:
        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} checkpoint rows; found {len(result)}."
        )

    if result["city_id"].nunique() != EXPECTED_CITIES:
        raise RuntimeError("Checkpoint city_id is not unique.")

    # ------------------------------------------------------------------
    # Canonical join keys — output identifiers remain untouched
    # ------------------------------------------------------------------

    result["_city_id_key"] = canonical_city_id(result["city_id"])
    pilot["_city_id_key"] = canonical_city_id(pilot["city_id"])
    cities["_city_id_key"] = canonical_city_id(cities["city_id"])

    if result["_city_id_key"].duplicated().any():
        raise RuntimeError("Canonicalized result city_id keys are not unique.")

    if cities["_city_id_key"].duplicated().any():
        raise RuntimeError("Canonicalized frozen city_id keys are not unique.")

    # ------------------------------------------------------------------
    # Pilot reproduction
    # ------------------------------------------------------------------

    print("\nB. VALIDATION-PILOT REPRODUCTION — CORRECTED JOIN")
    print("-" * 100)

    validation_compare = (
        pilot[
            [
                "_city_id_key",
                "city_name",
                "distance_to_coast_km",
            ]
        ]
        .rename(
            columns={
                "distance_to_coast_km": "pilot_distance_km"
            }
        )
        .merge(
            result[
                [
                    "_city_id_key",
                    "distance_to_coast_km",
                ]
            ],
            on="_city_id_key",
            how="left",
            validate="one_to_one",
        )
    )

    validation_compare["absolute_difference_km"] = (
        validation_compare["distance_to_coast_km"]
        - validation_compare["pilot_distance_km"]
    ).abs()

    print(
        validation_compare[
            [
                "city_name",
                "pilot_distance_km",
                "distance_to_coast_km",
                "absolute_difference_km",
            ]
        ].to_string(index=False)
    )

    if validation_compare["distance_to_coast_km"].isna().any():
        missing = validation_compare.loc[
            validation_compare["distance_to_coast_km"].isna(),
            "city_name",
        ].tolist()

        raise RuntimeError(
            "Pilot cities missing from checkpoint after corrected join:\n"
            + "\n".join(map(str, missing))
        )

    max_diff = float(
        validation_compare["absolute_difference_km"].max()
    )

    mean_diff = float(
        validation_compare["absolute_difference_km"].mean()
    )

    print("\nMaximum absolute difference:", max_diff, "km")
    print("Mean absolute difference   :", mean_diff, "km")
    print("Tolerance                  :", VALIDATION_TOLERANCE_KM, "km")

    # ------------------------------------------------------------------
    # Coordinate integrity
    # ------------------------------------------------------------------

    print("\nC. FROZEN COORDINATE INTEGRITY")
    print("-" * 100)

    coord = (
        cities[
            [
                "_city_id_key",
                "scope_latitude",
                "scope_longitude",
            ]
        ]
        .rename(
            columns={
                "scope_latitude": "frozen_latitude",
                "scope_longitude": "frozen_longitude",
            }
        )
        .merge(
            result[
                [
                    "_city_id_key",
                    "scope_latitude",
                    "scope_longitude",
                ]
            ].rename(
                columns={
                    "scope_latitude": "result_latitude",
                    "scope_longitude": "result_longitude",
                }
            ),
            on="_city_id_key",
            how="left",
            validate="one_to_one",
        )
    )

    coordinates_complete = (
        coord["result_latitude"].notna().all()
        and coord["result_longitude"].notna().all()
    )

    coordinates_same = bool(
        coordinates_complete
        and np.allclose(
            coord["frozen_latitude"],
            coord["result_latitude"],
            rtol=0,
            atol=1e-12,
        )
        and np.allclose(
            coord["frozen_longitude"],
            coord["result_longitude"],
            rtol=0,
            atol=1e-12,
        )
    )

    print("All 1,100 coordinates present :", coordinates_complete)
    print("Frozen coordinates identical  :", coordinates_same)

    # ------------------------------------------------------------------
    # Distribution
    # ------------------------------------------------------------------

    print("\nD. FULL COAST-DISTANCE SUMMARY")
    print("-" * 100)

    print(
        result["distance_to_coast_km"]
        .describe(
            percentiles=[
                .01, .05, .10, .25, .50,
                .75, .90, .95, .99
            ]
        )
        .to_string()
    )

    print("\nNEAREST 15")
    print(
        result[
            ["city_name", "country", "distance_to_coast_km"]
        ]
        .sort_values("distance_to_coast_km")
        .head(15)
        .to_string(index=False)
    )

    print("\nFARTHEST 15")
    print(
        result[
            ["city_name", "country", "distance_to_coast_km"]
        ]
        .sort_values("distance_to_coast_km", ascending=False)
        .head(15)
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    qa = {
        "09B2C_pass":
            q2c.get("status") == "PASS",

        "checkpoint_rows_1100":
            len(result) == EXPECTED_CITIES,

        "checkpoint_unique_city_id_1100":
            result["city_id"].nunique() == EXPECTED_CITIES,

        "canonical_city_id_unique":
            result["_city_id_key"].is_unique,

        "pilot_rows_all_matched":
            validation_compare["distance_to_coast_km"].notna().all(),

        "pilot_reproduction_within_025km":
            max_diff <= VALIDATION_TOLERANCE_KM,

        "coordinates_complete":
            coordinates_complete,

        "coordinates_unchanged":
            coordinates_same,

        "all_distances_finite":
            np.isfinite(result["distance_to_coast_km"]).all(),

        "all_distances_nonnegative":
            (result["distance_to_coast_km"] >= 0).all(),

        "no_distance_recomputation":
            True,

        "source_geometry_not_modified":
            True,

        "lakes_not_added":
            True,

        "no_city_regeocoding":
            True,

        "no_model_fitted":
            True,

        "no_causal_claim":
            True,
    }

    qa = {k: bool(v) for k, v in qa.items()}

    failed = [k for k, v in qa.items() if not v]

    print("\nE. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    if failed:
        raise RuntimeError(
            "STEP 09B2D1 QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    # Remove temporary join key before authoritative outputs.
    final = result.drop(columns=["_city_id_key"], errors="ignore").copy()

    final.to_parquet(
        FINAL_PARQUET,
        index=False,
    )

    final.to_csv(
        FINAL_CSV,
        index=False,
    )

    summary = {
        "release": "Europe Release 2",
        "step": "09B2D1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "correction": (
            "Post-extraction pilot merge failed because city_id dtypes differed "
            "(int64 versus string/object). Both sides were canonicalized only for "
            "joining; authoritative city_id values were not altered."
        ),
        "distance_recomputed": False,
        "cities": int(len(final)),
        "pilot_validation_rows": int(len(validation_compare)),
        "pilot_max_abs_difference_km": max_diff,
        "pilot_mean_abs_difference_km": mean_diff,
        "distance_min_km": float(final["distance_to_coast_km"].min()),
        "distance_median_km": float(final["distance_to_coast_km"].median()),
        "distance_mean_km": float(final["distance_to_coast_km"].mean()),
        "distance_max_km": float(final["distance_to_coast_km"].max()),
        "source": {
            "dataset": "GSHHG v2.3.7",
            "layer": "GSHHS_h_L1",
            "definition": "high-resolution Level-1 land-ocean shoreline",
        },
    }

    SUMMARY_OUT.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09B2D1",
                "status": "PASS",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": qa,
                "outputs": {
                    "final_parquet":
                        str(FINAL_PARQUET.relative_to(ROOT)),
                    "final_csv":
                        str(FINAL_CSV.relative_to(ROOT)),
                    "corrected_summary":
                        str(SUMMARY_OUT.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nFINAL OUTPUTS")
    print("-" * 100)

    print(FINAL_PARQUET)
    print(FINAL_CSV)
    print(SUMMARY_OUT)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B2D1 COMPLETE — COAST-DISTANCE LAYER FINALIZED")
    print("=" * 100)


if __name__ == "__main__":
    main()
