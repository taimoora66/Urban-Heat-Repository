from pathlib import Path
import json
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 21
#
# FREEZE UTCI MISSING-DATA / COVERAGE POLICY
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)


HOURLY_DIAGNOSTICS = (
    VALIDATION_DIR
    / "utci_pilot_city_hour_coverage_diagnostics.parquet"
)

THRESHOLD_DIAGNOSTICS = (
    VALIDATION_DIR
    / "utci_pilot_city_hour_coverage_summary.parquet"
)

OUTPUT_FILE = (
    CONFIG_DIR
    / "phase2_utci_missing_data_policy.json"
)


# ============================================================
# POLICY
# ============================================================

MIN_CITY_HOUR_FINITE_WEIGHT = 0.95

EXPECTED_JJA_HOURS = 2208

MIN_CITY_YEAR_VALID_FRACTION = 0.99

MIN_CITY_YEAR_VALID_HOURS = 2186


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 21 — FREEZE UTCI MISSING-DATA POLICY")
    print("=" * 80)


    if not HOURLY_DIAGNOSTICS.exists():

        raise FileNotFoundError(
            f"Run Step 20 first:\n{HOURLY_DIAGNOSTICS}"
        )


    if not THRESHOLD_DIAGNOSTICS.exists():

        raise FileNotFoundError(
            THRESHOLD_DIAGNOSTICS
        )


    hourly = pd.read_parquet(
        HOURLY_DIAGNOSTICS
    )


    threshold_table = pd.read_parquet(
        THRESHOLD_DIAGNOSTICS
    )


    minimum_observed_weight = float(
        hourly[
            "finite_weight"
        ]
        .min()
    )


    affected_city_hours = int(
        len(
            hourly
        )
    )


    below_hour_threshold = int(
        (
            hourly[
                "finite_weight"
            ]
            <
            MIN_CITY_HOUR_FINITE_WEIGHT
        )
        .sum()
    )


    policy = {

        "policy_id":
            "utci_finite_weight_v1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "source":
            "ERA5-HEAT",

        "scope":
            "ORBIDENSE Europe Scope V2 Phase 2",

        "city_hour_policy": {

            "minimum_finite_spatial_weight":
                MIN_CITY_HOUR_FINITE_WEIGHT,

            "retained_hour_rule":
                (
                    "If finite spatial weight is >= 0.95, "
                    "calculate city UTCI using only finite cells "
                    "and renormalize those finite weights to 1."
                ),

            "rejected_hour_rule":
                (
                    "If finite spatial weight is < 0.95, "
                    "city-hour UTCI is recorded as missing."
                ),

            "temporal_interpolation":
                False,

            "spatial_imputation":
                False,

            "coverage_field_retained":
                True,
        },

        "city_year_policy": {

            "season":
                "JJA",

            "expected_hours":
                EXPECTED_JJA_HOURS,

            "minimum_valid_fraction":
                MIN_CITY_YEAR_VALID_FRACTION,

            "minimum_valid_hours":
                MIN_CITY_YEAR_VALID_HOURS,

            "rule":
                (
                    "Annual JJA UTCI metrics are released only "
                    "when at least 2186 of 2208 expected hourly "
                    "city UTCI observations pass city-hour QA."
                ),
        },

        "pilot_evidence": {

            "affected_city_hour_records_examined":
                affected_city_hours,

            "minimum_observed_finite_weight":
                minimum_observed_weight,

            "city_hours_below_0_95":
                below_hour_threshold,
        },

        "interpretation": {

            "important":
                (
                    "The 0.95 and 0.99 thresholds are explicit "
                    "ORBIDENSE analytical QA choices. They are "
                    "not presented as universal standards."
                ),

            "reason":
                (
                    "ERA5-HEAT can legitimately contain undefined "
                    "UTCI values. The policy preserves these source "
                    "NaNs rather than fabricating thermal-stress "
                    "values through temporal or spatial imputation."
                ),
        },
    }


    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            policy,
            file,
            indent=2,
        )


    print("\nPOLICY")
    print("-" * 80)

    print(
        "MIN CITY-HOUR FINITE WEIGHT:",
        MIN_CITY_HOUR_FINITE_WEIGHT,
    )

    print(
        "EXPECTED JJA HOURS:",
        EXPECTED_JJA_HOURS,
    )

    print(
        "MIN CITY-YEAR VALID FRACTION:",
        MIN_CITY_YEAR_VALID_FRACTION,
    )

    print(
        "MIN CITY-YEAR VALID HOURS:",
        MIN_CITY_YEAR_VALID_HOURS,
    )

    print(
        "\nPILOT CITY-HOURS BELOW 0.95:",
        below_hour_threshold,
    )


    print("\nOUTPUT")
    print("-" * 80)

    print(
        OUTPUT_FILE
    )


    print("\n" + "=" * 80)
    print("UTCI MISSING-DATA POLICY FREEZE: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()