from pathlib import Path
from datetime import datetime, timezone
import json

import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 31
#
# FREEZE FULL STUDY PROTOCOL
#
# PURPOSE
# ------------------------------------------------------------
# Freeze the scientific and computational decisions validated
# during the Phase 2 pilot BEFORE the full 1991-2025 analysis.
#
# This creates a machine-readable JSON protocol that later
# scripts can read instead of repeatedly hard-coding choices.
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

CONFIG_DIR = PHASE2_ROOT / "config"
VALIDATION_DIR = PHASE2_ROOT / "validation"

SCOPE_FILE = CONFIG_DIR / "phase2_scope.json"

WEIGHTS_FILE = (
    CONFIG_DIR
    / "phase2_city_era5_weights.parquet"
)

CELLS_FILE = (
    CONFIG_DIR
    / "phase2_required_era5_cells.parquet"
)

UTCI_POLICY_FILE = (
    CONFIG_DIR
    / "phase2_utci_missing_data_policy.json"
)

ROBUSTNESS_QA_FILE = (
    VALIDATION_DIR
    / "phase2_multimetric_robustness_qa.parquet"
)

OUTPUT_FILE = (
    CONFIG_DIR
    / "phase2_full_study_protocol.json"
)

QA_OUTPUT = (
    VALIDATION_DIR
    / "phase2_full_study_protocol_qa.json"
)


# ============================================================
# EXPECTED FROZEN VALUES
# ============================================================

EXPECTED_CITY_COUNT = 1100
EXPECTED_ERA5_CELL_COUNT = 1848

START_YEAR = 1991
END_YEAR = 2025

YEARS = list(
    range(
        START_YEAR,
        END_YEAR + 1,
    )
)

MONTHS = [6, 7, 8]


# ============================================================
# HELPERS
# ============================================================

def banner(text):
    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)


def load_json(path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return json.load(f)


def save_json(
    obj,
    path,
):
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 31 — FREEZE FULL STUDY PROTOCOL"
    )

    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # CHECK REQUIRED PILOT INPUTS
    # --------------------------------------------------------

    required_files = [
        SCOPE_FILE,
        WEIGHTS_FILE,
        CELLS_FILE,
        UTCI_POLICY_FILE,
        ROBUSTNESS_QA_FILE,
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required validated Phase 2 inputs are missing:\n"
            + "\n".join(missing_files)
        )

    print("\nREQUIRED PILOT INPUTS: PASS")

    # --------------------------------------------------------
    # LOAD FROZEN SPATIAL INPUTS
    # --------------------------------------------------------

    weights = pd.read_parquet(
        WEIGHTS_FILE
    )

    cells = pd.read_parquet(
        CELLS_FILE
    )

    city_count = int(
        weights["city_id"]
        .astype(str)
        .nunique()
    )

    cell_count = int(
        len(cells)
    )

    print("\nSPATIAL SCOPE")
    print("-" * 88)

    print(
        "CITIES:",
        city_count,
    )

    print(
        "REQUIRED ERA5 CELLS:",
        cell_count,
    )

    if city_count != EXPECTED_CITY_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_CITY_COUNT} cities, "
            f"found {city_count}."
        )

    if cell_count != EXPECTED_ERA5_CELL_COUNT:
        raise RuntimeError(
            f"Expected {EXPECTED_ERA5_CELL_COUNT} ERA5 cells, "
            f"found {cell_count}."
        )

    # --------------------------------------------------------
    # VERIFY SPATIAL WEIGHTS
    # --------------------------------------------------------

    if "weight" not in weights.columns:
        raise RuntimeError(
            "Spatial weights file does not contain "
            "'weight' column."
        )

    weight_sums = (
        weights
        .groupby(
            weights["city_id"].astype(str)
        )["weight"]
        .sum()
    )

    min_weight_sum = float(
        weight_sums.min()
    )

    max_weight_sum = float(
        weight_sums.max()
    )

    if not (
        abs(min_weight_sum - 1.0) < 1e-6
        and
        abs(max_weight_sum - 1.0) < 1e-6
    ):
        raise RuntimeError(
            "Frozen city spatial weights do not sum to 1."
        )

    print(
        "MIN CITY WEIGHT SUM:",
        min_weight_sum,
    )

    print(
        "MAX CITY WEIGHT SUM:",
        max_weight_sum,
    )

    print(
        "SPATIAL FREEZE:",
        "PASS",
    )

    # --------------------------------------------------------
    # LOAD UTCI MISSING-DATA POLICY
    # --------------------------------------------------------

    utci_policy = load_json(
        UTCI_POLICY_FILE
    )

    minimum_finite_weight = float(
        utci_policy[
            "city_hour_policy"
        ][
            "minimum_finite_spatial_weight"
        ]
    )

    minimum_valid_fraction = float(
        utci_policy[
            "city_year_policy"
        ][
            "minimum_valid_fraction"
        ]
    )

    minimum_valid_hours = int(
        utci_policy[
            "city_year_policy"
        ][
            "minimum_valid_hours"
        ]
    )

    expected_hours = int(
        utci_policy[
            "city_year_policy"
        ][
            "expected_hours"
        ]
    )

    # --------------------------------------------------------
    # VERIFY ROBUSTNESS PILOT
    # --------------------------------------------------------

    robustness = pd.read_parquet(
        ROBUSTNESS_QA_FILE
    )

    if len(robustness) != 1:
        raise RuntimeError(
            "Unexpected robustness QA structure."
        )

    robustness_label = str(
        robustness.iloc[0][
            "pilot_robustness_label"
        ]
    )

    if robustness_label != "strongly_robust":
        raise RuntimeError(
            "Full study protocol cannot be frozen because "
            f"pilot robustness label is: {robustness_label}"
        )

    print("\nPILOT ROBUSTNESS")
    print("-" * 88)

    print(
        "LABEL:",
        robustness_label,
    )

    print(
        "STATUS:",
        "PASS",
    )

    # --------------------------------------------------------
    # DEFINE FROZEN FULL-STUDY PROTOCOL
    # --------------------------------------------------------

    protocol = {

        "protocol_id":
            "orbidense_phase2_full_study_v1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "project":
            "ORBIDENSE European Heat Observatory",

        "phase":
            "Phase 2 Long-Term European Urban Heat Analysis",

        "protocol_status":
            "FROZEN",

        "study_scope": {

            "start_year":
                START_YEAR,

            "end_year":
                END_YEAR,

            "number_of_years":
                len(YEARS),

            "years":
                YEARS,

            "season":
                "JJA",

            "months":
                MONTHS,

            "city_count":
                city_count,

            "required_era5_cells":
                cell_count,

        },

        "spatial_processing": {

            "city_weight_file":
                str(
                    WEIGHTS_FILE.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "required_cell_file":
                str(
                    CELLS_FILE.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "city_weight_rule":
                (
                    "Use the frozen Scope V2 city-to-ERA5 "
                    "spatial weights."
                ),

            "weights_sum_to_one":
                True,

            "minimum_observed_weight_sum":
                min_weight_sum,

            "maximum_observed_weight_sum":
                max_weight_sum,

        },

        "climate_datasets": {

            "utci": {

                "source":
                    "ERA5-HEAT",

                "variable":
                    "Universal Thermal Climate Index",

                "temporal_resolution":
                    "hourly",

                "primary_role":
                    "human thermal stress",

            },

            "t2m": {

                "source":
                    "ERA5",

                "variable":
                    "2 metre temperature",

                "temporal_resolution":
                    "hourly",

                "primary_role":
                    "ambient air temperature",

            },

            "night_heat": {

                "source":
                    "ERA5 2 metre temperature",

                "construction":
                    "local-time nighttime reconstruction",

                "primary_role":
                    "nighttime thermal persistence",

            },

        },

        "primary_analysis": {

            "primary_statistic":
                "p95",

            "dimensions": [
                "utci",
                "t2m",
                "night_heat",
            ],

            "comparison_space":
                "annual European city percentile ranks",

            "higher_value_interpretation":
                "greater heat burden",

        },

        "robustness_analysis": {

            "pilot_status":
                robustness_label,

            "statistic_families": [

                "mean",

                "p90",

                "p95",

                "moderate_exceedance",

                "strong_exceedance",

            ],

            "purpose":
                (
                    "Test whether cross-metric conclusions "
                    "depend on a single heat statistic."
                ),

        },

        "utci_missing_data_policy": {

            "minimum_city_hour_finite_spatial_weight":
                minimum_finite_weight,

            "finite_weight_renormalization":
                True,

            "spatial_imputation":
                False,

            "temporal_interpolation":
                False,

            "expected_jja_hours":
                expected_hours,

            "minimum_city_year_valid_fraction":
                minimum_valid_fraction,

            "minimum_city_year_valid_hours":
                minimum_valid_hours,

            "source_policy_file":
                str(
                    UTCI_POLICY_FILE.relative_to(
                        PROJECT_ROOT
                    )
                ),

        },

        "temporal_analysis": {

            "annual_city_metrics":
                True,

            "absolute_metric_trends":
                True,

            "percentile_rank_trends":
                True,

            "rank_mobility":
                True,

            "cross_metric_disagreement":
                True,

            "disagreement_trajectories":
                True,

            "trend_period":
                "1991-2025",

            "note":
                (
                    "Trend inference will use the complete "
                    "annual series rather than interpreting "
                    "the three pilot years as a climate trend."
                ),

        },

        "geographic_analysis": {

            "levels": [
                "Europe",
                "UN M49 subregion",
                "country",
                "city",
            ],

        },

        "research_guardrails": {

            "do_not_change_primary_statistic_after_full_results":
                True,

            "do_not_impute_missing_utci_without_new_protocol_version":
                True,

            "do_not_change_city_scope_without_new_protocol_version":
                True,

            "do_not_change_spatial_weights_without_new_protocol_version":
                True,

            "pilot_years_are_not_treated_as_climate_trend":
                True,

            "full_series_required_for_trend_inference":
                True,

        },

        "provenance": {

            "scope_file":
                str(
                    SCOPE_FILE.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "robustness_qa_file":
                str(
                    ROBUSTNESS_QA_FILE.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "pilot_robustness_label":
                robustness_label,

        },

    }

    # --------------------------------------------------------
    # SAVE PROTOCOL
    # --------------------------------------------------------

    save_json(
        protocol,
        OUTPUT_FILE,
    )

    # --------------------------------------------------------
    # READ BACK AND VERIFY
    # --------------------------------------------------------

    check = load_json(
        OUTPUT_FILE
    )

    assertions = {

        "protocol_frozen":
            (
                check[
                    "protocol_status"
                ]
                ==
                "FROZEN"
            ),

        "start_year_correct":
            (
                check[
                    "study_scope"
                ][
                    "start_year"
                ]
                ==
                1991
            ),

        "end_year_correct":
            (
                check[
                    "study_scope"
                ][
                    "end_year"
                ]
                ==
                2025
            ),

        "year_count_correct":
            (
                check[
                    "study_scope"
                ][
                    "number_of_years"
                ]
                ==
                35
            ),

        "season_correct":
            (
                check[
                    "study_scope"
                ][
                    "season"
                ]
                ==
                "JJA"
            ),

        "city_count_correct":
            (
                check[
                    "study_scope"
                ][
                    "city_count"
                ]
                ==
                1100
            ),

        "cell_count_correct":
            (
                check[
                    "study_scope"
                ][
                    "required_era5_cells"
                ]
                ==
                1848
            ),

        "primary_statistic_frozen":
            (
                check[
                    "primary_analysis"
                ][
                    "primary_statistic"
                ]
                ==
                "p95"
            ),

        "robustness_passed":
            (
                check[
                    "robustness_analysis"
                ][
                    "pilot_status"
                ]
                ==
                "strongly_robust"
            ),

    }

    overall_pass = all(
        assertions.values()
    )

    qa = {

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "checks":
            assertions,

        "overall_pass":
            overall_pass,

    }

    save_json(
        qa,
        QA_OUTPUT,
    )

    if not overall_pass:
        raise RuntimeError(
            "Full-study protocol QA failed."
        )

    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    banner(
        "FULL STUDY PROTOCOL"
    )

    print(
        "STUDY PERIOD:",
        f"{START_YEAR}-{END_YEAR}",
    )

    print(
        "YEARS:",
        len(YEARS),
    )

    print(
        "SEASON:",
        "JJA",
    )

    print(
        "CITIES:",
        city_count,
    )

    print(
        "SPATIAL CELLS:",
        cell_count,
    )

    print(
        "PRIMARY STATISTIC:",
        "P95",
    )

    print(
        "PRIMARY HEAT DIMENSIONS:",
        "UTCI | T2M | NIGHT HEAT",
    )

    print(
        "UTCI CITY-HOUR MIN FINITE WEIGHT:",
        minimum_finite_weight,
    )

    print(
        "UTCI CITY-YEAR MIN VALID FRACTION:",
        minimum_valid_fraction,
    )

    print(
        "UTCI CITY-YEAR MIN VALID HOURS:",
        minimum_valid_hours,
    )

    print(
        "PILOT ROBUSTNESS:",
        robustness_label,
    )

    print(
        "PROTOCOL STATUS:",
        "FROZEN",
    )

    print("\nOUTPUT:")
    print(OUTPUT_FILE)

    print("\nQA:")
    print(QA_OUTPUT)

    banner(
        "STEP 31 — PASS"
    )


if __name__ == "__main__":
    main()