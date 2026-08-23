from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 23
#
# AGGREGATE UTCI PILOT:
# CITY × HOUR  ->  CITY × JJA YEAR
#
# PILOT YEARS:
# 1991
# 2005
# 2020
# ============================================================


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

INPUT_DIR = (
    PHASE2_ROOT
    / "interim"
    / "utci"
    / "city_hour"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "processed"
    / "annual"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)


POLICY_FILE = (
    CONFIG_DIR
    / "phase2_utci_missing_data_policy.json"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "utci_pilot_city_year_1991_2005_2020.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "utci_pilot_city_year_qa.parquet"
)


# ============================================================
# EXPECTATIONS
# ============================================================

PILOT_YEARS = [
    1991,
    2005,
    2020,
]

EXPECTED_CITIES = 1100

EXPECTED_HOURS = 2208

EXPECTED_CITY_YEAR_ROWS = (
    EXPECTED_CITIES
    *
    len(PILOT_YEARS)
)


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def percentile(
    series,
    q,
):

    values = (
        pd.to_numeric(
            series,
            errors="coerce",
        )
        .dropna()
        .to_numpy()
    )


    if values.size == 0:

        return np.nan


    return float(
        np.percentile(
            values,
            q,
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 23 — BUILD UTCI PILOT CITY-YEAR"
    )


    if not POLICY_FILE.exists():

        raise FileNotFoundError(
            POLICY_FILE
        )


    with POLICY_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        policy = json.load(
            file
        )


    minimum_valid_hours = int(
        policy[
            "city_year_policy"
        ][
            "minimum_valid_hours"
        ]
    )


    minimum_valid_fraction = float(
        policy[
            "city_year_policy"
        ][
            "minimum_valid_fraction"
        ]
    )


    print(
        "\nMINIMUM VALID HOURS:",
        minimum_valid_hours,
    )

    print(
        "MINIMUM VALID FRACTION:",
        minimum_valid_fraction,
    )


    # ========================================================
    # LOAD HOURLY PILOT FILES
    # ========================================================

    frames = []


    for year in PILOT_YEARS:

        path = (
            INPUT_DIR
            / f"utci_city_hour_{year}_jja.parquet"
        )


        if not path.exists():

            raise FileNotFoundError(
                path
            )


        print(
            "\nREADING:",
            path.name,
        )


        frame = pd.read_parquet(
            path
        )


        if len(frame) != (
            EXPECTED_CITIES
            *
            EXPECTED_HOURS
        ):

            raise RuntimeError(
                f"{year}: unexpected hourly row count "
                f"{len(frame)}"
            )


        if (
            frame[
                "city_id"
            ]
            .nunique()
            !=
            EXPECTED_CITIES
        ):

            raise RuntimeError(
                f"{year}: expected "
                f"{EXPECTED_CITIES} cities."
            )


        if (
            frame[
                "time"
            ]
            .nunique()
            !=
            EXPECTED_HOURS
        ):

            raise RuntimeError(
                f"{year}: expected "
                f"{EXPECTED_HOURS} timestamps."
            )


        duplicate_count = int(
            frame
            .duplicated(
                [
                    "city_id",
                    "time",
                ]
            )
            .sum()
        )


        if duplicate_count != 0:

            raise RuntimeError(
                f"{year}: duplicate city-hours "
                f"{duplicate_count}"
            )


        frames.append(
            frame
        )


    hourly = pd.concat(
        frames,
        ignore_index=True,
    )


    hourly[
        "city_id"
    ] = (
        hourly[
            "city_id"
        ]
        .astype(str)
    )


    hourly[
        "year"
    ] = pd.to_numeric(
        hourly[
            "year"
        ],
        errors="raise",
    ).astype(
        int
    )


    # ========================================================
    # IDENTITY COLUMNS
    # ========================================================

    identity_candidates = [
        "city_name",
        "country",
        "un_m49_subregion",
    ]


    identity_columns = [
        column
        for column
        in identity_candidates
        if column in hourly.columns
    ]


    # ========================================================
    # AGGREGATION
    # ========================================================

    records = []


    grouped = hourly.groupby(
        [
            "city_id",
            "year",
        ],
        sort=True,
    )


    print(
        "\nCITY-YEAR GROUPS:",
        grouped.ngroups,
    )


    for (
        city_id,
        year
    ), group in grouped:

        group = group.sort_values(
            "time"
        )


        if len(
            group
        ) != EXPECTED_HOURS:

            raise RuntimeError(
                f"{city_id} {year}: "
                f"expected {EXPECTED_HOURS} rows, "
                f"found {len(group)}"
            )


        values = pd.to_numeric(
            group[
                "utci_c"
            ],
            errors="coerce",
        )


        valid_mask = values.notna()


        valid_hours = int(
            valid_mask.sum()
        )


        missing_hours = int(
            EXPECTED_HOURS
            -
            valid_hours
        )


        valid_fraction = (
            valid_hours
            /
            EXPECTED_HOURS
        )


        qa_pass = (
            valid_hours
            >=
            minimum_valid_hours
        )


        finite_values = (
            values[
                valid_mask
            ]
        )


        if qa_pass:

            utci_mean = float(
                finite_values.mean()
            )

            utci_median = float(
                finite_values.median()
            )

            utci_p90 = percentile(
                finite_values,
                90,
            )

            utci_p95 = percentile(
                finite_values,
                95,
            )

            utci_p99 = percentile(
                finite_values,
                99,
            )

            utci_max = float(
                finite_values.max()
            )


            hours_ge_26 = int(
                (
                    finite_values
                    >=
                    26.0
                )
                .sum()
            )


            hours_ge_32 = int(
                (
                    finite_values
                    >=
                    32.0
                )
                .sum()
            )


            hours_ge_38 = int(
                (
                    finite_values
                    >=
                    38.0
                )
                .sum()
            )


        else:

            utci_mean = np.nan
            utci_median = np.nan

            utci_p90 = np.nan
            utci_p95 = np.nan
            utci_p99 = np.nan

            utci_max = np.nan

            hours_ge_26 = np.nan
            hours_ge_32 = np.nan
            hours_ge_38 = np.nan


        finite_weight = pd.to_numeric(
            group[
                "finite_weight"
            ],
            errors="coerce",
        )


        record = {

            "city_id":
                city_id,

            "year":
                int(
                    year
                ),

            "expected_hours":
                EXPECTED_HOURS,

            "valid_hours":
                valid_hours,

            "missing_hours":
                missing_hours,

            "valid_fraction":
                valid_fraction,

            "minimum_finite_weight":
                float(
                    finite_weight.min()
                ),

            "mean_finite_weight":
                float(
                    finite_weight.mean()
                ),

            "hours_below_0_95_weight":
                int(
                    (
                        finite_weight
                        <
                        0.95
                    )
                    .sum()
                ),

            "utci_mean_c":
                utci_mean,

            "utci_median_c":
                utci_median,

            "utci_p90_c":
                utci_p90,

            "utci_p95_c":
                utci_p95,

            "utci_p99_c":
                utci_p99,

            "utci_max_c":
                utci_max,

            "utci_hours_ge_26":
                hours_ge_26,

            "utci_hours_ge_32":
                hours_ge_32,

            "utci_hours_ge_38":
                hours_ge_38,

            "qa_pass":
                bool(
                    qa_pass
                ),
        }


        for column in identity_columns:

            non_null = (
                group[
                    column
                ]
                .dropna()
            )


            record[
                column
            ] = (
                non_null.iloc[
                    0
                ]
                if not non_null.empty
                else None
            )


        records.append(
            record
        )


    annual = pd.DataFrame(
        records
    )


    # ========================================================
    # STRUCTURAL QA
    # ========================================================

    if len(
        annual
    ) != EXPECTED_CITY_YEAR_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_CITY_YEAR_ROWS} "
            f"city-year rows but found {len(annual)}."
        )


    duplicates = int(
        annual
        .duplicated(
            [
                "city_id",
                "year",
            ]
        )
        .sum()
    )


    if duplicates != 0:

        raise RuntimeError(
            f"Duplicate city-years: "
            f"{duplicates}"
        )


    year_counts = (
        annual
        .groupby(
            "year"
        )[
            "city_id"
        ]
        .nunique()
    )


    for year in PILOT_YEARS:

        if int(
            year_counts.get(
                year,
                0,
            )
        ) != EXPECTED_CITIES:

            raise RuntimeError(
                f"{year}: incorrect city count."
            )


    # ========================================================
    # PHYSICAL QA
    # ========================================================

    valid_annual = annual[
        annual[
            "qa_pass"
        ]
    ]


    if (
        valid_annual[
            "utci_min_c"
        ]
        if "utci_min_c"
        in valid_annual.columns
        else pd.Series(
            dtype=float
        )
    ).size:

        pass


    if (
        valid_annual[
            "utci_p95_c"
        ]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "QA-passing city-years contain missing P95."
        )


    if (
        valid_annual[
            "utci_max_c"
        ]
        .max()
        >
        60
    ):

        raise RuntimeError(
            "Implausibly high UTCI maximum."
        )


    if (
        valid_annual[
            "utci_mean_c"
        ]
        .min()
        <
        -50
    ):

        raise RuntimeError(
            "Implausibly low UTCI mean."
        )


    # ========================================================
    # OUTPUTS
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    annual.to_parquet(
        OUTPUT_FILE,
        index=False,
    )


    qa_table = (
        annual[
            [
                "city_id",
                "year",
                "expected_hours",
                "valid_hours",
                "missing_hours",
                "valid_fraction",
                "minimum_finite_weight",
                "mean_finite_weight",
                "hours_below_0_95_weight",
                "qa_pass",
            ]
        ]
        .copy()
    )


    qa_table.to_parquet(
        QA_FILE,
        index=False,
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "UTCI PILOT CITY-YEAR SUMMARY"
    )


    print(
        "ROWS:",
        len(
            annual
        ),
    )


    print(
        "CITIES:",
        annual[
            "city_id"
        ]
        .nunique(),
    )


    print(
        "YEARS:",
        sorted(
            annual[
                "year"
            ]
            .unique()
            .tolist()
        ),
    )


    print(
        "QA PASS:",
        int(
            annual[
                "qa_pass"
            ]
            .sum()
        ),
    )


    print(
        "QA FAIL:",
        int(
            (
                ~annual[
                    "qa_pass"
                ]
            )
            .sum()
        ),
    )


    print(
        "MIN VALID HOURS:",
        int(
            annual[
                "valid_hours"
            ]
            .min()
        ),
    )


    print(
        "MAX MISSING HOURS:",
        int(
            annual[
                "missing_hours"
            ]
            .max()
        ),
    )


    print(
        "\nUTCI P95 RANGE:"
    )

    print(
        round(
            float(
                valid_annual[
                    "utci_p95_c"
                ]
                .min()
            ),
            3,
        ),
        "to",
        round(
            float(
                valid_annual[
                    "utci_p95_c"
                ]
                .max()
            ),
            3,
        ),
        "°C",
    )


    print(
        "\nUTCI MAX RANGE:"
    )

    print(
        round(
            float(
                valid_annual[
                    "utci_max_c"
                ]
                .min()
            ),
            3,
        ),
        "to",
        round(
            float(
                valid_annual[
                    "utci_max_c"
                ]
                .max()
            ),
            3,
        ),
        "°C",
    )


    print(
        "\nYEAR SUMMARY"
    )

    print("-" * 80)


    year_summary = (
        annual
        .groupby(
            "year"
        )
        .agg(

            cities=(
                "city_id",
                "nunique",
            ),

            qa_pass=(
                "qa_pass",
                "sum",
            ),

            min_valid_hours=(
                "valid_hours",
                "min",
            ),

            max_missing_hours=(
                "missing_hours",
                "max",
            ),

            mean_utci=(
                "utci_mean_c",
                "mean",
            ),

            mean_p95=(
                "utci_p95_c",
                "mean",
            ),

            max_utci=(
                "utci_max_c",
                "max",
            ),
        )
        .reset_index()
    )


    print(
        year_summary.to_string(
            index=False
        )
    )


    print(
        "\nOUTPUT:"
    )

    print(
        OUTPUT_FILE
    )


    print(
        "\nQA OUTPUT:"
    )

    print(
        QA_FILE
    )


    banner(
        "STEP 23 — PASS"
    )


if __name__ == "__main__":

    main()