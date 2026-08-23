from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 26
#
# BUILD ERA5 T2M PILOT CITY-YEAR DATASET
#
# INPUT:
#   city × hour T2m for:
#   1991, 2005, 2020
#
# OUTPUT:
#   exactly 1,100 × 3 = 3,300 city-year rows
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
    / "t2m"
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


OUTPUT_FILE = (
    OUTPUT_DIR
    / "t2m_pilot_city_year_1991_2005_2020.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "t2m_pilot_city_year_qa.parquet"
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

EXPECTED_ROWS = (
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
    values,
    q,
):

    values = (
        pd.to_numeric(
            values,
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
        "STEP 26 — BUILD T2M PILOT CITY-YEAR"
    )


    frames = []


    # ========================================================
    # LOAD YEARS
    # ========================================================

    for year in PILOT_YEARS:

        path = (
            INPUT_DIR
            / f"t2m_city_hour_{year}_jja.parquet"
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


        expected_year_rows = (
            EXPECTED_CITIES
            *
            EXPECTED_HOURS
        )


        if len(frame) != expected_year_rows:

            raise RuntimeError(
                f"{year}: expected "
                f"{expected_year_rows} rows, "
                f"found {len(frame)}."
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
                f"{year}: incorrect city count."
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
                f"{year}: incorrect timestamp count."
            )


        duplicates = int(
            frame
            .duplicated(
                [
                    "city_id",
                    "time",
                ]
            )
            .sum()
        )


        if duplicates != 0:

            raise RuntimeError(
                f"{year}: duplicate city-hours "
                f"{duplicates}."
            )


        if (
            frame[
                "t2m_c"
            ]
            .isna()
            .any()
        ):

            raise RuntimeError(
                f"{year}: missing city-hour T2m values."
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
    ] = (
        pd.to_numeric(
            hourly[
                "year"
            ],
            errors="raise",
        )
        .astype(int)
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
    # AGGREGATE CITY × YEAR
    # ========================================================

    records = []


    groups = hourly.groupby(
        [
            "city_id",
            "year",
        ],
        sort=True,
    )


    print(
        "\nCITY-YEAR GROUPS:",
        groups.ngroups,
    )


    for (
        city_id,
        year
    ), group in groups:

        group = group.sort_values(
            "time"
        )


        if len(
            group
        ) != EXPECTED_HOURS:

            raise RuntimeError(
                f"{city_id} {year}: "
                f"expected {EXPECTED_HOURS} hours, "
                f"found {len(group)}."
            )


        values = pd.to_numeric(
            group[
                "t2m_c"
            ],
            errors="raise",
        )


        valid_hours = int(
            values.notna().sum()
        )


        missing_hours = (
            EXPECTED_HOURS
            -
            valid_hours
        )


        if missing_hours != 0:

            raise RuntimeError(
                f"{city_id} {year}: "
                f"{missing_hours} missing T2m hours."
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
                (
                    valid_hours
                    /
                    EXPECTED_HOURS
                ),

            "t2m_mean_c":
                float(
                    values.mean()
                ),

            "t2m_median_c":
                float(
                    values.median()
                ),

            "t2m_p90_c":
                percentile(
                    values,
                    90,
                ),

            "t2m_p95_c":
                percentile(
                    values,
                    95,
                ),

            "t2m_p99_c":
                percentile(
                    values,
                    99,
                ),

            "t2m_max_c":
                float(
                    values.max()
                ),

            "t2m_min_c":
                float(
                    values.min()
                ),

            "hours_ge_25":
                int(
                    (
                        values
                        >=
                        25.0
                    )
                    .sum()
                ),

            "hours_ge_30":
                int(
                    (
                        values
                        >=
                        30.0
                    )
                    .sum()
                ),

            "hours_ge_35":
                int(
                    (
                        values
                        >=
                        35.0
                    )
                    .sum()
                ),

            "hours_ge_40":
                int(
                    (
                        values
                        >=
                        40.0
                    )
                    .sum()
                ),

            "qa_pass":
                True,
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
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_ROWS} rows, "
            f"found {len(annual)}."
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
            f"{duplicates}."
        )


    for year in PILOT_YEARS:

        year_count = (
            annual.loc[
                annual[
                    "year"
                ]
                ==
                year,
                "city_id",
            ]
            .nunique()
        )


        if year_count != EXPECTED_CITIES:

            raise RuntimeError(
                f"{year}: expected "
                f"{EXPECTED_CITIES} cities, "
                f"found {year_count}."
            )


    # ========================================================
    # PHYSICAL QA
    # ========================================================

    if (
        annual[
            "t2m_min_c"
        ]
        .min()
        <
        -80
    ):

        raise RuntimeError(
            "Implausibly low annual T2m."
        )


    if (
        annual[
            "t2m_max_c"
        ]
        .max()
        >
        65
    ):

        raise RuntimeError(
            "Implausibly high annual T2m."
        )


    if (
        annual[
            "t2m_p95_c"
        ]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "Missing T2m P95 in QA-passing city-year."
        )


    # ========================================================
    # WRITE OUTPUTS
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


    qa = (
        annual[
            [
                "city_id",
                "year",
                "expected_hours",
                "valid_hours",
                "missing_hours",
                "valid_fraction",
                "qa_pass",
            ]
        ]
        .copy()
    )


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "T2M PILOT CITY-YEAR SUMMARY"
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
        "\nT2M P95 RANGE:"
    )

    print(
        round(
            float(
                annual[
                    "t2m_p95_c"
                ]
                .min()
            ),
            3,
        ),
        "to",
        round(
            float(
                annual[
                    "t2m_p95_c"
                ]
                .max()
            ),
            3,
        ),
        "°C",
    )


    print(
        "\nT2M MAX RANGE:"
    )

    print(
        round(
            float(
                annual[
                    "t2m_max_c"
                ]
                .min()
            ),
            3,
        ),
        "to",
        round(
            float(
                annual[
                    "t2m_max_c"
                ]
                .max()
            ),
            3,
        ),
        "°C",
    )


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

            mean_t2m=(
                "t2m_mean_c",
                "mean",
            ),

            mean_p95=(
                "t2m_p95_c",
                "mean",
            ),

            max_t2m=(
                "t2m_max_c",
                "max",
            ),

            mean_hours_ge_30=(
                "hours_ge_30",
                "mean",
            ),

            mean_hours_ge_35=(
                "hours_ge_35",
                "mean",
            ),
        )
        .reset_index()
    )


    print(
        "\nYEAR SUMMARY"
    )

    print("-" * 80)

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
        "STEP 26 — PASS"
    )


if __name__ == "__main__":

    main()