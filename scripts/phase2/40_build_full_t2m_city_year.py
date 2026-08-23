from pathlib import Path
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 40
#
# BUILD FULL ERA5 T2M CITY-YEAR PANEL
#
# INPUT:
#   Step 39 yearly city-hour T2M parquet files
#
# STUDY:
#   1991-2025
#   JJA
#   1,100 cities
#
# OUTPUT:
#   38,500 city-year rows
#
# PRIMARY STATISTIC:
#   T2M P95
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

PROCESSED_DIR = (
    PHASE2_ROOT
    / "processed"
    / "annual"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)

CITY_FILE = (
    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)

OUTPUT_FILE = (
    PROCESSED_DIR
    / "t2m_full_city_year_1991_2025.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "t2m_full_city_year_qa.parquet"
)

YEAR_SUMMARY_FILE = (
    VALIDATION_DIR
    / "t2m_full_city_year_year_summary.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "t2m_full_city_year_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "t2m_full_city_year_processing_log.json"
)


YEARS = list(
    range(
        1991,
        2026,
    )
)

EXPECTED_CITIES = 1100
EXPECTED_HOURS = 2208
EXPECTED_CITY_YEARS = 38500


T2M_THRESHOLDS = [
    25.0,
    30.0,
    35.0,
    40.0,
]


def banner(text):

    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def write_json_atomic(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            default=str,
        )

    temporary.replace(
        path
    )


def load_identity():

    if not CITY_FILE.exists():

        raise FileNotFoundError(
            CITY_FILE
        )


    cities = pd.read_parquet(
        CITY_FILE
    )


    cities[
        "city_id"
    ] = (
        cities[
            "city_id"
        ]
        .astype(str)
    )


    identity_columns = [

        column
        for column in [

            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "scope_latitude",
            "scope_longitude",

        ]
        if column in cities.columns

    ]


    identity = (
        cities[
            identity_columns
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .copy()
    )


    if (
        identity[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "City identity count mismatch."
        )


    return identity


def validate_input_year(
    df,
    year,
):

    required = {

        "city_id",
        "time",
        "t2m_c",

    }


    missing = (
        required
        -
        set(
            df.columns
        )
    )


    if missing:

        raise RuntimeError(
            f"{year}: missing columns "
            f"{sorted(missing)}"
        )


    expected_rows = (
        EXPECTED_CITIES
        *
        EXPECTED_HOURS
    )


    if len(
        df
    ) != expected_rows:

        raise RuntimeError(
            f"{year}: rows "
            f"{len(df):,} != "
            f"{expected_rows:,}"
        )


    df[
        "city_id"
    ] = (
        df[
            "city_id"
        ]
        .astype(str)
    )


    df[
        "time"
    ] = pd.to_datetime(
        df[
            "time"
        ]
    )


    if (
        df[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{year}: city count mismatch."
        )


    if (
        df[
            "time"
        ].nunique()
        !=
        EXPECTED_HOURS
    ):

        raise RuntimeError(
            f"{year}: hour count mismatch."
        )


    if (
        df[
            "t2m_c"
        ].isna().any()
    ):

        raise RuntimeError(
            f"{year}: missing T2M."
        )


    duplicates = int(
        df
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
            f"{year}: duplicates="
            f"{duplicates}"
        )


def process_year(
    year,
):

    input_file = (
        INPUT_DIR
        /
        (
            f"t2m_city_hour_"
            f"{year}_jja.parquet"
        )
    )


    if not input_file.exists():

        raise FileNotFoundError(
            input_file
        )


    print(
        "\nREADING:",
        input_file.name
    )


    df = pd.read_parquet(
        input_file
    )


    validate_input_year(
        df,
        year,
    )


    grouped = (
        df
        .groupby(
            "city_id",
            sort=False,
        )
    )


    annual = grouped.agg(

        t2m_mean_c=(
            "t2m_c",
            "mean",
        ),

        t2m_median_c=(
            "t2m_c",
            "median",
        ),

        t2m_min_c=(
            "t2m_c",
            "min",
        ),

        t2m_max_c=(
            "t2m_c",
            "max",
        ),

    ).reset_index()


    quantiles = (
        grouped[
            "t2m_c"
        ]
        .quantile(
            [
                0.90,
                0.95,
                0.99,
            ]
        )
        .unstack(
            level=-1
        )
        .reset_index()
        .rename(
            columns={
                0.90:
                    "t2m_p90_c",

                0.95:
                    "t2m_p95_c",

                0.99:
                    "t2m_p99_c",
            }
        )
    )


    annual = annual.merge(
        quantiles,
        on="city_id",
        how="left",
        validate="one_to_one",
    )


    for threshold in T2M_THRESHOLDS:

        column = (
            f"hours_ge_"
            f"{int(threshold)}"
        )


        counts = (
            df.assign(
                exceedance=(
                    df[
                        "t2m_c"
                    ]
                    >=
                    threshold
                )
            )
            .groupby(
                "city_id",
                sort=False,
            )[
                "exceedance"
            ]
            .sum()
            .astype(int)
            .rename(
                column
            )
            .reset_index()
        )


        annual = annual.merge(
            counts,
            on="city_id",
            how="left",
            validate="one_to_one",
        )


    annual[
        "year"
    ] = int(
        year
    )


    annual[
        "valid_hours"
    ] = EXPECTED_HOURS


    annual[
        "missing_hours"
    ] = 0


    annual[
        "valid_fraction"
    ] = 1.0


    annual[
        "qa_pass"
    ] = True


    annual[
        "rank_t2m_p95"
    ] = (
        annual[
            "t2m_p95_c"
        ]
        .rank(
            method="min",
            ascending=False,
        )
    )


    annual[
        "europe_percentile_t2m_p95"
    ] = (
        annual[
            "t2m_p95_c"
        ]
        .rank(
            method="average",
            pct=True,
            ascending=True,
        )
        *
        100.0
    )


    if len(
        annual
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"{year}: expected "
            f"{EXPECTED_CITIES} city-years, "
            f"found {len(annual)}."
        )


    print(
        f"{year}: "
        f"cities={len(annual)} "
        f"| mean="
        f"{annual['t2m_mean_c'].mean():.3f} "
        f"| mean P95="
        f"{annual['t2m_p95_c'].mean():.3f} "
        f"| max="
        f"{annual['t2m_max_c'].max():.3f}"
    )


    return annual


def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 40 — BUILD FULL T2M CITY-YEAR PANEL"
    )


    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    start_time = (
        time.perf_counter()
    )


    run_log = {

        "started_utc":
            utc_now(),

        "years":
            YEARS,

        "expected_city_years":
            EXPECTED_CITY_YEARS,

        "year_records":
            [],

    }


    write_json_atomic(
        RUN_LOG,
        run_log,
    )


    frames = []


    for index, year in enumerate(
        YEARS,
        start=1,
    ):

        banner(
            f"YEAR {index}/{len(YEARS)} — {year}"
        )


        year_start = (
            time.perf_counter()
        )


        annual = process_year(
            year
        )


        frames.append(
            annual
        )


        run_log[
            "year_records"
        ].append(
            {

                "year":
                    year,

                "rows":
                    int(
                        len(
                            annual
                        )
                    ),

                "mean_t2m_c":
                    float(
                        annual[
                            "t2m_mean_c"
                        ].mean()
                    ),

                "mean_t2m_p95_c":
                    float(
                        annual[
                            "t2m_p95_c"
                        ].mean()
                    ),

                "maximum_t2m_c":
                    float(
                        annual[
                            "t2m_max_c"
                        ].max()
                    ),

                "elapsed_seconds":
                    float(
                        time.perf_counter()
                        -
                        year_start
                    ),

            }
        )


        write_json_atomic(
            RUN_LOG,
            run_log,
        )


    panel = pd.concat(
        frames,
        ignore_index=True,
    )


    if len(
        panel
    ) != EXPECTED_CITY_YEARS:

        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_CITY_YEARS:,} rows, "
            f"found {len(panel):,}."
        )


    if (
        panel
        .duplicated(
            [
                "city_id",
                "year",
            ]
        )
        .any()
    ):

        raise RuntimeError(
            "Duplicate city-year rows."
        )


    if (
        panel[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "Final city count mismatch."
        )


    if sorted(
        panel[
            "year"
        ].unique()
    ) != YEARS:

        raise RuntimeError(
            "Year coverage mismatch."
        )


    identity = (
        load_identity()
    )


    panel = panel.merge(
        identity,
        on="city_id",
        how="left",
        validate="many_to_one",
    )


    panel.to_parquet(
        OUTPUT_FILE,
        index=False,
    )


    qa = panel[
        [
            "city_id",
            "year",
            "valid_hours",
            "missing_hours",
            "valid_fraction",
            "qa_pass",
        ]
    ].copy()


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    year_summary = (

        panel
        .groupby(
            "year",
            as_index=False,
        )
        .agg(

            cities=(
                "city_id",
                "nunique",
            ),

            mean_t2m_c=(
                "t2m_mean_c",
                "mean",
            ),

            mean_t2m_p95_c=(
                "t2m_p95_c",
                "mean",
            ),

            maximum_t2m_c=(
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

    )


    year_summary.to_parquet(
        YEAR_SUMMARY_FILE,
        index=False,
    )


    elapsed_seconds = (
        time.perf_counter()
        -
        start_time
    )


    summary = {

        "created_utc":
            utc_now(),

        "study_period":
            "1991-2025",

        "season":
            "JJA",

        "years":
            35,

        "cities":
            EXPECTED_CITIES,

        "city_year_rows":
            int(
                len(
                    panel
                )
            ),

        "expected_city_year_rows":
            EXPECTED_CITY_YEARS,

        "primary_metric":
            "t2m_p95_c",

        "qa_pass_city_years":
            int(
                panel[
                    "qa_pass"
                ].sum()
            ),

        "qa_fail_city_years":
            int(
                (
                    ~panel[
                        "qa_pass"
                    ]
                ).sum()
            ),

        "minimum_t2m_p95_c":
            float(
                panel[
                    "t2m_p95_c"
                ].min()
            ),

        "maximum_t2m_p95_c":
            float(
                panel[
                    "t2m_p95_c"
                ].max()
            ),

        "minimum_t2m_c":
            float(
                panel[
                    "t2m_min_c"
                ].min()
            ),

        "maximum_t2m_c":
            float(
                panel[
                    "t2m_max_c"
                ].max()
            ),

        "elapsed_seconds":
            float(
                elapsed_seconds
            ),

        "overall_pass":
            True,

    }


    write_json_atomic(
        SUMMARY_JSON,
        summary,
    )


    run_log[
        "finished_utc"
    ] = utc_now()

    run_log[
        "elapsed_seconds"
    ] = elapsed_seconds

    run_log[
        "final_rows"
    ] = len(
        panel
    )


    write_json_atomic(
        RUN_LOG,
        run_log,
    )


    banner(
        "T2M FULL CITY-YEAR SUMMARY"
    )


    print(
        "CITY-YEAR ROWS:",
        f"{len(panel):,}"
    )

    print(
        "CITIES:",
        panel[
            "city_id"
        ].nunique()
    )

    print(
        "YEARS:",
        f"{panel['year'].min()}-"
        f"{panel['year'].max()}"
    )

    print(
        "QA PASS:",
        f"{int(panel['qa_pass'].sum()):,}"
    )

    print(
        "QA FAIL:",
        f"{int((~panel['qa_pass']).sum()):,}"
    )


    print(
        "\nT2M P95 RANGE:"
    )

    print(
        round(
            float(
                panel[
                    "t2m_p95_c"
                ].min()
            ),
            3,
        ),
        "to",
        round(
            float(
                panel[
                    "t2m_p95_c"
                ].max()
            ),
            3,
        ),
        "°C",
    )


    print(
        "\nYEAR SUMMARY"
    )

    print(
        "-" * 88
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
        "\nQA:"
    )

    print(
        QA_FILE
    )


    if (
        len(
            panel
        )
        ==
        EXPECTED_CITY_YEARS
        and
        int(
            (
                ~panel[
                    "qa_pass"
                ]
            ).sum()
        )
        ==
        0
    ):

        banner(
            "STEP 40 — PASS"
        )

        print(
            "FULL T2M CITY-YEAR PANEL COMPLETE"
        )

        print(
            "38,500 / 38,500 city-years released."
        )


    else:

        banner(
            "STEP 40 — FAIL"
        )

        raise RuntimeError(
            "T2M city-year panel failed QA."
        )


if __name__ == "__main__":

    main()