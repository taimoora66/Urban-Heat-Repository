from pathlib import Path
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 38
#
# BUILD FULL UTCI CITY-YEAR PANEL
#
# INPUT:
#   Step 37 yearly city-hour Parquet files
#
# STUDY:
#   1991-2025
#   JJA
#   1,100 cities
#
# EXPECTED:
#   35 years
#   ×
#   1,100 cities
#   =
#   38,500 city-year observations
#
# PRIMARY STATISTIC:
#   UTCI P95
#
# CITY-YEAR QA:
#   >= 99% valid JJA hours
#   >= 2,186 valid hours
#
# No interpolation.
# No imputation.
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

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)


POLICY_FILE = (
    CONFIG_DIR
    / "phase2_utci_missing_data_policy.json"
)

PROTOCOL_FILE = (
    CONFIG_DIR
    / "phase2_full_study_protocol.json"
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
    / "utci_full_city_year_1991_2025.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "utci_full_city_year_qa.parquet"
)

YEAR_SUMMARY_FILE = (
    VALIDATION_DIR
    / "utci_full_city_year_year_summary.parquet"
)

RUN_SUMMARY_FILE = (
    VALIDATION_DIR
    / "utci_full_city_year_summary.json"
)

RUN_LOG_FILE = (
    METADATA_DIR
    / "utci_full_city_year_processing_log.json"
)


# ============================================================
# CONSTANTS
# ============================================================

YEARS = list(
    range(
        1991,
        2026,
    )
)

EXPECTED_YEARS = 35
EXPECTED_CITIES = 1100
EXPECTED_HOURS = 2208
EXPECTED_CITY_YEARS = 38500

DEFAULT_MIN_VALID_FRACTION = 0.99
DEFAULT_MIN_VALID_HOURS = 2186


# UTCI thermal-stress thresholds.
#
# These are useful supporting metrics.
# P95 remains the primary ORBIDENSE statistic.

UTCI_THRESHOLDS = [
    26.0,
    32.0,
    38.0,
    46.0,
]


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 88
    )

    print(text)

    print(
        "=" * 88
    )


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def write_json_atomic(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix
        +
        ".tmp"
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


def safe_quantile(series, q):

    values = series.dropna()

    if len(values) == 0:

        return np.nan

    return float(
        values.quantile(
            q
        )
    )


# ============================================================
# LOAD FROZEN POLICY
# ============================================================

def load_policy():

    if not POLICY_FILE.exists():

        raise FileNotFoundError(
            POLICY_FILE
        )


    policy = read_json(
        POLICY_FILE
    )


    year_policy = policy[
        "city_year_policy"
    ]


    expected_hours = int(
        year_policy.get(
            "expected_hours",
            EXPECTED_HOURS,
        )
    )


    minimum_valid_fraction = float(
        year_policy.get(
            "minimum_valid_fraction",
            DEFAULT_MIN_VALID_FRACTION,
        )
    )


    minimum_valid_hours = int(
        year_policy.get(
            "minimum_valid_hours",
            DEFAULT_MIN_VALID_HOURS,
        )
    )


    if expected_hours != EXPECTED_HOURS:

        raise RuntimeError(
            "Frozen city-year expected hours "
            f"{expected_hours} != {EXPECTED_HOURS}."
        )


    return (
        expected_hours,
        minimum_valid_fraction,
        minimum_valid_hours,
    )


# ============================================================
# LOAD CITY IDENTITY
# ============================================================

def load_city_identity():

    if not CITY_FILE.exists():

        raise FileNotFoundError(
            CITY_FILE
        )


    cities = pd.read_parquet(
        CITY_FILE
    )


    if "city_id" not in cities.columns:

        raise RuntimeError(
            "City file missing city_id."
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
        for column
        in [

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
            f"Expected {EXPECTED_CITIES} city identities, "
            f"found "
            f"{identity['city_id'].nunique()}."
        )


    return identity


# ============================================================
# VALIDATE INPUT YEAR
# ============================================================

def validate_input_year(
    df,
    year,
):

    required_columns = {

        "city_id",
        "time",
        "utci_c",
        "finite_weight",
        "qa_pass",

    }


    missing_columns = (
        required_columns
        -
        set(
            df.columns
        )
    )


    if missing_columns:

        raise RuntimeError(
            f"{year}: missing columns "
            f"{sorted(missing_columns)}"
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
            f"{year}: duplicate city-hours = "
            f"{duplicates}"
        )


    expected_start = pd.Timestamp(
        f"{year}-06-01T00:00:00"
    )

    expected_end = pd.Timestamp(
        f"{year}-08-31T23:00:00"
    )


    if (
        df[
            "time"
        ].min()
        !=
        expected_start
        or
        df[
            "time"
        ].max()
        !=
        expected_end
    ):

        raise RuntimeError(
            f"{year}: temporal coverage mismatch."
        )


# ============================================================
# PROCESS ONE YEAR
# ============================================================

def process_year(
    year,
    minimum_valid_fraction,
    minimum_valid_hours,
):

    input_file = (
        INPUT_DIR
        /
        (
            f"utci_city_hour_"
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


    # ========================================================
    # BASIC COVERAGE
    # ========================================================

    df[
        "is_valid_utci"
    ] = (
        df[
            "utci_c"
        ]
        .notna()
    )


    grouped = (
        df
        .groupby(
            "city_id",
            sort=False,
        )
    )


    # ========================================================
    # CORE DISTRIBUTION METRICS
    # ========================================================

    annual = grouped.agg(

        valid_hours=(
            "is_valid_utci",
            "sum",
        ),

        missing_hours=(
            "is_valid_utci",
            lambda x:
                int(
                    len(x)
                    -
                    x.sum()
                ),
        ),

        utci_mean_c=(
            "utci_c",
            "mean",
        ),

        utci_median_c=(
            "utci_c",
            "median",
        ),

        utci_min_c=(
            "utci_c",
            "min",
        ),

        utci_max_c=(
            "utci_c",
            "max",
        ),

        minimum_finite_weight=(
            "finite_weight",
            "min",
        ),

        mean_finite_weight=(
            "finite_weight",
            "mean",
        ),

    ).reset_index()


    # ========================================================
    # QUANTILES
    # ========================================================

    quantiles = (
        grouped[
            "utci_c"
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
    )


    quantiles = quantiles.rename(
        columns={
            0.90:
                "utci_p90_c",

            0.95:
                "utci_p95_c",

            0.99:
                "utci_p99_c",
        }
    )


    annual = annual.merge(
        quantiles,
        on="city_id",
        how="left",
        validate="one_to_one",
    )


    # ========================================================
    # EXCEEDANCE HOURS
    # ========================================================

    for threshold in UTCI_THRESHOLDS:

        column = (
            f"hours_utci_ge_"
            f"{int(threshold)}"
        )


        counts = (
            df.assign(
                exceedance=(
                    df[
                        "utci_c"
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


    # ========================================================
    # COVERAGE QA
    # ========================================================

    annual[
        "valid_fraction"
    ] = (
        annual[
            "valid_hours"
        ]
        /
        EXPECTED_HOURS
    )


    annual[
        "qa_pass"
    ] = (
        (
            annual[
                "valid_hours"
            ]
            >=
            minimum_valid_hours
        )
        &
        (
            annual[
                "valid_fraction"
            ]
            >=
            minimum_valid_fraction
        )
    )


    annual[
        "year"
    ] = int(
        year
    )


    # ========================================================
    # SCIENTIFIC RELEASE RULE
    # ========================================================
    #
    # If a city-year fails the frozen coverage rule,
    # analytical UTCI statistics should not be released.
    #
    # Coverage fields remain available for auditing.

    metric_columns = [

        "utci_mean_c",
        "utci_median_c",
        "utci_min_c",
        "utci_max_c",
        "utci_p90_c",
        "utci_p95_c",
        "utci_p99_c",
        "hours_utci_ge_26",
        "hours_utci_ge_32",
        "hours_utci_ge_38",
        "hours_utci_ge_46",

    ]


    fail_mask = (
        ~annual[
            "qa_pass"
        ]
    )


    for column in metric_columns:

        annual.loc[
            fail_mask,
            column,
        ] = np.nan


    # ========================================================
    # RANKING / PERCENTILES
    # ========================================================
    #
    # Higher P95 = greater thermal stress.
    #
    # Rank 1 therefore represents the highest P95
    # in Europe for that year.

    annual[
        "rank_utci_p95"
    ] = (
        annual[
            "utci_p95_c"
        ]
        .rank(
            method="min",
            ascending=False,
            na_option="bottom",
        )
    )


    annual.loc[
        annual[
            "utci_p95_c"
        ].isna(),
        "rank_utci_p95",
    ] = np.nan


    annual[
        "europe_percentile_utci_p95"
    ] = (
        annual[
            "utci_p95_c"
        ]
        .rank(
            method="average",
            pct=True,
            ascending=True,
        )
        *
        100.0
    )


    # ========================================================
    # FINAL YEAR QA
    # ========================================================

    if len(
        annual
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"{year}: city-year rows "
            f"{len(annual)} != "
            f"{EXPECTED_CITIES}"
        )


    if (
        annual[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{year}: duplicate/missing cities."
        )


    if not (
        annual[
            "valid_hours"
        ]
        +
        annual[
            "missing_hours"
        ]
        ==
        EXPECTED_HOURS
    ).all():

        raise RuntimeError(
            f"{year}: valid + missing hours "
            "do not equal expected hours."
        )


    # Reorder important fields.

    first_columns = [

        "city_id",
        "year",

        "valid_hours",
        "missing_hours",
        "valid_fraction",
        "qa_pass",

        "utci_mean_c",
        "utci_median_c",
        "utci_p90_c",
        "utci_p95_c",
        "utci_p99_c",
        "utci_min_c",
        "utci_max_c",

        "hours_utci_ge_26",
        "hours_utci_ge_32",
        "hours_utci_ge_38",
        "hours_utci_ge_46",

        "rank_utci_p95",
        "europe_percentile_utci_p95",

        "minimum_finite_weight",
        "mean_finite_weight",

    ]


    remaining_columns = [

        c
        for c in annual.columns
        if c not in first_columns

    ]


    annual = annual[
        first_columns
        +
        remaining_columns
    ]


    print(
        f"{year}: "
        f"cities={len(annual)} "
        f"| QA pass="
        f"{int(annual['qa_pass'].sum())} "
        f"| QA fail="
        f"{int((~annual['qa_pass']).sum())} "
        f"| min valid hours="
        f"{int(annual['valid_hours'].min())} "
        f"| max missing="
        f"{int(annual['missing_hours'].max())}"
    )


    return annual


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 38 — BUILD FULL UTCI CITY-YEAR PANEL"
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


    # ========================================================
    # LOAD FROZEN POLICY
    # ========================================================

    (
        expected_hours,
        minimum_valid_fraction,
        minimum_valid_hours,
    ) = load_policy()


    print(
        "\nFROZEN CITY-YEAR POLICY"
    )

    print(
        "-" * 88
    )

    print(
        "EXPECTED HOURS:",
        expected_hours
    )

    print(
        "MIN VALID FRACTION:",
        minimum_valid_fraction
    )

    print(
        "MIN VALID HOURS:",
        minimum_valid_hours
    )


    # ========================================================
    # INPUT INVENTORY
    # ========================================================

    input_files = [

        INPUT_DIR
        /
        (
            f"utci_city_hour_"
            f"{year}_jja.parquet"
        )

        for year
        in YEARS

    ]


    missing_inputs = [

        path
        for path
        in input_files
        if not path.exists()

    ]


    if missing_inputs:

        raise FileNotFoundError(
            "Missing Step-37 yearly inputs:\n"
            +
            "\n".join(
                str(path)
                for path
                in missing_inputs
            )
        )


    print(
        "\nYEARLY INPUT FILES:",
        len(
            input_files
        )
    )


    # ========================================================
    # PROCESS
    # ========================================================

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

        "minimum_valid_fraction":
            minimum_valid_fraction,

        "minimum_valid_hours":
            minimum_valid_hours,

        "year_records":
            [],

    }


    write_json_atomic(
        RUN_LOG_FILE,
        run_log,
    )


    annual_frames = []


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

            year=year,

            minimum_valid_fraction=(
                minimum_valid_fraction
            ),

            minimum_valid_hours=(
                minimum_valid_hours
            ),

        )


        annual_frames.append(
            annual
        )


        year_seconds = (
            time.perf_counter()
            -
            year_start
        )


        run_log[
            "year_records"
        ].append(
            {

                "year":
                    year,

                "rows":
                    len(
                        annual
                    ),

                "qa_pass":
                    int(
                        annual[
                            "qa_pass"
                        ].sum()
                    ),

                "qa_fail":
                    int(
                        (
                            ~annual[
                                "qa_pass"
                            ]
                        ).sum()
                    ),

                "minimum_valid_hours":
                    int(
                        annual[
                            "valid_hours"
                        ].min()
                    ),

                "maximum_missing_hours":
                    int(
                        annual[
                            "missing_hours"
                        ].max()
                    ),

                "elapsed_seconds":
                    float(
                        year_seconds
                    ),

            }
        )


        write_json_atomic(
            RUN_LOG_FILE,
            run_log,
        )


    # ========================================================
    # COMBINE 35 YEARS
    # ========================================================

    panel = pd.concat(
        annual_frames,
        ignore_index=True,
    )


    if len(
        panel
    ) != EXPECTED_CITY_YEARS:

        raise RuntimeError(
            f"Expected "
            f"{EXPECTED_CITY_YEARS:,} city-years, "
            f"found {len(panel):,}."
        )


    if (
        panel[
            [
                "city_id",
                "year",
            ]
        ]
        .duplicated()
        .any()
    ):

        raise RuntimeError(
            "Duplicate city-year records."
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
            "Final year coverage mismatch."
        )


    # ========================================================
    # ADD IDENTITY
    # ========================================================

    identity = (
        load_city_identity()
    )


    panel = panel.merge(
        identity,
        on="city_id",
        how="left",
        validate="many_to_one",
    )


    # ========================================================
    # GLOBAL QA
    # ========================================================

    qa_pass_count = int(
        panel[
            "qa_pass"
        ].sum()
    )


    qa_fail_count = int(
        (
            ~panel[
                "qa_pass"
            ]
        ).sum()
    )


    minimum_valid_hours_observed = int(
        panel[
            "valid_hours"
        ].min()
    )


    maximum_missing_hours_observed = int(
        panel[
            "missing_hours"
        ].max()
    )


    # ========================================================
    # WRITE OUTPUT
    # ========================================================

    panel.to_parquet(
        OUTPUT_FILE,
        index=False,
    )


    # ========================================================
    # QA TABLE
    # ========================================================

    qa_columns = [

        "city_id",
        "year",

        "valid_hours",
        "missing_hours",
        "valid_fraction",
        "qa_pass",

        "minimum_finite_weight",
        "mean_finite_weight",

    ]


    qa = panel[
        qa_columns
    ].copy()


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    # ========================================================
    # YEAR SUMMARY
    # ========================================================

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

            qa_pass=(
                "qa_pass",
                "sum",
            ),

            minimum_valid_hours=(
                "valid_hours",
                "min",
            ),

            maximum_missing_hours=(
                "missing_hours",
                "max",
            ),

            mean_utci_c=(
                "utci_mean_c",
                "mean",
            ),

            mean_utci_p95_c=(
                "utci_p95_c",
                "mean",
            ),

            maximum_utci_c=(
                "utci_max_c",
                "max",
            ),

            mean_hours_utci_ge_26=(
                "hours_utci_ge_26",
                "mean",
            ),

            mean_hours_utci_ge_32=(
                "hours_utci_ge_32",
                "mean",
            ),

        )

    )


    year_summary[
        "qa_fail"
    ] = (
        year_summary[
            "cities"
        ]
        -
        year_summary[
            "qa_pass"
        ]
    )


    year_summary.to_parquet(
        YEAR_SUMMARY_FILE,
        index=False,
    )


    # ========================================================
    # SUMMARY JSON
    # ========================================================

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
            len(
                YEARS
            ),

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
            "utci_p95_c",

        "minimum_valid_fraction":
            minimum_valid_fraction,

        "minimum_valid_hours":
            minimum_valid_hours,

        "qa_pass_city_years":
            qa_pass_count,

        "qa_fail_city_years":
            qa_fail_count,

        "minimum_valid_hours_observed":
            minimum_valid_hours_observed,

        "maximum_missing_hours_observed":
            maximum_missing_hours_observed,

        "minimum_utci_p95_c":
            float(
                panel[
                    "utci_p95_c"
                ].min()
            ),

        "maximum_utci_p95_c":
            float(
                panel[
                    "utci_p95_c"
                ].max()
            ),

        "minimum_utci_c":
            float(
                panel[
                    "utci_min_c"
                ].min()
            ),

        "maximum_utci_c":
            float(
                panel[
                    "utci_max_c"
                ].max()
            ),

        "elapsed_seconds":
            float(
                elapsed_seconds
            ),

        "output_file":
            str(
                OUTPUT_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),

        "overall_pass":
            (
                len(
                    panel
                )
                ==
                EXPECTED_CITY_YEARS
                and
                qa_fail_count
                ==
                0
            ),

    }


    write_json_atomic(
        RUN_SUMMARY_FILE,
        summary,
    )


    run_log[
        "finished_utc"
    ] = utc_now()

    run_log[
        "elapsed_seconds"
    ] = elapsed_seconds

    run_log[
        "final_city_year_rows"
    ] = len(
        panel
    )

    run_log[
        "qa_pass_city_years"
    ] = qa_pass_count

    run_log[
        "qa_fail_city_years"
    ] = qa_fail_count


    write_json_atomic(
        RUN_LOG_FILE,
        run_log,
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "UTCI FULL CITY-YEAR SUMMARY"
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
        f"{qa_pass_count:,}"
    )

    print(
        "QA FAIL:",
        f"{qa_fail_count:,}"
    )

    print(
        "MIN VALID HOURS:",
        minimum_valid_hours_observed
    )

    print(
        "MAX MISSING HOURS:",
        maximum_missing_hours_observed
    )


    print(
        "\nUTCI P95 RANGE:"
    )

    print(
        round(
            float(
                panel[
                    "utci_p95_c"
                ].min()
            ),
            3,
        ),
        "to",
        round(
            float(
                panel[
                    "utci_p95_c"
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


    print(
        "\nYEAR SUMMARY:"
    )

    print(
        YEAR_SUMMARY_FILE
    )


    print(
        "\nSUMMARY JSON:"
    )

    print(
        RUN_SUMMARY_FILE
    )


    if (
        len(
            panel
        )
        ==
        EXPECTED_CITY_YEARS
        and
        qa_fail_count
        ==
        0
    ):

        banner(
            "STEP 38 — PASS"
        )

        print(
            "FULL UTCI CITY-YEAR PANEL COMPLETE"
        )

        print(
            "38,500 / 38,500 city-years released."
        )


    else:

        banner(
            "STEP 38 — REVIEW REQUIRED"
        )

        print(
            "Structural processing completed, "
            "but one or more city-years failed "
            "the frozen coverage criterion."
        )


if __name__ == "__main__":

    main()