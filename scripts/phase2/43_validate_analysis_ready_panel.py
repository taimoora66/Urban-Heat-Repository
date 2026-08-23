from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 43
#
# VALIDATE FINAL ANALYSIS-READY MULTIMETRIC PANEL
#
# PURPOSE:
#   Freeze a comprehensive pre-analysis QA layer before:
#   - trend estimation
#   - metric divergence analysis
#   - rank mobility
#   - regional analysis
#   - trajectory classification
#
# THIS STEP DOES NOT ALTER THE ANALYTICAL DATA.
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

INPUT_FILE = (
    PHASE2_ROOT
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


SUMMARY_FILE = (
    VALIDATION_DIR
    / "phase2_analysis_ready_summary.json"
)

YEAR_DIAGNOSTICS_FILE = (
    VALIDATION_DIR
    / "phase2_analysis_ready_year_diagnostics.parquet"
)

CITY_DIAGNOSTICS_FILE = (
    VALIDATION_DIR
    / "phase2_analysis_ready_city_diagnostics.parquet"
)

OUTLIER_FILE = (
    VALIDATION_DIR
    / "phase2_analysis_ready_outliers.parquet"
)

CORRELATION_FILE = (
    VALIDATION_DIR
    / "phase2_analysis_ready_correlations.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_analysis_ready_qa.parquet"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_analysis_ready_validation_log.json"
)


EXPECTED_ROWS = 38500
EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35

YEARS = list(
    range(
        1991,
        2026,
    )
)

PRIMARY_METRICS = [
    "utci_p95_c",
    "t2m_p95_c",
    "night_tmean_p95_c",
]

PERCENTILE_COLUMNS = [
    "utci_percentile",
    "t2m_percentile",
    "night_percentile",
]

RANK_COLUMNS = [
    "utci_rank",
    "t2m_rank",
    "night_rank",
]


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


def required_column_check(
    df,
):

    required = {

        "city_id",
        "year",

        "utci_p95_c",
        "t2m_p95_c",
        "night_tmean_p95_c",

        "utci_percentile",
        "t2m_percentile",
        "night_percentile",

        "utci_rank",
        "t2m_rank",
        "night_rank",

        "metric_percentile_range",
        "metric_percentile_mean",
        "metric_percentile_sd",

        "agreement_class",

        "primary_metrics_complete",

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
            "Final panel is missing required columns: "
            f"{sorted(missing)}"
        )


def structural_checks(
    df,
):

    problems = []


    if len(
        df
    ) != EXPECTED_ROWS:

        problems.append(
            f"rows={len(df)} expected={EXPECTED_ROWS}"
        )


    if (
        df[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        problems.append(
            "city count mismatch"
        )


    if (
        df[
            "year"
        ].nunique()
        !=
        EXPECTED_YEARS
    ):

        problems.append(
            "year count mismatch"
        )


    if sorted(
        df[
            "year"
        ].unique()
    ) != YEARS:

        problems.append(
            "year coverage mismatch"
        )


    duplicates = int(
        df
        .duplicated(
            [
                "city_id",
                "year",
            ]
        )
        .sum()
    )


    if duplicates != 0:

        problems.append(
            f"duplicate city-years={duplicates}"
        )


    city_counts = (
        df
        .groupby(
            "city_id"
        )
        .size()
    )


    if not (
        city_counts
        ==
        EXPECTED_YEARS
    ).all():

        problems.append(
            "one or more cities do not have 35 years"
        )


    year_counts = (
        df
        .groupby(
            "year"
        )
        .size()
    )


    if not (
        year_counts
        ==
        EXPECTED_CITIES
    ).all():

        problems.append(
            "one or more years do not have 1100 cities"
        )


    return problems


def numeric_range_checks(
    df,
):

    problems = []


    for column in PRIMARY_METRICS:

        if df[
            column
        ].isna().any():

            problems.append(
                f"{column}: missing values"
            )


    for column in PERCENTILE_COLUMNS:

        values = pd.to_numeric(
            df[
                column
            ],
            errors="coerce",
        )


        if values.isna().any():

            problems.append(
                f"{column}: non-numeric/missing"
            )


        if (
            (
                values
                <
                0
            )
            |
            (
                values
                >
                100
            )
        ).any():

            problems.append(
                f"{column}: outside 0-100"
            )


    for column in RANK_COLUMNS:

        values = pd.to_numeric(
            df[
                column
            ],
            errors="coerce",
        )


        if values.isna().any():

            problems.append(
                f"{column}: missing rank"
            )


        if (
            (
                values
                <
                1
            )
            |
            (
                values
                >
                EXPECTED_CITIES
            )
        ).any():

            problems.append(
                f"{column}: outside 1-{EXPECTED_CITIES}"
            )


    if (
        df[
            "metric_percentile_range"
        ]
        <
        0
    ).any():

        problems.append(
            "negative metric_percentile_range"
        )


    if (
        df[
            "metric_percentile_range"
        ]
        >
        100
    ).any():

        problems.append(
            "metric_percentile_range > 100"
        )


    return problems


def qa_consistency_checks(
    df,
):

    problems = []


    if (
        ~df[
            "primary_metrics_complete"
        ].astype(bool)
    ).any():

        problems.append(
            "primary_metrics_complete contains False"
        )


    qa_columns = [

        column
        for column
        in [

            "utci_qa_pass",
            "t2m_qa_pass",

        ]
        if column in df.columns

    ]


    for column in qa_columns:

        if (
            ~df[
                column
            ].astype(bool)
        ).any():

            problems.append(
                f"{column} contains False"
            )


    if "complete_nights" in df.columns:

        outside = (
            ~df[
                "complete_nights"
            ]
            .between(
                90,
                92,
                inclusive="both",
            )
        )


        if outside.any():

            problems.append(
                "complete_nights outside 90-92"
            )


    return problems


def build_year_diagnostics(
    df,
):

    records = []


    for year, group in df.groupby(
        "year",
        sort=True,
    ):

        corr = (
            group[
                PERCENTILE_COLUMNS
            ]
            .corr(
                method="spearman"
            )
        )


        records.append(
            {

                "year":
                    int(
                        year
                    ),

                "cities":
                    int(
                        group[
                            "city_id"
                        ].nunique()
                    ),

                "mean_utci_p95_c":
                    float(
                        group[
                            "utci_p95_c"
                        ].mean()
                    ),

                "median_utci_p95_c":
                    float(
                        group[
                            "utci_p95_c"
                        ].median()
                    ),

                "mean_t2m_p95_c":
                    float(
                        group[
                            "t2m_p95_c"
                        ].mean()
                    ),

                "median_t2m_p95_c":
                    float(
                        group[
                            "t2m_p95_c"
                        ].median()
                    ),

                "mean_night_p95_c":
                    float(
                        group[
                            "night_tmean_p95_c"
                        ].mean()
                    ),

                "median_night_p95_c":
                    float(
                        group[
                            "night_tmean_p95_c"
                        ].median()
                    ),

                "mean_percentile_range":
                    float(
                        group[
                            "metric_percentile_range"
                        ].mean()
                    ),

                "median_percentile_range":
                    float(
                        group[
                            "metric_percentile_range"
                        ].median()
                    ),

                "p95_percentile_range":
                    float(
                        group[
                            "metric_percentile_range"
                        ].quantile(
                            0.95
                        )
                    ),

                "spearman_utci_t2m":
                    float(
                        corr.loc[
                            "utci_percentile",
                            "t2m_percentile",
                        ]
                    ),

                "spearman_utci_night":
                    float(
                        corr.loc[
                            "utci_percentile",
                            "night_percentile",
                        ]
                    ),

                "spearman_t2m_night":
                    float(
                        corr.loc[
                            "t2m_percentile",
                            "night_percentile",
                        ]
                    ),

                "high_agreement_count":
                    int(
                        (
                            group[
                                "agreement_class"
                            ]
                            ==
                            "high_agreement"
                        )
                        .sum()
                    ),

                "moderate_disagreement_count":
                    int(
                        (
                            group[
                                "agreement_class"
                            ]
                            ==
                            "moderate_disagreement"
                        )
                        .sum()
                    ),

                "high_disagreement_count":
                    int(
                        (
                            group[
                                "agreement_class"
                            ]
                            ==
                            "high_disagreement"
                        )
                        .sum()
                    ),
            }
        )


    return pd.DataFrame(
        records
    )


def build_city_diagnostics(
    df,
):

    grouped = (
        df
        .groupby(
            "city_id",
            as_index=False,
        )
    )


    city = grouped.agg(

        years=(
            "year",
            "nunique",
        ),

        mean_utci_p95_c=(
            "utci_p95_c",
            "mean",
        ),

        mean_t2m_p95_c=(
            "t2m_p95_c",
            "mean",
        ),

        mean_night_p95_c=(
            "night_tmean_p95_c",
            "mean",
        ),

        mean_utci_percentile=(
            "utci_percentile",
            "mean",
        ),

        mean_t2m_percentile=(
            "t2m_percentile",
            "mean",
        ),

        mean_night_percentile=(
            "night_percentile",
            "mean",
        ),

        mean_metric_percentile_range=(
            "metric_percentile_range",
            "mean",
        ),

        max_metric_percentile_range=(
            "metric_percentile_range",
            "max",
        ),

        median_metric_percentile_range=(
            "metric_percentile_range",
            "median",
        ),

    )


    high_disagreement_count = (
        df.assign(
            high_disagreement=(
                df[
                    "agreement_class"
                ]
                ==
                "high_disagreement"
            )
        )
        .groupby(
            "city_id"
        )[
            "high_disagreement"
        ]
        .sum()
        .astype(int)
        .rename(
            "high_disagreement_years"
        )
        .reset_index()
    )


    city = city.merge(
        high_disagreement_count,
        on="city_id",
        how="left",
        validate="one_to_one",
    )


    return city


def build_correlation_table(
    df,
):

    metrics = [

        "utci_p95_c",
        "t2m_p95_c",
        "night_tmean_p95_c",

        "utci_percentile",
        "t2m_percentile",
        "night_percentile",

    ]


    pearson = (
        df[
            metrics
        ]
        .corr(
            method="pearson"
        )
        .reset_index()
        .rename(
            columns={
                "index":
                    "variable"
            }
        )
    )


    pearson[
        "method"
    ] = "pearson"


    spearman = (
        df[
            metrics
        ]
        .corr(
            method="spearman"
        )
        .reset_index()
        .rename(
            columns={
                "index":
                    "variable"
            }
        )
    )


    spearman[
        "method"
    ] = "spearman"


    return pd.concat(
        [
            pearson,
            spearman,
        ],
        ignore_index=True,
    )


def build_outlier_table(
    df,
):

    outlier_frames = []


    for metric in PRIMARY_METRICS:

        values = (
            df[
                metric
            ]
            .astype(float)
        )


        q1 = float(
            values.quantile(
                0.25
            )
        )

        q3 = float(
            values.quantile(
                0.75
            )
        )

        iqr = (
            q3
            -
            q1
        )


        lower = (
            q1
            -
            3.0
            *
            iqr
        )

        upper = (
            q3
            +
            3.0
            *
            iqr
        )


        mask = (
            (
                values
                <
                lower
            )
            |
            (
                values
                >
                upper
            )
        )


        subset = (
            df.loc[
                mask,
                [
                    "city_id",
                    "year",
                    metric,
                ]
            ]
            .copy()
        )


        subset[
            "metric"
        ] = metric


        subset[
            "value"
        ] = subset[
            metric
        ]


        subset[
            "lower_3iqr"
        ] = lower


        subset[
            "upper_3iqr"
        ] = upper


        subset = subset[
            [
                "city_id",
                "year",
                "metric",
                "value",
                "lower_3iqr",
                "upper_3iqr",
            ]
        ]


        outlier_frames.append(
            subset
        )


    if not outlier_frames:

        return pd.DataFrame()


    return pd.concat(
        outlier_frames,
        ignore_index=True,
    )


def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 43 — VALIDATE ANALYSIS-READY PANEL"
    )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            INPUT_FILE
        )


    df = pd.read_parquet(
        INPUT_FILE
    )


    required_column_check(
        df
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
        "year"
    ] = (
        df[
            "year"
        ]
        .astype(int)
    )


    # ========================================================
    # HARD QA
    # ========================================================

    structural_problems = (
        structural_checks(
            df
        )
    )


    range_problems = (
        numeric_range_checks(
            df
        )
    )


    consistency_problems = (
        qa_consistency_checks(
            df
        )
    )


    all_problems = (

        structural_problems
        +
        range_problems
        +
        consistency_problems

    )


    # ========================================================
    # DIAGNOSTIC TABLES
    # ========================================================

    year_diagnostics = (
        build_year_diagnostics(
            df
        )
    )


    city_diagnostics = (
        build_city_diagnostics(
            df
        )
    )


    correlations = (
        build_correlation_table(
            df
        )
    )


    outliers = (
        build_outlier_table(
            df
        )
    )


    # ========================================================
    # EXTRA GLOBAL DIAGNOSTICS
    # ========================================================

    global_stats = {}


    for metric in PRIMARY_METRICS:

        global_stats[
            metric
        ] = {

            "min":
                float(
                    df[
                        metric
                    ].min()
                ),

            "p01":
                float(
                    df[
                        metric
                    ].quantile(
                        0.01
                    )
                ),

            "median":
                float(
                    df[
                        metric
                    ].median()
                ),

            "mean":
                float(
                    df[
                        metric
                    ].mean()
                ),

            "p99":
                float(
                    df[
                        metric
                    ].quantile(
                        0.99
                    )
                ),

            "max":
                float(
                    df[
                        metric
                    ].max()
                ),

            "std":
                float(
                    df[
                        metric
                    ].std()
                ),
        }


    agreement_counts = (
        df[
            "agreement_class"
        ]
        .value_counts()
        .to_dict()
    )


    hottest_dimension_counts = {}

    if (
        "highest_relative_heat_dimension"
        in df.columns
    ):

        hottest_dimension_counts = (
            df[
                "highest_relative_heat_dimension"
            ]
            .value_counts()
            .to_dict()
        )


    # ========================================================
    # QA TABLE
    # ========================================================

    qa = pd.DataFrame(
        [
            {

                "check":
                    "rows",

                "pass":
                    len(df)
                    ==
                    EXPECTED_ROWS,

                "observed":
                    len(df),

                "expected":
                    EXPECTED_ROWS,

            },

            {

                "check":
                    "cities",

                "pass":
                    df[
                        "city_id"
                    ].nunique()
                    ==
                    EXPECTED_CITIES,

                "observed":
                    df[
                        "city_id"
                    ].nunique(),

                "expected":
                    EXPECTED_CITIES,

            },

            {

                "check":
                    "years",

                "pass":
                    df[
                        "year"
                    ].nunique()
                    ==
                    EXPECTED_YEARS,

                "observed":
                    df[
                        "year"
                    ].nunique(),

                "expected":
                    EXPECTED_YEARS,

            },

            {

                "check":
                    "duplicate_city_years",

                "pass":
                    not df
                    .duplicated(
                        [
                            "city_id",
                            "year",
                        ]
                    )
                    .any(),

                "observed":
                    int(
                        df
                        .duplicated(
                            [
                                "city_id",
                                "year",
                            ]
                        )
                        .sum()
                    ),

                "expected":
                    0,

            },

            {

                "check":
                    "primary_metric_missing_rows",

                "pass":
                    not df[
                        PRIMARY_METRICS
                    ]
                    .isna()
                    .any(
                        axis=1
                    )
                    .any(),

                "observed":
                    int(
                        df[
                            PRIMARY_METRICS
                        ]
                        .isna()
                        .any(
                            axis=1
                        )
                        .sum()
                    ),

                "expected":
                    0,

            },

            {

                "check":
                    "hard_problem_count",

                "pass":
                    len(
                        all_problems
                    )
                    ==
                    0,

                "observed":
                    len(
                        all_problems
                    ),

                "expected":
                    0,

            },
        ]
    )


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    year_diagnostics.to_parquet(
        YEAR_DIAGNOSTICS_FILE,
        index=False,
    )


    city_diagnostics.to_parquet(
        CITY_DIAGNOSTICS_FILE,
        index=False,
    )


    correlations.to_parquet(
        CORRELATION_FILE,
        index=False,
    )


    outliers.to_parquet(
        OUTLIER_FILE,
        index=False,
    )


    overall_pass = (
        len(
            all_problems
        )
        ==
        0
    )


    summary = {

        "created_utc":
            utc_now(),

        "input_file":
            str(
                INPUT_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),

        "rows":
            int(
                len(
                    df
                )
            ),

        "cities":
            int(
                df[
                    "city_id"
                ].nunique()
            ),

        "years":
            int(
                df[
                    "year"
                ].nunique()
            ),

        "study_period":
            "1991-2025",

        "primary_metrics":
            PRIMARY_METRICS,

        "global_metric_statistics":
            global_stats,

        "agreement_counts":
            agreement_counts,

        "highest_relative_heat_dimension_counts":
            hottest_dimension_counts,

        "outlier_rows":
            int(
                len(
                    outliers
                )
            ),

        "hard_problems":
            all_problems,

        "overall_pass":
            overall_pass,

    }


    write_json_atomic(
        SUMMARY_FILE,
        summary,
    )


    write_json_atomic(
        RUN_LOG,
        {
            "finished_utc":
                utc_now(),

            "overall_pass":
                overall_pass,

            "hard_problem_count":
                len(
                    all_problems
                ),

            "rows":
                len(
                    df
                ),
        }
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "ANALYSIS-READINESS SUMMARY"
    )


    print(
        "ROWS:",
        f"{len(df):,}"
    )

    print(
        "CITIES:",
        df[
            "city_id"
        ].nunique()
    )

    print(
        "YEARS:",
        f"{df['year'].min()}-"
        f"{df['year'].max()}"
    )

    print(
        "HARD PROBLEMS:",
        len(
            all_problems
        )
    )

    print(
        "OUTLIER FLAGS:",
        len(
            outliers
        )
    )


    print(
        "\nGLOBAL PRIMARY-METRIC STATISTICS"
    )

    print(
        "-" * 88
    )


    for metric in PRIMARY_METRICS:

        stats = (
            global_stats[
                metric
            ]
        )

        print(
            metric,
            "| min=",
            round(
                stats[
                    "min"
                ],
                3,
            ),
            "| mean=",
            round(
                stats[
                    "mean"
                ],
                3,
            ),
            "| median=",
            round(
                stats[
                    "median"
                ],
                3,
            ),
            "| p99=",
            round(
                stats[
                    "p99"
                ],
                3,
            ),
            "| max=",
            round(
                stats[
                    "max"
                ],
                3,
            ),
        )


    print(
        "\nAGREEMENT CLASSES"
    )

    print(
        "-" * 88
    )

    print(
        pd.Series(
            agreement_counts
        )
        .to_string()
    )


    print(
        "\nYEAR DIAGNOSTICS:"
    )

    print(
        YEAR_DIAGNOSTICS_FILE
    )


    print(
        "\nCITY DIAGNOSTICS:"
    )

    print(
        CITY_DIAGNOSTICS_FILE
    )


    print(
        "\nCORRELATIONS:"
    )

    print(
        CORRELATION_FILE
    )


    print(
        "\nOUTLIERS:"
    )

    print(
        OUTLIER_FILE
    )


    print(
        "\nSUMMARY:"
    )

    print(
        SUMMARY_FILE
    )


    if overall_pass:

        banner(
            "STEP 43 — PASS"
        )

        print(
            "FINAL PANEL IS ANALYSIS-READY."
        )

        print(
            "Proceed to inferential trend analysis."
        )


    else:

        banner(
            "STEP 43 — FAIL"
        )

        print(
            "HARD PROBLEMS:"
        )


        for problem in all_problems:

            print(
                "-",
                problem
            )


        raise RuntimeError(
            "Analysis-ready QA failed."
        )


if __name__ == "__main__":

    main()