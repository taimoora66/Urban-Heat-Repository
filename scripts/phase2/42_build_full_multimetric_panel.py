from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 42
#
# BUILD FINAL FULL MULTIMETRIC HEAT PANEL
#
# INPUT:
#   UTCI city-year
#   T2M city-year
#   Night-heat city-year
#
# OUTPUT:
#   one row per city × year
#
# STUDY:
#   1991-2025
#   1,100 cities
#   38,500 city-years
#
# PRIMARY DIMENSIONS:
#   UTCI P95
#   T2M P95
#   Night Tmean P95
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

ANNUAL_DIR = (
    PHASE2_ROOT
    / "processed"
    / "annual"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "processed"
    / "multimetric"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


UTCI_FILE = (
    ANNUAL_DIR
    / "utci_full_city_year_1991_2025.parquet"
)

T2M_FILE = (
    ANNUAL_DIR
    / "t2m_full_city_year_1991_2025.parquet"
)

NIGHT_FILE = (
    ANNUAL_DIR
    / "night_heat_full_city_year_1991_2025.parquet"
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

YEAR_SUMMARY_FILE = (
    VALIDATION_DIR
    / "phase2_full_multimetric_year_summary.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_full_multimetric_qa.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_full_multimetric_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_full_multimetric_processing_log.json"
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


def validate_source(
    df,
    name,
):

    required = {
        "city_id",
        "year",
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
            f"{name}: missing columns "
            f"{sorted(missing)}"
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


    if len(
        df
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"{name}: rows "
            f"{len(df):,} != "
            f"{EXPECTED_ROWS:,}"
        )


    if (
        df[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{name}: city count mismatch."
        )


    if sorted(
        df[
            "year"
        ].unique()
    ) != YEARS:

        raise RuntimeError(
            f"{name}: year coverage mismatch."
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

        raise RuntimeError(
            f"{name}: duplicate city-years="
            f"{duplicates}"
        )


def retain_identity_columns(
    df,
):

    identity_candidates = [

        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "scope_latitude",
        "scope_longitude",

    ]


    return [

        column
        for column
        in identity_candidates
        if column in df.columns

    ]


def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 42 — BUILD FULL MULTIMETRIC PANEL"
    )


    OUTPUT_DIR.mkdir(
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


    for path in [

        UTCI_FILE,
        T2M_FILE,
        NIGHT_FILE,

    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    # ========================================================
    # LOAD
    # ========================================================

    utci = pd.read_parquet(
        UTCI_FILE
    )

    t2m = pd.read_parquet(
        T2M_FILE
    )

    night = pd.read_parquet(
        NIGHT_FILE
    )


    validate_source(
        utci,
        "UTCI",
    )

    validate_source(
        t2m,
        "T2M",
    )

    validate_source(
        night,
        "NIGHT",
    )


    # ========================================================
    # SELECT / RENAME KEY ANALYTICAL VARIABLES
    # ========================================================

    utci_columns = [

        "city_id",
        "year",
        "utci_mean_c",
        "utci_p90_c",
        "utci_p95_c",
        "utci_p99_c",
        "utci_max_c",
        "hours_utci_ge_26",
        "hours_utci_ge_32",
        "hours_utci_ge_38",
        "hours_utci_ge_46",
        "rank_utci_p95",
        "europe_percentile_utci_p95",
        "valid_hours",
        "missing_hours",
        "valid_fraction",
        "qa_pass",

    ]


    utci_keep = [

        column
        for column in utci_columns
        if column in utci.columns

    ]


    utci_selected = (
        utci[
            utci_keep
        ]
        .copy()
    )


    utci_selected = (
        utci_selected
        .rename(
            columns={
                "valid_hours":
                    "utci_valid_hours",

                "missing_hours":
                    "utci_missing_hours",

                "valid_fraction":
                    "utci_valid_fraction",

                "qa_pass":
                    "utci_qa_pass",
            }
        )
    )


    t2m_columns = [

        "city_id",
        "year",
        "t2m_mean_c",
        "t2m_p90_c",
        "t2m_p95_c",
        "t2m_p99_c",
        "t2m_max_c",
        "hours_ge_25",
        "hours_ge_30",
        "hours_ge_35",
        "hours_ge_40",
        "rank_t2m_p95",
        "europe_percentile_t2m_p95",
        "qa_pass",

    ]


    t2m_keep = [

        column
        for column in t2m_columns
        if column in t2m.columns

    ]


    t2m_selected = (
        t2m[
            t2m_keep
        ]
        .copy()
    )


    t2m_selected = (
        t2m_selected
        .rename(
            columns={
                "qa_pass":
                    "t2m_qa_pass",
            }
        )
    )


    night_columns = [

        "city_id",
        "year",
        "complete_nights",
        "night_tmean_mean_c",
        "night_tmean_median_c",
        "night_tmean_p90_c",
        "night_tmean_p95_c",
        "night_tmean_p99_c",
        "night_tmin_mean_c",
        "night_tmin_p90_c",
        "night_tmin_p95_c",
        "night_tmin_max_c",
        "nights_tmean_ge_20",
        "nights_tmean_ge_22",
        "nights_tmin_ge_20",
        "nights_tmin_ge_22",
        "rank_night_tmean_p95",
        "europe_percentile_night_tmean_p95",

    ]


    night_keep = [

        column
        for column in night_columns
        if column in night.columns

    ]


    night_selected = (
        night[
            night_keep
        ]
        .copy()
    )


    # ========================================================
    # IDENTITY
    # ========================================================

    identity_columns = (
        retain_identity_columns(
            utci
        )
    )


    identity = (
        utci[
            identity_columns
        ]
        .copy()
    )


    # city_id/year already included.

    identity = (
        identity
        .drop_duplicates(
            subset=[
                "city_id",
                "year",
            ]
        )
    )


    # ========================================================
    # MERGE
    # ========================================================

    panel = (
        identity
        .merge(
            utci_selected,
            on=[
                "city_id",
                "year",
            ],
            how="left",
            validate="one_to_one",
        )
        .merge(
            t2m_selected,
            on=[
                "city_id",
                "year",
            ],
            how="left",
            validate="one_to_one",
        )
        .merge(
            night_selected,
            on=[
                "city_id",
                "year",
            ],
            how="left",
            validate="one_to_one",
        )
    )


    if len(
        panel
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"Merged rows "
            f"{len(panel):,} != "
            f"{EXPECTED_ROWS:,}"
        )


    # ========================================================
    # PRIMARY METRIC QA
    # ========================================================

    primary_metrics = [

        "utci_p95_c",
        "t2m_p95_c",
        "night_tmean_p95_c",

    ]


    for metric in primary_metrics:

        if metric not in panel.columns:

            raise RuntimeError(
                f"Primary metric missing: {metric}"
            )


    panel[
        "primary_metrics_complete"
    ] = (
        panel[
            primary_metrics
        ]
        .notna()
        .all(
            axis=1
        )
    )


    # ========================================================
    # YEAR-SPECIFIC PERCENTILES
    # ========================================================
    #
    # Recalculate jointly here so every metric
    # follows an identical convention.

    percentile_specs = {

        "utci_p95_c":
            "utci_percentile",

        "t2m_p95_c":
            "t2m_percentile",

        "night_tmean_p95_c":
            "night_percentile",

    }


    for (
        metric,
        output_column,
    ) in percentile_specs.items():

        panel[
            output_column
        ] = (
            panel
            .groupby(
                "year"
            )[
                metric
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
    # RANKS
    # ========================================================

    rank_specs = {

        "utci_p95_c":
            "utci_rank",

        "t2m_p95_c":
            "t2m_rank",

        "night_tmean_p95_c":
            "night_rank",

    }


    for (
        metric,
        output_column,
    ) in rank_specs.items():

        panel[
            output_column
        ] = (
            panel
            .groupby(
                "year"
            )[
                metric
            ]
            .rank(
                method="average",
                ascending=False,
            )
        )


    # ========================================================
    # MULTIMETRIC DISAGREEMENT
    # ========================================================

    percentile_columns = [

        "utci_percentile",
        "t2m_percentile",
        "night_percentile",

    ]


    panel[
        "metric_percentile_min"
    ] = (
        panel[
            percentile_columns
        ]
        .min(
            axis=1
        )
    )


    panel[
        "metric_percentile_max"
    ] = (
        panel[
            percentile_columns
        ]
        .max(
            axis=1
        )
    )


    panel[
        "metric_percentile_range"
    ] = (
        panel[
            "metric_percentile_max"
        ]
        -
        panel[
            "metric_percentile_min"
        ]
    )


    panel[
        "metric_percentile_mean"
    ] = (
        panel[
            percentile_columns
        ]
        .mean(
            axis=1
        )
    )


    panel[
        "metric_percentile_sd"
    ] = (
        panel[
            percentile_columns
        ]
        .std(
            axis=1,
            ddof=0,
        )
    )


    # ========================================================
    # AGREEMENT CLASSIFICATION
    # ========================================================
    #
    # Retain pilot-style interpretation:
    #
    # < 10 percentile points  -> high agreement
    # 10-25                  -> moderate disagreement
    # > 25                   -> high disagreement
    #
    # Explicit analytical categories,
    # not universal standards.

    panel[
        "agreement_class"
    ] = np.select(

        [

            panel[
                "metric_percentile_range"
            ]
            <
            10.0,

            panel[
                "metric_percentile_range"
            ]
            <=
            25.0,

        ],

        [

            "high_agreement",

            "moderate_disagreement",

        ],

        default="high_disagreement",

    )


    # ========================================================
    # WHICH METRIC RANKS THE CITY HOTTEST?
    # ========================================================

    percentile_matrix = (
        panel[
            percentile_columns
        ]
        .to_numpy(
            dtype=float
        )
    )


    hottest_index = np.nanargmax(
        percentile_matrix,
        axis=1,
    )


    hottest_labels = np.asarray(
        [
            "UTCI",
            "T2M",
            "NIGHT",
        ],
        dtype=object,
    )


    panel[
        "highest_relative_heat_dimension"
    ] = hottest_labels[
        hottest_index
    ]


    # ========================================================
    # PAIRWISE PERCENTILE DIFFERENCES
    # ========================================================

    panel[
        "utci_minus_t2m_percentile"
    ] = (
        panel[
            "utci_percentile"
        ]
        -
        panel[
            "t2m_percentile"
        ]
    )


    panel[
        "utci_minus_night_percentile"
    ] = (
        panel[
            "utci_percentile"
        ]
        -
        panel[
            "night_percentile"
        ]
    )


    panel[
        "t2m_minus_night_percentile"
    ] = (
        panel[
            "t2m_percentile"
        ]
        -
        panel[
            "night_percentile"
        ]
    )


    # ========================================================
    # FINAL STRUCTURAL QA
    # ========================================================

    duplicates = int(
        panel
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
            f"Duplicate final city-years="
            f"{duplicates}"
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


    complete_primary = int(
        panel[
            "primary_metrics_complete"
        ].sum()
    )


    incomplete_primary = (
        len(
            panel
        )
        -
        complete_primary
    )


    if incomplete_primary != 0:

        raise RuntimeError(
            f"Primary metric incomplete rows="
            f"{incomplete_primary}"
        )


    # ========================================================
    # QA TABLE
    # ========================================================

    qa = panel[
        [
            "city_id",
            "year",
            "utci_qa_pass",
            "t2m_qa_pass",
            "complete_nights",
            "primary_metrics_complete",
            "metric_percentile_range",
            "agreement_class",
        ]
    ].copy()


    qa[
        "night_qa_pass"
    ] = (
        qa[
            "complete_nights"
        ]
        .between(
            90,
            92,
            inclusive="both",
        )
    )


    qa[
        "overall_qa_pass"
    ] = (
        qa[
            "utci_qa_pass"
        ].astype(bool)
        &
        qa[
            "t2m_qa_pass"
        ].astype(bool)
        &
        qa[
            "night_qa_pass"
        ].astype(bool)
        &
        qa[
            "primary_metrics_complete"
        ].astype(bool)
    )


    qa_fail = int(
        (
            ~qa[
                "overall_qa_pass"
            ]
        )
        .sum()
    )


    if qa_fail != 0:

        raise RuntimeError(
            f"Final multimetric QA failures="
            f"{qa_fail}"
        )


    # ========================================================
    # YEAR SUMMARY
    # ========================================================

    year_records = []


    for year, group in panel.groupby(
        "year",
        sort=True,
    ):

        correlations = (
            group[
                [
                    "utci_percentile",
                    "t2m_percentile",
                    "night_percentile",
                ]
            ]
            .corr(
                method="spearman"
            )
        )


        year_records.append(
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

                "mean_t2m_p95_c":
                    float(
                        group[
                            "t2m_p95_c"
                        ].mean()
                    ),

                "mean_night_p95_c":
                    float(
                        group[
                            "night_tmean_p95_c"
                        ].mean()
                    ),

                "median_metric_percentile_range":
                    float(
                        group[
                            "metric_percentile_range"
                        ].median()
                    ),

                "mean_metric_percentile_range":
                    float(
                        group[
                            "metric_percentile_range"
                        ].mean()
                    ),

                "p95_metric_percentile_range":
                    float(
                        group[
                            "metric_percentile_range"
                        ].quantile(
                            0.95
                        )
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

                "spearman_utci_t2m":
                    float(
                        correlations.loc[
                            "utci_percentile",
                            "t2m_percentile",
                        ]
                    ),

                "spearman_utci_night":
                    float(
                        correlations.loc[
                            "utci_percentile",
                            "night_percentile",
                        ]
                    ),

                "spearman_t2m_night":
                    float(
                        correlations.loc[
                            "t2m_percentile",
                            "night_percentile",
                        ]
                    ),
            }
        )


    year_summary = pd.DataFrame(
        year_records
    )


    # ========================================================
    # WRITE
    # ========================================================

    panel.to_parquet(
        OUTPUT_FILE,
        index=False,
    )


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    year_summary.to_parquet(
        YEAR_SUMMARY_FILE,
        index=False,
    )


    # ========================================================
    # SUMMARY JSON
    # ========================================================

    summary = {

        "created_utc":
            utc_now(),

        "study_period":
            "1991-2025",

        "season":
            "JJA",

        "cities":
            EXPECTED_CITIES,

        "years":
            EXPECTED_YEARS,

        "city_year_rows":
            int(
                len(
                    panel
                )
            ),

        "expected_rows":
            EXPECTED_ROWS,

        "primary_metrics":
            [
                "utci_p95_c",
                "t2m_p95_c",
                "night_tmean_p95_c",
            ],

        "complete_primary_metric_rows":
            complete_primary,

        "qa_pass_rows":
            int(
                qa[
                    "overall_qa_pass"
                ].sum()
            ),

        "qa_fail_rows":
            qa_fail,

        "high_agreement_rows":
            int(
                (
                    panel[
                        "agreement_class"
                    ]
                    ==
                    "high_agreement"
                )
                .sum()
            ),

        "moderate_disagreement_rows":
            int(
                (
                    panel[
                        "agreement_class"
                    ]
                    ==
                    "moderate_disagreement"
                )
                .sum()
            ),

        "high_disagreement_rows":
            int(
                (
                    panel[
                        "agreement_class"
                    ]
                    ==
                    "high_disagreement"
                )
                .sum()
            ),

        "overall_pass":
            (
                len(
                    panel
                )
                ==
                EXPECTED_ROWS
                and
                qa_fail
                ==
                0
            ),
    }


    write_json_atomic(
        SUMMARY_JSON,
        summary,
    )


    write_json_atomic(
        RUN_LOG,
        {
            "finished_utc":
                utc_now(),

            "rows":
                len(
                    panel
                ),

            "qa_fail":
                qa_fail,
        }
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "FULL MULTIMETRIC PANEL SUMMARY"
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
        "PRIMARY METRICS COMPLETE:",
        f"{complete_primary:,}"
    )

    print(
        "QA PASS:",
        f"{int(qa['overall_qa_pass'].sum()):,}"
    )

    print(
        "QA FAIL:",
        f"{qa_fail:,}"
    )


    print(
        "\nAGREEMENT CLASSES"
    )

    print(
        "-" * 88
    )

    print(
        panel[
            "agreement_class"
        ]
        .value_counts()
        .to_string()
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


    if (
        len(
            panel
        )
        ==
        EXPECTED_ROWS
        and
        qa_fail
        ==
        0
    ):

        banner(
            "STEP 42 — PASS"
        )

        print(
            "FINAL HISTORICAL MULTIMETRIC PANEL COMPLETE"
        )

        print(
            "38,500 / 38,500 city-years"
        )

        print(
            "UTCI + T2M + NIGHT HEAT aligned."
        )


    else:

        banner(
            "STEP 42 — FAIL"
        )

        raise RuntimeError(
            "Final multimetric panel failed QA."
        )


if __name__ == "__main__":

    main()