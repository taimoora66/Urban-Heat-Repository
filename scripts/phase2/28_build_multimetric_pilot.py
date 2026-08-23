from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 28
#
# BUILD MULTI-METRIC HISTORICAL PILOT
#
# MERGES:
#   UTCI
#   ERA5 2 m air temperature
#   local-time nighttime heat
#
# YEARS:
#   1991
#   2005
#   2020
#
# OUTPUT:
#   exactly 3,300 city-year observations
#
# Also calculates within-year European:
#   ranks
#   percentiles
#   cross-metric rank disagreement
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

ANNUAL_DIR = (
    PHASE2_ROOT
    / "processed"
    / "annual"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "processed"
    / "pilot_multimetric"
)


UTCI_FILE = (
    ANNUAL_DIR
    / "utci_pilot_city_year_1991_2005_2020.parquet"
)

T2M_FILE = (
    ANNUAL_DIR
    / "t2m_pilot_city_year_1991_2005_2020.parquet"
)

NIGHT_FILE = (
    ANNUAL_DIR
    / "night_heat_pilot_city_year_1991_2005_2020.parquet"
)


OUTPUT_FILE = (
    OUTPUT_DIR
    / "phase2_multimetric_pilot_1991_2005_2020.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_multimetric_pilot_qa.parquet"
)

YEAR_SUMMARY_FILE = (
    OUTPUT_DIR
    / "phase2_multimetric_pilot_year_summary.parquet"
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


def check_city_year_table(
    dataframe,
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
            dataframe.columns
        )
    )


    if missing:

        raise RuntimeError(
            f"{name} missing required columns: "
            f"{sorted(missing)}"
        )


    dataframe[
        "city_id"
    ] = (
        dataframe[
            "city_id"
        ]
        .astype(str)
    )


    dataframe[
        "year"
    ] = (
        pd.to_numeric(
            dataframe[
                "year"
            ],
            errors="raise",
        )
        .astype(int)
    )


    duplicates = int(
        dataframe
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
            f"{name} contains "
            f"{duplicates} duplicate city-years."
        )


    if len(
        dataframe
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"{name}: expected "
            f"{EXPECTED_ROWS} rows, "
            f"found {len(dataframe)}."
        )


    for year in PILOT_YEARS:

        cities = (
            dataframe.loc[
                dataframe[
                    "year"
                ]
                ==
                year,
                "city_id",
            ]
            .nunique()
        )


        if cities != EXPECTED_CITIES:

            raise RuntimeError(
                f"{name} {year}: expected "
                f"{EXPECTED_CITIES} cities, "
                f"found {cities}."
            )


    return dataframe


def drop_duplicate_identity_columns(
    dataframe,
    preserve,
):

    identity_columns = [
        "city_name",
        "country",
        "un_m49_subregion",
    ]


    drops = [
        column
        for column
        in identity_columns
        if column in dataframe.columns
        and column not in preserve
    ]


    return dataframe.drop(
        columns=drops,
        errors="ignore",
    )


def add_rank_and_percentile(
    group,
    value_column,
    prefix,
):

    """
    Higher heat value = hotter = rank 1.

    European percentile:
      coolest -> close to 0
      hottest -> close to 100
    """

    values = pd.to_numeric(
        group[
            value_column
        ],
        errors="coerce",
    )


    if values.isna().any():

        raise RuntimeError(
            f"Missing values found in ranking metric "
            f"{value_column} for year "
            f"{group['year'].iloc[0]}."
        )


    group[
        f"{prefix}_rank"
    ] = (
        values
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )


    # Percentile where hotter -> larger percentile.

    group[
        f"{prefix}_percentile"
    ] = (
        values
        .rank(
            method="average",
            pct=True,
            ascending=True,
        )
        *
        100.0
    )


    return group


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 28 — BUILD MULTI-METRIC PILOT"
    )


    # --------------------------------------------------------
    # INPUT CHECK
    # --------------------------------------------------------

    for path in [
        UTCI_FILE,
        T2M_FILE,
        NIGHT_FILE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    # --------------------------------------------------------
    # LOAD
    # --------------------------------------------------------

    utci = pd.read_parquet(
        UTCI_FILE
    )


    t2m = pd.read_parquet(
        T2M_FILE
    )


    night = pd.read_parquet(
        NIGHT_FILE
    )


    utci = check_city_year_table(
        utci,
        "UTCI",
    )


    t2m = check_city_year_table(
        t2m,
        "T2M",
    )


    night = check_city_year_table(
        night,
        "NIGHT",
    )


    print(
        "\nUTCI ROWS:",
        len(
            utci
        ),
    )

    print(
        "T2M ROWS:",
        len(
            t2m
        ),
    )

    print(
        "NIGHT ROWS:",
        len(
            night
        ),
    )


    # ========================================================
    # DEFINE CORE FIELDS
    # ========================================================

    # UTCI keeps identity columns as authoritative identity.

    utci_columns = [
        column
        for column
        in [
            "city_id",
            "year",

            "city_name",
            "country",
            "un_m49_subregion",

            "expected_hours",
            "valid_hours",
            "missing_hours",
            "valid_fraction",

            "minimum_finite_weight",
            "mean_finite_weight",
            "hours_below_0_95_weight",

            "utci_mean_c",
            "utci_median_c",
            "utci_p90_c",
            "utci_p95_c",
            "utci_p99_c",
            "utci_max_c",

            "utci_hours_ge_26",
            "utci_hours_ge_32",
            "utci_hours_ge_38",

            "qa_pass",
        ]
        if column in utci.columns
    ]


    utci_core = (
        utci[
            utci_columns
        ]
        .copy()
    )


    # Rename UTCI QA fields so they remain unambiguous.

    utci_core = utci_core.rename(
        columns={
            "expected_hours":
                "utci_expected_hours",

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


    # --------------------------------------------------------
    # T2M
    # --------------------------------------------------------

    t2m_columns = [
        column
        for column
        in [
            "city_id",
            "year",

            "t2m_mean_c",
            "t2m_median_c",
            "t2m_p90_c",
            "t2m_p95_c",
            "t2m_p99_c",
            "t2m_max_c",
            "t2m_min_c",

            "hours_ge_25",
            "hours_ge_30",
            "hours_ge_35",
            "hours_ge_40",

            "valid_hours",
            "missing_hours",
            "valid_fraction",
            "qa_pass",
        ]
        if column in t2m.columns
    ]


    t2m_core = (
        t2m[
            t2m_columns
        ]
        .copy()
    )


    t2m_core = t2m_core.rename(
        columns={

            "hours_ge_25":
                "t2m_hours_ge_25",

            "hours_ge_30":
                "t2m_hours_ge_30",

            "hours_ge_35":
                "t2m_hours_ge_35",

            "hours_ge_40":
                "t2m_hours_ge_40",

            "valid_hours":
                "t2m_valid_hours",

            "missing_hours":
                "t2m_missing_hours",

            "valid_fraction":
                "t2m_valid_fraction",

            "qa_pass":
                "t2m_qa_pass",
        }
    )


    # --------------------------------------------------------
    # NIGHT
    # --------------------------------------------------------

    night_columns = [
        column
        for column
        in [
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
        ]
        if column in night.columns
    ]


    night_core = (
        night[
            night_columns
        ]
        .copy()
    )


    # ========================================================
    # MERGE
    # ========================================================

    merged = (
        utci_core
        .merge(
            t2m_core,
            on=[
                "city_id",
                "year",
            ],
            how="inner",
            validate="one_to_one",
        )
        .merge(
            night_core,
            on=[
                "city_id",
                "year",
            ],
            how="inner",
            validate="one_to_one",
        )
    )


    if len(
        merged
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"Merge produced {len(merged)} rows; "
            f"expected {EXPECTED_ROWS}."
        )


    # ========================================================
    # ALL-METRIC QA
    # ========================================================

    merged[
        "night_qa_pass"
    ] = (
        merged[
            "complete_nights"
        ]
        >=
        90
    )


    merged[
        "all_metrics_qa_pass"
    ] = (
        merged[
            "utci_qa_pass"
        ].astype(bool)
        &
        merged[
            "t2m_qa_pass"
        ].astype(bool)
        &
        merged[
            "night_qa_pass"
        ].astype(bool)
    )


    failed = merged.loc[
        ~merged[
            "all_metrics_qa_pass"
        ]
    ]


    if not failed.empty:

        raise RuntimeError(
            f"{len(failed)} city-years fail "
            "combined metric QA."
        )


    # ========================================================
    # PRIMARY RANKING METRICS
    # ========================================================
    #
    # Phase 2 primary ranking basis:
    #
    # UTCI:
    #   JJA hourly P95
    #
    # Air temperature:
    #   JJA hourly T2m P95
    #
    # Night:
    #   P95 of nightly mean T2m
    #
    # These represent different physical dimensions and are
    # deliberately NOT treated as interchangeable quantities.
    # ========================================================

    ranked_groups = []


    for year, group in merged.groupby(
        "year",
        sort=True,
    ):

        group = group.copy()


        group = add_rank_and_percentile(
            group,
            "utci_p95_c",
            "utci_p95",
        )


        group = add_rank_and_percentile(
            group,
            "t2m_p95_c",
            "t2m_p95",
        )


        group = add_rank_and_percentile(
            group,
            "night_tmean_p95_c",
            "night_p95",
        )


        ranked_groups.append(
            group
        )


    merged = pd.concat(
        ranked_groups,
        ignore_index=True,
    )


    # ========================================================
    # CROSS-METRIC DISAGREEMENT
    # ========================================================

    percentile_columns = [
        "utci_p95_percentile",
        "t2m_p95_percentile",
        "night_p95_percentile",
    ]


    rank_columns = [
        "utci_p95_rank",
        "t2m_p95_rank",
        "night_p95_rank",
    ]


    merged[
        "metric_percentile_min"
    ] = (
        merged[
            percentile_columns
        ]
        .min(
            axis=1
        )
    )


    merged[
        "metric_percentile_max"
    ] = (
        merged[
            percentile_columns
        ]
        .max(
            axis=1
        )
    )


    merged[
        "metric_percentile_range"
    ] = (
        merged[
            "metric_percentile_max"
        ]
        -
        merged[
            "metric_percentile_min"
        ]
    )


    merged[
        "metric_rank_min"
    ] = (
        merged[
            rank_columns
        ]
        .min(
            axis=1
        )
    )


    merged[
        "metric_rank_max"
    ] = (
        merged[
            rank_columns
        ]
        .max(
            axis=1
        )
    )


    merged[
        "metric_rank_range"
    ] = (
        merged[
            "metric_rank_max"
        ]
        -
        merged[
            "metric_rank_min"
        ]
    )


    # Pairwise absolute percentile differences.

    merged[
        "utci_vs_t2m_percentile_diff"
    ] = np.abs(
        merged[
            "utci_p95_percentile"
        ]
        -
        merged[
            "t2m_p95_percentile"
        ]
    )


    merged[
        "utci_vs_night_percentile_diff"
    ] = np.abs(
        merged[
            "utci_p95_percentile"
        ]
        -
        merged[
            "night_p95_percentile"
        ]
    )


    merged[
        "t2m_vs_night_percentile_diff"
    ] = np.abs(
        merged[
            "t2m_p95_percentile"
        ]
        -
        merged[
            "night_p95_percentile"
        ]
    )


    # ========================================================
    # PRELIMINARY DISAGREEMENT CLASS
    # ========================================================
    #
    # These are descriptive pilot labels only.
    # They are NOT yet the final Phase-2 typology.
    # ========================================================

    conditions = [

        merged[
            "metric_percentile_range"
        ]
        <
        10,

        merged[
            "metric_percentile_range"
        ]
        <
        25,

    ]


    choices = [

        "high_agreement",

        "moderate_disagreement",

    ]


    merged[
        "pilot_metric_stability_class"
    ] = np.select(
        conditions,
        choices,
        default="high_disagreement",
    )


    # ========================================================
    # STRUCTURAL QA
    # ========================================================

    duplicates = int(
        merged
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
            f"Duplicate final city-years: "
            f"{duplicates}"
        )


    for year in PILOT_YEARS:

        subset = merged.loc[
            merged[
                "year"
            ]
            ==
            year
        ]


        if len(
            subset
        ) != EXPECTED_CITIES:

            raise RuntimeError(
                f"{year}: expected "
                f"{EXPECTED_CITIES} rows, "
                f"found {len(subset)}."
            )


        # Ranks must lie between 1 and 1100.

        for column in rank_columns:

            if (
                subset[
                    column
                ]
                .min()
                <
                1
                or
                subset[
                    column
                ]
                .max()
                >
                EXPECTED_CITIES
            ):

                raise RuntimeError(
                    f"Invalid rank range in "
                    f"{column}, {year}."
                )


        # Percentiles must remain 0-100.

        for column in percentile_columns:

            if (
                subset[
                    column
                ]
                .min()
                <
                0
                or
                subset[
                    column
                ]
                .max()
                >
                100
            ):

                raise RuntimeError(
                    f"Invalid percentile in "
                    f"{column}, {year}."
                )


    # ========================================================
    # YEAR SUMMARY
    # ========================================================

    summary_records = []


    for year, group in merged.groupby(
        "year",
        sort=True,
    ):

        # Spearman correlations are rank correlations.

        correlations = (
            group[
                [
                    "utci_p95_c",
                    "t2m_p95_c",
                    "night_tmean_p95_c",
                ]
            ]
            .corr(
                method="spearman"
            )
        )


        record = {

            "year":
                int(
                    year
                ),

            "cities":
                int(
                    len(
                        group
                    )
                ),

            "mean_utci_p95_c":
                float(
                    group[
                        "utci_p95_c"
                    ]
                    .mean()
                ),

            "mean_t2m_p95_c":
                float(
                    group[
                        "t2m_p95_c"
                    ]
                    .mean()
                ),

            "mean_night_p95_c":
                float(
                    group[
                        "night_tmean_p95_c"
                    ]
                    .mean()
                ),

            "median_metric_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ]
                    .median()
                ),

            "mean_metric_percentile_range":
                float(
                    group[
                        "metric_percentile_range"
                    ]
                    .mean()
                ),

            "p95_metric_percentile_range":
                float(
                    np.percentile(
                        group[
                            "metric_percentile_range"
                        ],
                        95,
                    )
                ),

            "high_agreement_count":
                int(
                    (
                        group[
                            "pilot_metric_stability_class"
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
                            "pilot_metric_stability_class"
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
                            "pilot_metric_stability_class"
                        ]
                        ==
                        "high_disagreement"
                    )
                    .sum()
                ),

            "spearman_utci_t2m":
                float(
                    correlations.loc[
                        "utci_p95_c",
                        "t2m_p95_c",
                    ]
                ),

            "spearman_utci_night":
                float(
                    correlations.loc[
                        "utci_p95_c",
                        "night_tmean_p95_c",
                    ]
                ),

            "spearman_t2m_night":
                float(
                    correlations.loc[
                        "t2m_p95_c",
                        "night_tmean_p95_c",
                    ]
                ),
        }


        summary_records.append(
            record
        )


    year_summary = pd.DataFrame(
        summary_records
    )


    # ========================================================
    # OUTPUT
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    merged = merged.sort_values(
        [
            "year",
            "city_id",
        ]
    )


    merged.to_parquet(
        OUTPUT_FILE,
        index=False,
    )


    year_summary.to_parquet(
        YEAR_SUMMARY_FILE,
        index=False,
    )


    qa = (
        merged[
            [
                "city_id",
                "year",

                "utci_qa_pass",
                "t2m_qa_pass",
                "night_qa_pass",
                "all_metrics_qa_pass",

                "utci_valid_hours",
                "utci_missing_hours",

                "t2m_valid_hours",
                "t2m_missing_hours",

                "complete_nights",

                "metric_percentile_range",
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
        "PHASE 2 MULTI-METRIC PILOT SUMMARY"
    )


    print(
        "ROWS:",
        len(
            merged
        ),
    )


    print(
        "CITIES:",
        merged[
            "city_id"
        ]
        .nunique(),
    )


    print(
        "YEARS:",
        sorted(
            merged[
                "year"
            ]
            .unique()
            .tolist()
        ),
    )


    print(
        "ALL-METRIC QA PASS:",
        int(
            merged[
                "all_metrics_qa_pass"
            ]
            .sum()
        ),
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


    # --------------------------------------------------------
    # Largest disagreements
    # --------------------------------------------------------

    banner(
        "TOP 25 CROSS-METRIC DISAGREEMENTS"
    )


    display_columns = [
        "year",
        "city_id",
    ]


    if "city_name" in merged.columns:

        display_columns.append(
            "city_name"
        )


    if "country" in merged.columns:

        display_columns.append(
            "country"
        )


    display_columns.extend(
        [

            "utci_p95_c",
            "utci_p95_percentile",

            "t2m_p95_c",
            "t2m_p95_percentile",

            "night_tmean_p95_c",
            "night_p95_percentile",

            "metric_percentile_range",

            "pilot_metric_stability_class",

        ]
    )


    print(
        merged
        .sort_values(
            "metric_percentile_range",
            ascending=False,
        )[
            display_columns
        ]
        .head(
            25
        )
        .to_string(
            index=False
        )
    )


    print(
        "\nMAIN OUTPUT:"
    )

    print(
        OUTPUT_FILE
    )


    print(
        "\nYEAR SUMMARY OUTPUT:"
    )

    print(
        YEAR_SUMMARY_FILE
    )


    print(
        "\nQA OUTPUT:"
    )

    print(
        QA_FILE
    )


    banner(
        "STEP 28 — PASS"
    )


if __name__ == "__main__":

    main()