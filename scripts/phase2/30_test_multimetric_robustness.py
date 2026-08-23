from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 30
#
# MULTI-METRIC ROBUSTNESS TEST
#
# PURPOSE
# ------------------------------------------------------------
# Test whether the Phase 2 pilot conclusion depends on using
# P95 as the ranking statistic.
#
# Ranking families:
#
# 1. MEAN
#       UTCI mean
#       T2m mean
#       nighttime mean
#
# 2. P90
#       UTCI P90
#       T2m P90
#       nighttime-mean P90
#
# 3. P95
#       UTCI P95
#       T2m P95
#       nighttime-mean P95
#
# 4. MODERATE EXCEEDANCE
#       UTCI hours >= 26 C
#       T2m hours >= 25 C
#       nights with mean >= 20 C
#
# 5. STRONG EXCEEDANCE
#       UTCI hours >= 32 C
#       T2m hours >= 30 C
#       nights with mean >= 22 C
#
# IMPORTANT
# ------------------------------------------------------------
# The physical thresholds are NOT equivalent quantities.
#
# The comparison is between each metric's European relative
# ranking, not between the raw counts themselves.
#
# No new climate data are downloaded.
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

INPUT_FILE = (
    PHASE2_ROOT
    / "processed"
    / "pilot_multimetric"
    / "phase2_multimetric_pilot_1991_2005_2020.parquet"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "processed"
    / "pilot_robustness"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)


CITY_OUTPUT = (
    OUTPUT_DIR
    / "phase2_multimetric_robustness_by_city_year.parquet"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "phase2_multimetric_robustness_summary.parquet"
)

FAMILY_CHANGE_OUTPUT = (
    OUTPUT_DIR
    / "phase2_multimetric_robustness_family_change.parquet"
)

CITY_CHANGE_OUTPUT = (
    OUTPUT_DIR
    / "phase2_multimetric_robustness_city_change.parquet"
)

QA_OUTPUT = (
    VALIDATION_DIR
    / "phase2_multimetric_robustness_qa.parquet"
)


# ============================================================
# EXPECTATIONS
# ============================================================

YEARS = [
    1991,
    2005,
    2020,
]

EXPECTED_CITIES = 1100

EXPECTED_ROWS = (
    EXPECTED_CITIES
    *
    len(YEARS)
)


# ============================================================
# ROBUSTNESS FAMILIES
# ============================================================

FAMILIES = {

    "mean": {

        "utci":
            "utci_mean_c",

        "t2m":
            "t2m_mean_c",

        "night":
            "night_tmean_mean_c",

    },

    "p90": {

        "utci":
            "utci_p90_c",

        "t2m":
            "t2m_p90_c",

        "night":
            "night_tmean_p90_c",

    },

    "p95": {

        "utci":
            "utci_p95_c",

        "t2m":
            "t2m_p95_c",

        "night":
            "night_tmean_p95_c",

    },

    "moderate_exceedance": {

        "utci":
            "utci_hours_ge_26",

        "t2m":
            "t2m_hours_ge_25",

        "night":
            "nights_tmean_ge_20",

    },

    "strong_exceedance": {

        "utci":
            "utci_hours_ge_32",

        "t2m":
            "t2m_hours_ge_30",

        "night":
            "nights_tmean_ge_22",

    },
}


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)


def percentile_rank(
    series,
):

    """
    Higher physical heat value = hotter.

    Output:
      coolest approaches 0
      hottest approaches 100
    """

    values = pd.to_numeric(
        series,
        errors="coerce",
    )


    if values.isna().any():

        raise RuntimeError(
            "Missing values encountered while ranking."
        )


    return (
        values
        .rank(
            method="average",
            ascending=True,
            pct=True,
        )
        *
        100.0
    )


def rank_hotter_first(
    series,
):

    values = pd.to_numeric(
        series,
        errors="coerce",
    )


    if values.isna().any():

        raise RuntimeError(
            "Missing values encountered while ranking."
        )


    return (
        values
        .rank(
            method="min",
            ascending=False,
        )
        .astype(int)
    )


# ============================================================
# INPUT QA
# ============================================================

def validate_input(
    df,
):

    if len(
        df
    ) != EXPECTED_ROWS:

        raise RuntimeError(
            f"Expected {EXPECTED_ROWS} rows, "
            f"found {len(df)}."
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
        pd.to_numeric(
            df[
                "year"
            ],
            errors="raise",
        )
        .astype(int)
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
            f"Duplicate city-years: {duplicates}"
        )


    if set(
        df[
            "year"
        ]
        .unique()
    ) != set(
        YEARS
    ):

        raise RuntimeError(
            "Pilot years do not match expected years."
        )


    for year in YEARS:

        count = (
            df.loc[
                df[
                    "year"
                ]
                ==
                year,
                "city_id",
            ]
            .nunique()
        )


        if count != EXPECTED_CITIES:

            raise RuntimeError(
                f"{year}: expected "
                f"{EXPECTED_CITIES} cities, "
                f"found {count}."
            )


    # Check every requested metric exists.

    missing_columns = []


    for family in FAMILIES.values():

        for column in family.values():

            if column not in df.columns:

                missing_columns.append(
                    column
                )


    if missing_columns:

        raise RuntimeError(
            "Missing robustness input columns:\n"
            +
            "\n".join(
                sorted(
                    set(
                        missing_columns
                    )
                )
            )
        )


    return df


# ============================================================
# BUILD FAMILY × CITY × YEAR RESULTS
# ============================================================

def build_family_results(
    df,
):

    records = []


    identity_columns = [
        column
        for column
        in [
            "city_name",
            "country",
            "un_m49_subregion",
        ]
        if column in df.columns
    ]


    for family_name, metrics in FAMILIES.items():

        banner(
            f"ROBUSTNESS FAMILY: {family_name}"
        )


        for year in YEARS:

            year_data = (
                df.loc[
                    df[
                        "year"
                    ]
                    ==
                    year
                ]
                .copy()
            )


            utci_col = metrics[
                "utci"
            ]

            t2m_col = metrics[
                "t2m"
            ]

            night_col = metrics[
                "night"
            ]


            # ------------------------------------------------
            # RAW VALUES
            # ------------------------------------------------

            utci_raw = pd.to_numeric(
                year_data[
                    utci_col
                ],
                errors="raise",
            )


            t2m_raw = pd.to_numeric(
                year_data[
                    t2m_col
                ],
                errors="raise",
            )


            night_raw = pd.to_numeric(
                year_data[
                    night_col
                ],
                errors="raise",
            )


            # ------------------------------------------------
            # PERCENTILES
            # ------------------------------------------------

            utci_pct = percentile_rank(
                utci_raw
            )

            t2m_pct = percentile_rank(
                t2m_raw
            )

            night_pct = percentile_rank(
                night_raw
            )


            # ------------------------------------------------
            # RANKS
            # ------------------------------------------------

            utci_rank = rank_hotter_first(
                utci_raw
            )

            t2m_rank = rank_hotter_first(
                t2m_raw
            )

            night_rank = rank_hotter_first(
                night_raw
            )


            # ------------------------------------------------
            # DISAGREEMENT
            # ------------------------------------------------

            percentiles = pd.DataFrame(
                {

                    "utci":
                        utci_pct.values,

                    "t2m":
                        t2m_pct.values,

                    "night":
                        night_pct.values,

                },
                index=year_data.index,
            )


            percentile_range = (
                percentiles.max(
                    axis=1
                )
                -
                percentiles.min(
                    axis=1
                )
            )


            ranks = pd.DataFrame(
                {

                    "utci":
                        utci_rank.values,

                    "t2m":
                        t2m_rank.values,

                    "night":
                        night_rank.values,

                },
                index=year_data.index,
            )


            rank_range = (
                ranks.max(
                    axis=1
                )
                -
                ranks.min(
                    axis=1
                )
            )


            # ------------------------------------------------
            # WRITE ROWS
            # ------------------------------------------------

            for position, (
                index,
                row
            ) in enumerate(
                year_data.iterrows()
            ):

                record = {

                    "city_id":
                        str(
                            row[
                                "city_id"
                            ]
                        ),

                    "year":
                        int(
                            year
                        ),

                    "family":
                        family_name,

                    "utci_source_metric":
                        utci_col,

                    "t2m_source_metric":
                        t2m_col,

                    "night_source_metric":
                        night_col,

                    "utci_raw":
                        float(
                            utci_raw.loc[
                                index
                            ]
                        ),

                    "t2m_raw":
                        float(
                            t2m_raw.loc[
                                index
                            ]
                        ),

                    "night_raw":
                        float(
                            night_raw.loc[
                                index
                            ]
                        ),

                    "utci_percentile":
                        float(
                            utci_pct.loc[
                                index
                            ]
                        ),

                    "t2m_percentile":
                        float(
                            t2m_pct.loc[
                                index
                            ]
                        ),

                    "night_percentile":
                        float(
                            night_pct.loc[
                                index
                            ]
                        ),

                    "utci_rank":
                        int(
                            utci_rank.loc[
                                index
                            ]
                        ),

                    "t2m_rank":
                        int(
                            t2m_rank.loc[
                                index
                            ]
                        ),

                    "night_rank":
                        int(
                            night_rank.loc[
                                index
                            ]
                        ),

                    "metric_percentile_range":
                        float(
                            percentile_range.loc[
                                index
                            ]
                        ),

                    "metric_rank_range":
                        int(
                            rank_range.loc[
                                index
                            ]
                        ),

                    "utci_vs_t2m_pct_diff":
                        float(
                            abs(
                                utci_pct.loc[
                                    index
                                ]
                                -
                                t2m_pct.loc[
                                    index
                                ]
                            )
                        ),

                    "utci_vs_night_pct_diff":
                        float(
                            abs(
                                utci_pct.loc[
                                    index
                                ]
                                -
                                night_pct.loc[
                                    index
                                ]
                            )
                        ),

                    "t2m_vs_night_pct_diff":
                        float(
                            abs(
                                t2m_pct.loc[
                                    index
                                ]
                                -
                                night_pct.loc[
                                    index
                                ]
                            )
                        ),
                }


                for column in identity_columns:

                    record[
                        column
                    ] = row[
                        column
                    ]


                records.append(
                    record
                )


    return pd.DataFrame(
        records
    )


# ============================================================
# FAMILY × YEAR SUMMARY
# ============================================================

def build_summary(
    results,
):

    rows = []


    for (
        family,
        year
    ), group in results.groupby(
        [
            "family",
            "year",
        ],
        sort=True,
    ):


        raw_correlations = (
            group[
                [
                    "utci_raw",
                    "t2m_raw",
                    "night_raw",
                ]
            ]
            .corr(
                method="spearman"
            )
        )


        ranges = pd.to_numeric(
            group[
                "metric_percentile_range"
            ],
            errors="raise",
        )


        rows.append(
            {

                "family":
                    family,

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

                "median_percentile_range":
                    float(
                        ranges.median()
                    ),

                "mean_percentile_range":
                    float(
                        ranges.mean()
                    ),

                "p90_percentile_range":
                    float(
                        np.percentile(
                            ranges,
                            90,
                        )
                    ),

                "p95_percentile_range":
                    float(
                        np.percentile(
                            ranges,
                            95,
                        )
                    ),

                "cities_range_ge_10":
                    int(
                        (
                            ranges
                            >=
                            10
                        )
                        .sum()
                    ),

                "cities_range_ge_25":
                    int(
                        (
                            ranges
                            >=
                            25
                        )
                        .sum()
                    ),

                "cities_range_ge_40":
                    int(
                        (
                            ranges
                            >=
                            40
                        )
                        .sum()
                    ),

                "spearman_utci_t2m":
                    float(
                        raw_correlations.loc[
                            "utci_raw",
                            "t2m_raw",
                        ]
                    ),

                "spearman_utci_night":
                    float(
                        raw_correlations.loc[
                            "utci_raw",
                            "night_raw",
                        ]
                    ),

                "spearman_t2m_night":
                    float(
                        raw_correlations.loc[
                            "t2m_raw",
                            "night_raw",
                        ]
                    ),
            }
        )


    return pd.DataFrame(
        rows
    )


# ============================================================
# 1991 -> 2020 FAMILY CHANGES
# ============================================================

def build_family_changes(
    summary,
):

    rows = []


    for family in FAMILIES:

        sub = (
            summary.loc[
                summary[
                    "family"
                ]
                ==
                family
            ]
            .set_index(
                "year"
            )
        )


        if not set(
            YEARS
        ).issubset(
            sub.index
        ):

            raise RuntimeError(
                f"Missing year for family {family}."
            )


        rows.append(
            {

                "family":
                    family,

                "mean_disagreement_1991":
                    float(
                        sub.loc[
                            1991,
                            "mean_percentile_range",
                        ]
                    ),

                "mean_disagreement_2020":
                    float(
                        sub.loc[
                            2020,
                            "mean_percentile_range",
                        ]
                    ),

                "mean_disagreement_change":
                    float(
                        sub.loc[
                            2020,
                            "mean_percentile_range",
                        ]
                        -
                        sub.loc[
                            1991,
                            "mean_percentile_range",
                        ]
                    ),

                "median_disagreement_change":
                    float(
                        sub.loc[
                            2020,
                            "median_percentile_range",
                        ]
                        -
                        sub.loc[
                            1991,
                            "median_percentile_range",
                        ]
                    ),

                "p95_disagreement_change":
                    float(
                        sub.loc[
                            2020,
                            "p95_percentile_range",
                        ]
                        -
                        sub.loc[
                            1991,
                            "p95_percentile_range",
                        ]
                    ),

                "utci_t2m_correlation_change":
                    float(
                        sub.loc[
                            2020,
                            "spearman_utci_t2m",
                        ]
                        -
                        sub.loc[
                            1991,
                            "spearman_utci_t2m",
                        ]
                    ),

                "utci_night_correlation_change":
                    float(
                        sub.loc[
                            2020,
                            "spearman_utci_night",
                        ]
                        -
                        sub.loc[
                            1991,
                            "spearman_utci_night",
                        ]
                    ),

                "t2m_night_correlation_change":
                    float(
                        sub.loc[
                            2020,
                            "spearman_t2m_night",
                        ]
                        -
                        sub.loc[
                            1991,
                            "spearman_t2m_night",
                        ]
                    ),
            }
        )


    return pd.DataFrame(
        rows
    )


# ============================================================
# CITY-LEVEL ROBUSTNESS OF DISAGREEMENT CHANGE
# ============================================================

def build_city_changes(
    results,
):

    records = []


    identity_columns = [
        column
        for column
        in [
            "city_name",
            "country",
            "un_m49_subregion",
        ]
        if column in results.columns
    ]


    for (
        city_id,
        family
    ), group in results.groupby(
        [
            "city_id",
            "family",
        ],
        sort=True,
    ):

        group = group.set_index(
            "year"
        )


        if (
            1991 not in group.index
            or
            2020 not in group.index
        ):

            raise RuntimeError(
                f"Missing temporal endpoint for "
                f"{city_id}, {family}."
            )


        record = {

            "city_id":
                str(
                    city_id
                ),

            "family":
                family,

            "disagreement_1991":
                float(
                    group.loc[
                        1991,
                        "metric_percentile_range",
                    ]
                ),

            "disagreement_2020":
                float(
                    group.loc[
                        2020,
                        "metric_percentile_range",
                    ]
                ),
        }


        record[
            "disagreement_change_1991_2020"
        ] = (
            record[
                "disagreement_2020"
            ]
            -
            record[
                "disagreement_1991"
            ]
        )


        for column in identity_columns:

            values = (
                group[
                    column
                ]
                .dropna()
            )


            record[
                column
            ] = (
                values.iloc[
                    0
                ]
                if not values.empty
                else None
            )


        records.append(
            record
        )


    long_change = pd.DataFrame(
        records
    )


    pivot = (
        long_change
        .pivot(
            index="city_id",
            columns="family",
            values="disagreement_change_1991_2020",
        )
        .reset_index()
    )


    pivot.columns.name = None


    rename = {

        family:
            f"change_{family}"

        for family in FAMILIES
    }


    pivot = pivot.rename(
        columns=rename
    )


    identity = (
        long_change[
            [
                "city_id",
            ]
            +
            identity_columns
        ]
        .drop_duplicates(
            "city_id"
        )
    )


    pivot = pivot.merge(
        identity,
        how="left",
        on="city_id",
        validate="one_to_one",
    )


    change_columns = [

        f"change_{family}"

        for family
        in FAMILIES

    ]


    pivot[
        "families_with_increasing_disagreement"
    ] = (
        pivot[
            change_columns
        ]
        .gt(
            0
        )
        .sum(
            axis=1
        )
    )


    pivot[
        "families_with_change_ge_10"
    ] = (
        pivot[
            change_columns
        ]
        .ge(
            10
        )
        .sum(
            axis=1
        )
    )


    pivot[
        "mean_disagreement_change_across_families"
    ] = (
        pivot[
            change_columns
        ]
        .mean(
            axis=1
        )
    )


    pivot[
        "median_disagreement_change_across_families"
    ] = (
        pivot[
            change_columns
        ]
        .median(
            axis=1
        )
    )


    return pivot


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 30 — MULTI-METRIC ROBUSTNESS"
    )


    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            INPUT_FILE
        )


    df = pd.read_parquet(
        INPUT_FILE
    )


    df = validate_input(
        df
    )


    print(
        "\nINPUT ROWS:",
        len(
            df
        ),
    )

    print(
        "CITIES:",
        df[
            "city_id"
        ]
        .nunique(),
    )

    print(
        "YEARS:",
        sorted(
            df[
                "year"
            ]
            .unique()
            .tolist()
        ),
    )

    print(
        "ROBUSTNESS FAMILIES:",
        list(
            FAMILIES
        ),
    )


    # ========================================================
    # FAMILY RESULTS
    # ========================================================

    results = build_family_results(
        df
    )


    expected_result_rows = (
        EXPECTED_ROWS
        *
        len(
            FAMILIES
        )
    )


    if len(
        results
    ) != expected_result_rows:

        raise RuntimeError(
            f"Expected {expected_result_rows} robustness rows, "
            f"found {len(results)}."
        )


    # ========================================================
    # SUMMARIES
    # ========================================================

    summary = build_summary(
        results
    )


    family_changes = build_family_changes(
        summary
    )


    city_changes = build_city_changes(
        results
    )


    if len(
        city_changes
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} city robustness rows, "
            f"found {len(city_changes)}."
        )


    # ========================================================
    # DESCRIPTIVE ROBUSTNESS VERDICT
    # ========================================================

    increasing_families = int(
        (
            family_changes[
                "mean_disagreement_change"
            ]
            >
            0
        )
        .sum()
    )


    weakening_utci_night = int(
        (
            family_changes[
                "utci_night_correlation_change"
            ]
            <
            0
        )
        .sum()
    )


    weakening_t2m_night = int(
        (
            family_changes[
                "t2m_night_correlation_change"
            ]
            <
            0
        )
        .sum()
    )


    family_count = len(
        FAMILIES
    )


    if (
        increasing_families
        >=
        4
        and
        weakening_utci_night
        >=
        4
        and
        weakening_t2m_night
        >=
        4
    ):

        robustness_label = (
            "strongly_robust"
        )

    elif (
        increasing_families
        >=
        3
    ):

        robustness_label = (
            "partially_robust"
        )

    else:

        robustness_label = (
            "statistic_sensitive"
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


    results.to_parquet(
        CITY_OUTPUT,
        index=False,
    )


    summary.to_parquet(
        SUMMARY_OUTPUT,
        index=False,
    )


    family_changes.to_parquet(
        FAMILY_CHANGE_OUTPUT,
        index=False,
    )


    city_changes.to_parquet(
        CITY_CHANGE_OUTPUT,
        index=False,
    )


    qa = pd.DataFrame(
        [
            {

                "expected_cities":
                    EXPECTED_CITIES,

                "actual_cities":
                    int(
                        df[
                            "city_id"
                        ]
                        .nunique()
                    ),

                "families":
                    family_count,

                "families_with_increased_mean_disagreement":
                    increasing_families,

                "families_with_weaker_utci_night_correlation":
                    weakening_utci_night,

                "families_with_weaker_t2m_night_correlation":
                    weakening_t2m_night,

                "pilot_robustness_label":
                    robustness_label,

            }
        ]
    )


    qa.to_parquet(
        QA_OUTPUT,
        index=False,
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "ROBUSTNESS FAMILY × YEAR SUMMARY"
    )


    print(
        summary.to_string(
            index=False
        )
    )


    banner(
        "1991 → 2020 ROBUSTNESS CHANGES"
    )


    print(
        family_changes.to_string(
            index=False
        )
    )


    banner(
        "ROBUSTNESS VERDICT"
    )


    print(
        "FAMILIES TESTED:",
        family_count,
    )


    print(
        "FAMILIES WITH INCREASED "
        "MEAN DISAGREEMENT:",
        increasing_families,
    )


    print(
        "FAMILIES WITH WEAKER "
        "UTCI ↔ NIGHT CORRELATION:",
        weakening_utci_night,
    )


    print(
        "FAMILIES WITH WEAKER "
        "T2M ↔ NIGHT CORRELATION:",
        weakening_t2m_night,
    )


    print(
        "PILOT ROBUSTNESS LABEL:",
        robustness_label,
    )


    banner(
        "CITIES WITH MOST ROBUST INCREASE "
        "IN DISAGREEMENT"
    )


    display_columns = [
        "city_id",
    ]


    if (
        "city_name"
        in city_changes.columns
    ):

        display_columns.append(
            "city_name"
        )


    if (
        "country"
        in city_changes.columns
    ):

        display_columns.append(
            "country"
        )


    display_columns.extend(
        [

            "families_with_increasing_disagreement",

            "families_with_change_ge_10",

            "mean_disagreement_change_across_families",

            "median_disagreement_change_across_families",

        ]
    )


    print(
        city_changes
        .sort_values(
            [
                "families_with_change_ge_10",
                "mean_disagreement_change_across_families",
            ],
            ascending=[
                False,
                False,
            ],
        )[
            display_columns
        ]
        .head(
            30
        )
        .to_string(
            index=False
        )
    )


    print(
        "\nCITY-YEAR FAMILY OUTPUT:"
    )

    print(
        CITY_OUTPUT
    )


    print(
        "\nSUMMARY OUTPUT:"
    )

    print(
        SUMMARY_OUTPUT
    )


    print(
        "\nFAMILY CHANGE OUTPUT:"
    )

    print(
        FAMILY_CHANGE_OUTPUT
    )


    print(
        "\nCITY CHANGE OUTPUT:"
    )

    print(
        CITY_CHANGE_OUTPUT
    )


    print(
        "\nQA OUTPUT:"
    )

    print(
        QA_OUTPUT
    )


    banner(
        "STEP 30 — PASS"
    )


if __name__ == "__main__":

    main()