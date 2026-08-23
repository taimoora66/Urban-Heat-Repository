from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 46
#
# CITY RANK MOBILITY AND TRAJECTORY STABILITY
#
# STUDY:
#   1991-2025
#   1,100 cities
#
# METRICS:
#   UTCI P95
#   T2M P95
#   Night Tmean P95
#
# QUESTIONS:
#   - Which cities remain consistently hot?
#   - Which cities move strongly in rank?
#   - Which cities persist in the top/bottom decile?
#   - Which cities cross into/out of the hottest decile?
#   - Do rank trajectories differ across metrics?
#
# IMPORTANT:
#   Rank 1 = hottest city in that year.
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

ANALYSIS_DIR = (
    PHASE2_ROOT
    / "analysis"
    / "rank_mobility"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


CITY_METRIC_FILE = (
    ANALYSIS_DIR
    / "phase2_city_metric_rank_mobility.parquet"
)

CITY_CROSSMETRIC_FILE = (
    ANALYSIS_DIR
    / "phase2_city_crossmetric_rank_mobility.parquet"
)

YEAR_MOBILITY_FILE = (
    ANALYSIS_DIR
    / "phase2_rank_mobility_year_summary.parquet"
)

TOP_DECILE_TRANSITIONS_FILE = (
    ANALYSIS_DIR
    / "phase2_top_decile_transitions.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_rank_mobility_qa.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_rank_mobility_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_rank_mobility_log.json"
)


START_YEAR = 1991
END_YEAR = 2025

YEARS = list(
    range(
        START_YEAR,
        END_YEAR + 1,
    )
)

EXPECTED_ROWS = 38500
EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35

TOP_DECILE_N = 110
BOTTOM_DECILE_START = 991


RANKS = {

    "UTCI":
        "utci_rank",

    "T2M":
        "t2m_rank",

    "NIGHT":
        "night_rank",

}


PERCENTILES = {

    "UTCI":
        "utci_percentile",

    "T2M":
        "t2m_percentile",

    "NIGHT":
        "night_percentile",

}


def banner(text):

    print(
        "\n"
        +
        "=" * 96
    )

    print(text)

    print(
        "=" * 96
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


def validate_input(
    df,
):

    required = {
        "city_id",
        "year",
        *RANKS.values(),
        *PERCENTILES.values(),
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
            "Missing rank-mobility columns: "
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
            f"Rows {len(df):,} != "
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
            "City count mismatch."
        )


    if sorted(
        df[
            "year"
        ].unique()
    ) != YEARS:

        raise RuntimeError(
            "Year coverage mismatch."
        )


    if (
        df
        .duplicated(
            [
                "city_id",
                "year",
            ]
        )
        .any()
    ):

        raise RuntimeError(
            "Duplicate city-years."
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

        raise RuntimeError(
            "One or more cities do not have 35 years."
        )


    for rank_column in RANKS.values():

        if (
            df[
                rank_column
            ]
            .isna()
            .any()
        ):

            raise RuntimeError(
                f"{rank_column} contains missing values."
            )


        outside = (
            (
                df[
                    rank_column
                ]
                <
                1
            )
            |
            (
                df[
                    rank_column
                ]
                >
                EXPECTED_CITIES
            )
        )


        if outside.any():

            raise RuntimeError(
                f"{rank_column} outside valid range."
            )


def longest_true_run(
    values,
):

    longest = 0
    current = 0


    for value in values:

        if bool(value):

            current += 1

            longest = max(
                longest,
                current,
            )

        else:

            current = 0


    return int(
        longest
    )


def count_state_entries(
    values,
):

    values = np.asarray(
        values,
        dtype=bool,
    )


    if len(
        values
    ) == 0:

        return 0


    entries = int(
        values[
            0
        ]
    )


    if len(
        values
    ) > 1:

        entries += int(
            (
                (~values[
                    :-1
                ])
                &
                values[
                    1:
                ]
            )
            .sum()
        )


    return entries


def count_state_exits(
    values,
):

    values = np.asarray(
        values,
        dtype=bool,
    )


    if len(
        values
    ) <= 1:

        return 0


    return int(
        (
            values[
                :-1
            ]
            &
            (~values[
                1:
            ])
        )
        .sum()
    )


def build_city_metric_mobility(
    df,
):

    identity_candidates = [

        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "scope_latitude",
        "scope_longitude",

    ]


    identity_columns = [

        column
        for column
        in identity_candidates
        if column in df.columns

    ]


    identity = (
        df[
            identity_columns
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .set_index(
            "city_id"
        )
    )


    records = []


    grouped = (
        df
        .sort_values(
            [
                "city_id",
                "year",
            ]
        )
        .groupby(
            "city_id",
            sort=True,
        )
    )


    for index, (
        city_id,
        group,
    ) in enumerate(
        grouped,
        start=1,
    ):

        for dimension in RANKS:

            rank_column = (
                RANKS[
                    dimension
                ]
            )


            percentile_column = (
                PERCENTILES[
                    dimension
                ]
            )


            ranks = (
                group[
                    rank_column
                ]
                .to_numpy(
                    dtype=float
                )
            )


            percentiles = (
                group[
                    percentile_column
                ]
                .to_numpy(
                    dtype=float
                )
            )


            top_decile = (
                ranks
                <=
                TOP_DECILE_N
            )


            bottom_decile = (
                ranks
                >=
                BOTTOM_DECILE_START
            )


            annual_rank_change = np.diff(
                ranks
            )


            annual_absolute_change = np.abs(
                annual_rank_change
            )


            rank_1991 = float(
                ranks[
                    0
                ]
            )


            rank_2025 = float(
                ranks[
                    -1
                ]
            )


            # Negative means movement toward hotter rank 1.
            endpoint_rank_change = (
                rank_2025
                -
                rank_1991
            )


            record = {

                "city_id":
                    str(
                        city_id
                    ),

                "dimension":
                    dimension,

                "rank_1991":
                    rank_1991,

                "rank_2025":
                    rank_2025,

                "endpoint_rank_change":
                    float(
                        endpoint_rank_change
                    ),

                "endpoint_absolute_rank_change":
                    float(
                        abs(
                            endpoint_rank_change
                        )
                    ),

                "mean_rank":
                    float(
                        ranks.mean()
                    ),

                "median_rank":
                    float(
                        np.median(
                            ranks
                        )
                    ),

                "rank_sd":
                    float(
                        ranks.std(
                            ddof=0
                        )
                    ),

                "minimum_rank":
                    float(
                        ranks.min()
                    ),

                "maximum_rank":
                    float(
                        ranks.max()
                    ),

                "rank_range":
                    float(
                        ranks.max()
                        -
                        ranks.min()
                    ),

                "mean_annual_absolute_rank_change":
                    float(
                        annual_absolute_change.mean()
                    ),

                "median_annual_absolute_rank_change":
                    float(
                        np.median(
                            annual_absolute_change
                        )
                    ),

                "maximum_annual_absolute_rank_change":
                    float(
                        annual_absolute_change.max()
                    ),

                "top_decile_years":
                    int(
                        top_decile.sum()
                    ),

                "top_decile_percent":
                    float(
                        top_decile.mean()
                        *
                        100.0
                    ),

                "bottom_decile_years":
                    int(
                        bottom_decile.sum()
                    ),

                "bottom_decile_percent":
                    float(
                        bottom_decile.mean()
                        *
                        100.0
                    ),

                "longest_top_decile_run":
                    longest_true_run(
                        top_decile
                    ),

                "longest_bottom_decile_run":
                    longest_true_run(
                        bottom_decile
                    ),

                "top_decile_entries":
                    count_state_entries(
                        top_decile
                    ),

                "top_decile_exits":
                    count_state_exits(
                        top_decile
                    ),

                "bottom_decile_entries":
                    count_state_entries(
                        bottom_decile
                    ),

                "bottom_decile_exits":
                    count_state_exits(
                        bottom_decile
                    ),

                "ever_top_decile":
                    bool(
                        top_decile.any()
                    ),

                "always_top_decile":
                    bool(
                        top_decile.all()
                    ),

                "ever_bottom_decile":
                    bool(
                        bottom_decile.any()
                    ),

                "always_bottom_decile":
                    bool(
                        bottom_decile.all()
                    ),

                "mean_percentile":
                    float(
                        percentiles.mean()
                    ),

                "percentile_sd":
                    float(
                        percentiles.std(
                            ddof=0
                        )
                    ),

                "percentile_range":
                    float(
                        percentiles.max()
                        -
                        percentiles.min()
                    ),

            }


            if city_id in identity.index:

                row = identity.loc[
                    city_id
                ]


                for column in identity.columns:

                    record[
                        column
                    ] = (
                        row[
                            column
                        ]
                    )


            records.append(
                record
            )


        if (
            index == 1
            or
            index % 100 == 0
            or
            index == EXPECTED_CITIES
        ):

            print(
                "CITY MOBILITY:",
                index,
                "/",
                EXPECTED_CITIES,
            )


    result = pd.DataFrame(
        records
    )


    expected = (
        EXPECTED_CITIES
        *
        len(
            RANKS
        )
    )


    if len(
        result
    ) != expected:

        raise RuntimeError(
            f"City-metric rows "
            f"{len(result)} != "
            f"{expected}"
        )


    return result


def build_crossmetric_mobility(
    city_metric,
):

    measures = [

        "endpoint_rank_change",
        "endpoint_absolute_rank_change",
        "mean_rank",
        "rank_sd",
        "rank_range",
        "mean_annual_absolute_rank_change",
        "top_decile_years",
        "longest_top_decile_run",
        "mean_percentile",
        "percentile_sd",
        "percentile_range",

    ]


    base_identity = (

        city_metric[
            [
                column
                for column
                in [

                    "city_id",
                    "city_name",
                    "country",
                    "un_m49_subregion",
                    "population_2025",

                ]
                if column
                in city_metric.columns
            ]
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
    )


    wide_parts = []


    for measure in measures:

        pivot = (
            city_metric
            .pivot(
                index="city_id",
                columns="dimension",
                values=measure,
            )
            .reset_index()
        )


        pivot.columns = [

            (
                column
                if column
                ==
                "city_id"
                else
                f"{str(column).lower()}_{measure}"
            )

            for column in pivot.columns

        ]


        wide_parts.append(
            pivot
        )


    result = (
        base_identity
        .copy()
    )


    for part in wide_parts:

        result = result.merge(
            part,
            on="city_id",
            how="left",
            validate="one_to_one",
        )


    # ========================================================
    # CROSS-METRIC DIFFERENCES
    # ========================================================

    result[
        "endpoint_change_range_across_metrics"
    ] = (
        result[
            [
                "utci_endpoint_rank_change",
                "t2m_endpoint_rank_change",
                "night_endpoint_rank_change",
            ]
        ]
        .max(
            axis=1
        )
        -
        result[
            [
                "utci_endpoint_rank_change",
                "t2m_endpoint_rank_change",
                "night_endpoint_rank_change",
            ]
        ]
        .min(
            axis=1
        )
    )


    result[
        "rank_sd_range_across_metrics"
    ] = (
        result[
            [
                "utci_rank_sd",
                "t2m_rank_sd",
                "night_rank_sd",
            ]
        ]
        .max(
            axis=1
        )
        -
        result[
            [
                "utci_rank_sd",
                "t2m_rank_sd",
                "night_rank_sd",
            ]
        ]
        .min(
            axis=1
        )
    )


    result[
        "mean_rank_range_across_metrics"
    ] = (
        result[
            [
                "utci_mean_rank",
                "t2m_mean_rank",
                "night_mean_rank",
            ]
        ]
        .max(
            axis=1
        )
        -
        result[
            [
                "utci_mean_rank",
                "t2m_mean_rank",
                "night_mean_rank",
            ]
        ]
        .min(
            axis=1
        )
    )


    result[
        "top_decile_year_range_across_metrics"
    ] = (
        result[
            [
                "utci_top_decile_years",
                "t2m_top_decile_years",
                "night_top_decile_years",
            ]
        ]
        .max(
            axis=1
        )
        -
        result[
            [
                "utci_top_decile_years",
                "t2m_top_decile_years",
                "night_top_decile_years",
            ]
        ]
        .min(
            axis=1
        )
    )


    return result


def build_year_mobility(
    df,
):

    records = []


    for dimension, rank_column in RANKS.items():

        subset = (
            df[
                [
                    "city_id",
                    "year",
                    rank_column,
                ]
            ]
            .copy()
            .sort_values(
                [
                    "city_id",
                    "year",
                ]
            )
        )


        subset[
            "previous_rank"
        ] = (
            subset
            .groupby(
                "city_id"
            )[
                rank_column
            ]
            .shift(
                1
            )
        )


        subset[
            "annual_rank_change"
        ] = (
            subset[
                rank_column
            ]
            -
            subset[
                "previous_rank"
            ]
        )


        subset[
            "annual_absolute_rank_change"
        ] = (
            subset[
                "annual_rank_change"
            ]
            .abs()
        )


        subset = subset.loc[
            subset[
                "year"
            ]
            >
            START_YEAR
        ]


        for year, group in subset.groupby(
            "year",
            sort=True,
        ):

            records.append(
                {

                    "dimension":
                        dimension,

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

                    "mean_absolute_rank_change":
                        float(
                            group[
                                "annual_absolute_rank_change"
                            ].mean()
                        ),

                    "median_absolute_rank_change":
                        float(
                            group[
                                "annual_absolute_rank_change"
                            ].median()
                        ),

                    "p90_absolute_rank_change":
                        float(
                            group[
                                "annual_absolute_rank_change"
                            ].quantile(
                                0.90
                            )
                        ),

                    "maximum_absolute_rank_change":
                        float(
                            group[
                                "annual_absolute_rank_change"
                            ].max()
                        ),
                }
            )


    return pd.DataFrame(
        records
    )


def build_top_decile_transitions(
    df,
):

    records = []


    for dimension, rank_column in RANKS.items():

        subset = (
            df[
                [
                    "city_id",
                    "year",
                    rank_column,
                ]
            ]
            .copy()
            .sort_values(
                [
                    "city_id",
                    "year",
                ]
            )
        )


        subset[
            "top_decile"
        ] = (
            subset[
                rank_column
            ]
            <=
            TOP_DECILE_N
        )


        subset[
            "previous_top_decile"
        ] = (
            subset
            .groupby(
                "city_id"
            )[
                "top_decile"
            ]
            .shift(
                1
            )
        )


        subset = subset.loc[
            subset[
                "year"
            ]
            >
            START_YEAR
        ].copy()


        subset[
            "entered_top_decile"
        ] = (
            (
                subset[
                    "previous_top_decile"
                ]
                ==
                False
            )
            &
            (
                subset[
                    "top_decile"
                ]
                ==
                True
            )
        )


        subset[
            "exited_top_decile"
        ] = (
            (
                subset[
                    "previous_top_decile"
                ]
                ==
                True
            )
            &
            (
                subset[
                    "top_decile"
                ]
                ==
                False
            )
        )


        for year, group in subset.groupby(
            "year",
            sort=True,
        ):

            records.append(
                {

                    "dimension":
                        dimension,

                    "year":
                        int(
                            year
                        ),

                    "top_decile_cities":
                        int(
                            group[
                                "top_decile"
                            ].sum()
                        ),

                    "entered_top_decile":
                        int(
                            group[
                                "entered_top_decile"
                            ].sum()
                        ),

                    "exited_top_decile":
                        int(
                            group[
                                "exited_top_decile"
                            ].sum()
                        ),
                }
            )


    return pd.DataFrame(
        records
    )


def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 46 — CITY RANK MOBILITY"
    )


    ANALYSIS_DIR.mkdir(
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


    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            INPUT_FILE
        )


    df = pd.read_parquet(
        INPUT_FILE
    )


    validate_input(
        df
    )


    print(
        "\nROWS:",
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


    # ========================================================
    # CITY × METRIC MOBILITY
    # ========================================================

    banner(
        "BUILDING CITY-METRIC MOBILITY TABLE"
    )


    city_metric = (
        build_city_metric_mobility(
            df
        )
    )


    city_metric.to_parquet(
        CITY_METRIC_FILE,
        index=False,
    )


    # ========================================================
    # CROSS-METRIC MOBILITY
    # ========================================================

    crossmetric = (
        build_crossmetric_mobility(
            city_metric
        )
    )


    crossmetric.to_parquet(
        CITY_CROSSMETRIC_FILE,
        index=False,
    )


    # ========================================================
    # YEARLY MOBILITY
    # ========================================================

    year_mobility = (
        build_year_mobility(
            df
        )
    )


    year_mobility.to_parquet(
        YEAR_MOBILITY_FILE,
        index=False,
    )


    # ========================================================
    # TOP-DECILE TRANSITIONS
    # ========================================================

    transitions = (
        build_top_decile_transitions(
            df
        )
    )


    transitions.to_parquet(
        TOP_DECILE_TRANSITIONS_FILE,
        index=False,
    )


    # ========================================================
    # QA
    # ========================================================

    expected_city_metric_rows = (
        EXPECTED_CITIES
        *
        len(
            RANKS
        )
    )


    expected_year_mobility_rows = (
        (
            EXPECTED_YEARS
            -
            1
        )
        *
        len(
            RANKS
        )
    )


    qa = pd.DataFrame(
        [

            {

                "check":
                    "city_metric_rows",

                "observed":
                    len(
                        city_metric
                    ),

                "expected":
                    expected_city_metric_rows,

                "pass":
                    len(
                        city_metric
                    )
                    ==
                    expected_city_metric_rows,
            },

            {

                "check":
                    "crossmetric_rows",

                "observed":
                    len(
                        crossmetric
                    ),

                "expected":
                    EXPECTED_CITIES,

                "pass":
                    len(
                        crossmetric
                    )
                    ==
                    EXPECTED_CITIES,
            },

            {

                "check":
                    "year_mobility_rows",

                "observed":
                    len(
                        year_mobility
                    ),

                "expected":
                    expected_year_mobility_rows,

                "pass":
                    len(
                        year_mobility
                    )
                    ==
                    expected_year_mobility_rows,
            },

            {

                "check":
                    "transition_rows",

                "observed":
                    len(
                        transitions
                    ),

                "expected":
                    expected_year_mobility_rows,

                "pass":
                    len(
                        transitions
                    )
                    ==
                    expected_year_mobility_rows,
            },

            {

                "check":
                    "missing_rank_mobility_values",

                "observed":
                    int(
                        city_metric[
                            [
                                "rank_1991",
                                "rank_2025",
                                "rank_sd",
                                "rank_range",
                                "mean_annual_absolute_rank_change",
                            ]
                        ]
                        .isna()
                        .any(
                            axis=1
                        )
                        .sum()
                    ),

                "expected":
                    0,

                "pass":
                    not city_metric[
                        [
                            "rank_1991",
                            "rank_2025",
                            "rank_sd",
                            "rank_range",
                            "mean_annual_absolute_rank_change",
                        ]
                    ]
                    .isna()
                    .any(
                        axis=1
                    )
                    .any(),
            },
        ]
    )


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    overall_pass = bool(
        qa[
            "pass"
        ].all()
    )


    # ========================================================
    # METRIC SUMMARY
    # ========================================================

    metric_records = []


    for dimension, group in city_metric.groupby(
        "dimension",
        sort=False,
    ):

        metric_records.append(
            {

                "dimension":
                    dimension,

                "cities":
                    int(
                        len(
                            group
                        )
                    ),

                "mean_rank_sd":
                    float(
                        group[
                            "rank_sd"
                        ].mean()
                    ),

                "median_rank_sd":
                    float(
                        group[
                            "rank_sd"
                        ].median()
                    ),

                "mean_rank_range":
                    float(
                        group[
                            "rank_range"
                        ].mean()
                    ),

                "median_rank_range":
                    float(
                        group[
                            "rank_range"
                        ].median()
                    ),

                "mean_annual_absolute_rank_change":
                    float(
                        group[
                            "mean_annual_absolute_rank_change"
                        ].mean()
                    ),

                "median_endpoint_absolute_rank_change":
                    float(
                        group[
                            "endpoint_absolute_rank_change"
                        ].median()
                    ),

                "cities_ever_top_decile":
                    int(
                        group[
                            "ever_top_decile"
                        ].sum()
                    ),

                "cities_always_top_decile":
                    int(
                        group[
                            "always_top_decile"
                        ].sum()
                    ),

                "cities_ever_bottom_decile":
                    int(
                        group[
                            "ever_bottom_decile"
                        ].sum()
                    ),

                "cities_always_bottom_decile":
                    int(
                        group[
                            "always_bottom_decile"
                        ].sum()
                    ),

                "median_top_decile_years":
                    float(
                        group[
                            "top_decile_years"
                        ].median()
                    ),

                "maximum_top_decile_years":
                    int(
                        group[
                            "top_decile_years"
                        ].max()
                    ),
            }
        )


    metric_summary = pd.DataFrame(
        metric_records
    )


    # ========================================================
    # MOST MOBILE CITIES
    # ========================================================

    top_mobile = (
        crossmetric
        .sort_values(
            "endpoint_change_range_across_metrics",
            ascending=False,
        )
        .head(
            20
        )
    )


    most_variable = (
        crossmetric
        .sort_values(
            "mean_rank_range_across_metrics",
            ascending=False,
        )
        .head(
            20
        )
    )


    # ========================================================
    # SUMMARY JSON
    # ========================================================

    summary = {

        "created_utc":
            utc_now(),

        "study_period":
            "1991-2025",

        "cities":
            EXPECTED_CITIES,

        "metrics":
            list(
                RANKS.keys()
            ),

        "top_decile_definition":
            "rank <= 110",

        "bottom_decile_definition":
            "rank >= 991",

        "metric_summary":
            metric_summary.to_dict(
                orient="records"
            ),

        "median_crossmetric_endpoint_change_range":
            float(
                crossmetric[
                    "endpoint_change_range_across_metrics"
                ].median()
            ),

        "mean_crossmetric_endpoint_change_range":
            float(
                crossmetric[
                    "endpoint_change_range_across_metrics"
                ].mean()
            ),

        "median_mean_rank_range_across_metrics":
            float(
                crossmetric[
                    "mean_rank_range_across_metrics"
                ].median()
            ),

        "overall_pass":
            overall_pass,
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

            "overall_pass":
                overall_pass,

            "city_metric_rows":
                len(
                    city_metric
                ),

        }
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "RANK-MOBILITY SUMMARY BY METRIC"
    )


    print(
        metric_summary.to_string(
            index=False
        )
    )


    banner(
        "CROSS-METRIC MOBILITY"
    )


    print(
        "MEDIAN RANGE OF 1991-2025 "
        "RANK CHANGE ACROSS METRICS:",
        round(
            float(
                crossmetric[
                    "endpoint_change_range_across_metrics"
                ].median()
            ),
            2,
        )
    )


    print(
        "MEAN RANGE OF 1991-2025 "
        "RANK CHANGE ACROSS METRICS:",
        round(
            float(
                crossmetric[
                    "endpoint_change_range_across_metrics"
                ].mean()
            ),
            2,
        )
    )


    print(
        "MEDIAN LONG-RUN MEAN-RANK "
        "RANGE ACROSS METRICS:",
        round(
            float(
                crossmetric[
                    "mean_rank_range_across_metrics"
                ].median()
            ),
            2,
        )
    )


    banner(
        "TOP 20 CITIES — CROSS-METRIC ENDPOINT MOBILITY"
    )


    display_columns = [

        column
        for column
        in [

            "city_id",
            "city_name",
            "country",

            "utci_endpoint_rank_change",
            "t2m_endpoint_rank_change",
            "night_endpoint_rank_change",

            "endpoint_change_range_across_metrics",

        ]
        if column in top_mobile.columns

    ]


    print(
        top_mobile[
            display_columns
        ]
        .to_string(
            index=False
        )
    )


    banner(
        "TOP 20 CITIES — LONG-RUN CROSS-METRIC RANK DIFFERENCE"
    )


    display_columns_2 = [

        column
        for column
        in [

            "city_id",
            "city_name",
            "country",

            "utci_mean_rank",
            "t2m_mean_rank",
            "night_mean_rank",

            "mean_rank_range_across_metrics",

        ]
        if column in most_variable.columns

    ]


    print(
        most_variable[
            display_columns_2
        ]
        .to_string(
            index=False
        )
    )


    print(
        "\nCITY-METRIC OUTPUT:"
    )

    print(
        CITY_METRIC_FILE
    )


    print(
        "\nCROSS-METRIC OUTPUT:"
    )

    print(
        CITY_CROSSMETRIC_FILE
    )


    print(
        "\nYEAR MOBILITY:"
    )

    print(
        YEAR_MOBILITY_FILE
    )


    print(
        "\nTOP-DECILE TRANSITIONS:"
    )

    print(
        TOP_DECILE_TRANSITIONS_FILE
    )


    print(
        "\nQA:"
    )

    print(
        QA_FILE
    )


    if overall_pass:

        banner(
            "STEP 46 — PASS"
        )

        print(
            "CITY RANK-MOBILITY ANALYSIS COMPLETE."
        )

    else:

        banner(
            "STEP 46 — FAIL"
        )

        print(
            qa.to_string(
                index=False
            )
        )

        raise RuntimeError(
            "Rank-mobility analysis failed QA."
        )


if __name__ == "__main__":

    main()