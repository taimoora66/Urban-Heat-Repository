"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
MULTI-METRIC HEAT ROBUSTNESS ANALYSIS
JJA 2024

Metrics
-------
1. UTCI P95
2. ERA5 2 m air-temperature P95
3. Local-night air-temperature P95

Purpose
-------
Quantify whether European city heat rankings are robust to the
choice of thermal metric.

Main outputs
------------
- pairwise Pearson and Spearman correlations
- city ranks for each heat metric
- rank-range / disagreement
- percentile-range / disagreement
- stable-hot cities
- stable-cool cities
- UTCI-sensitive cities
- air-temperature-sensitive cities
- night-heat-sensitive cities
- daytime-hot / nighttime-cool cities
- moderate-day / persistent-night cities
- empirical multi-metric heat typology

Outputs
-------
work/processed/europe_scope_v2/analysis/

    europe_scope_v2_multimetric_heat_2024_jja.parquet
    europe_scope_v2_multimetric_heat_2024_jja.csv

    europe_scope_v2_multimetric_rank_correlations.csv

    europe_scope_v2_multimetric_metric_sensitive_cities.csv

    europe_scope_v2_multimetric_stable_hot_cities.csv

    europe_scope_v2_multimetric_heat_typology.csv

    europe_scope_v2_multimetric_summary_2024_jja.json
"""

from __future__ import annotations

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# INPUTS
# ============================================================

UTCI_T2M_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "analysis"
    / "europe_scope_v2_utci_t2m_comparison_2024_jja.parquet"
)

NIGHT_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "night_heat"
    / "europe_scope_v2_night_heat_summary_2024_jja.parquet"
)


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# OUTPUT FILES
# ============================================================

FULL_PARQUET = (
    OUTPUT_DIR
    / "europe_scope_v2_multimetric_heat_2024_jja.parquet"
)

FULL_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_multimetric_heat_2024_jja.csv"
)

CORRELATION_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_multimetric_rank_correlations.csv"
)

SENSITIVE_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_multimetric_metric_sensitive_cities.csv"
)

STABLE_HOT_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_multimetric_stable_hot_cities.csv"
)

TYPOLOGY_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_multimetric_heat_typology.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "europe_scope_v2_multimetric_summary_2024_jja.json"
)


# ============================================================
# EXPECTATIONS
# ============================================================

EXPECTED_CITIES = 1100


# ============================================================
# HELPERS
# ============================================================

def percentile_from_rank(
    rank: pd.Series,
    total: int,
) -> pd.Series:

    if total <= 1:

        return pd.Series(
            100.0,
            index=rank.index,
        )

    return (
        100.0
        *
        (
            total
            -
            rank
        )
        /
        (
            total
            -
            1
        )
    )


def correlation(
    a: pd.Series,
    b: pd.Series,
    method: str,
) -> float:

    pair = pd.concat(
        [
            a,
            b,
        ],
        axis=1,
    ).dropna()

    if len(pair) < 3:

        return float("nan")

    return float(
        pair.iloc[:, 0].corr(
            pair.iloc[:, 1],
            method=method,
        )
    )


# ============================================================
# READ INPUTS
# ============================================================

print()
print("=" * 82)
print("ORBIDENSE")
print("EUROPE SCOPE V2 MULTI-METRIC HEAT ROBUSTNESS")
print("JJA 2024")
print("=" * 82)


for path in [
    UTCI_T2M_FILE,
    NIGHT_FILE,
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing input:\n{path}"
        )


base = pd.read_parquet(
    UTCI_T2M_FILE
)

night = pd.read_parquet(
    NIGHT_FILE
)


base[
    "city_id"
] = base[
    "city_id"
].astype(str)


night[
    "city_id"
] = night[
    "city_id"
].astype(str)


print()
print(
    "UTCI/T2M CITIES:",
    base[
        "city_id"
    ].nunique(),
)

print(
    "NIGHT-HEAT CITIES:",
    night[
        "city_id"
    ].nunique(),
)


# ============================================================
# REQUIRED FIELDS
# ============================================================

base_required = {
    "city_id",
    "utci_p95_c",
    "t2m_p95_c",
}

night_required = {
    "city_id",
    "night_t2m_p95_c",
}


missing_base = (
    base_required
    -
    set(
        base.columns
    )
)

missing_night = (
    night_required
    -
    set(
        night.columns
    )
)


if missing_base:

    raise RuntimeError(
        "UTCI/T2m dataset missing: "
        +
        ", ".join(
            sorted(
                missing_base
            )
        )
    )


if missing_night:

    raise RuntimeError(
        "Night dataset missing: "
        +
        ", ".join(
            sorted(
                missing_night
            )
        )
    )


# ============================================================
# NIGHT FIELDS TO MERGE
# ============================================================

night_columns = [
    column
    for column in [
        "city_id",
        "night_t2m_mean_c",
        "night_t2m_median_c",
        "night_t2m_p90_c",
        "night_t2m_p95_c",
        "night_t2m_p99_c",
        "night_t2m_max_c",
        "night_hours_ge_20",
        "night_hours_ge_22",
        "night_hours_ge_25",
        "night_hours_ge_28",
        "analysed_nights",
        "mean_night_min_c",
        "p95_night_min_c",
        "max_night_min_c",
        "nights_tmin_ge_20",
        "nights_tmin_ge_22",
        "nights_tmean_ge_20",
        "nights_tmean_ge_22",
    ]
    if column
    in night.columns
]


# ============================================================
# MERGE
# ============================================================

data = base.merge(
    night[
        night_columns
    ],
    on="city_id",
    how="inner",
    validate="one_to_one",
)


city_count = len(
    data
)


print()
print(
    "MULTI-METRIC CITIES:",
    city_count,
)


if city_count != EXPECTED_CITIES:

    raise RuntimeError(
        f"Expected {EXPECTED_CITIES} cities, "
        f"found {city_count}."
    )


# ============================================================
# COMPUTE STANDARDISED RANKS
# ============================================================

metrics = {

    "utci":
        "utci_p95_c",

    "air":
        "t2m_p95_c",

    "night":
        "night_t2m_p95_c",
}


for short_name, column in metrics.items():

    rank_column = (
        f"rank_{short_name}"
    )

    percentile_column = (
        f"percentile_{short_name}"
    )

    data[
        rank_column
    ] = (
        data[
            column
        ]
        .rank(
            method="average",
            ascending=False,
        )
    )

    data[
        percentile_column
    ] = percentile_from_rank(
        data[
            rank_column
        ],
        city_count,
    )


# ============================================================
# RANK DISAGREEMENT
# ============================================================

rank_columns = [
    "rank_utci",
    "rank_air",
    "rank_night",
]


percentile_columns = [
    "percentile_utci",
    "percentile_air",
    "percentile_night",
]


data[
    "rank_best"
] = data[
    rank_columns
].min(
    axis=1
)


data[
    "rank_worst"
] = data[
    rank_columns
].max(
    axis=1
)


data[
    "rank_range"
] = (
    data[
        "rank_worst"
    ]
    -
    data[
        "rank_best"
    ]
)


data[
    "mean_rank"
] = data[
    rank_columns
].mean(
    axis=1
)


data[
    "rank_sd"
] = data[
    rank_columns
].std(
    axis=1
)


data[
    "percentile_max"
] = data[
    percentile_columns
].max(
    axis=1
)


data[
    "percentile_min"
] = data[
    percentile_columns
].min(
    axis=1
)


data[
    "percentile_range"
] = (
    data[
        "percentile_max"
    ]
    -
    data[
        "percentile_min"
    ]
)


data[
    "mean_heat_percentile"
] = data[
    percentile_columns
].mean(
    axis=1
)


# ============================================================
# WHICH METRIC MAKES CITY LOOK HOTTEST?
# ============================================================

percentile_to_metric = {
    "percentile_utci":
        "UTCI",

    "percentile_air":
        "Air temperature",

    "percentile_night":
        "Night heat",
}


data[
    "hottest_metric"
] = (
    data[
        percentile_columns
    ]
    .idxmax(
        axis=1
    )
    .map(
        percentile_to_metric
    )
)


data[
    "coolest_metric"
] = (
    data[
        percentile_columns
    ]
    .idxmin(
        axis=1
    )
    .map(
        percentile_to_metric
    )
)


# ============================================================
# STABILITY CATEGORIES
# ============================================================

data[
    "metric_stability"
] = pd.cut(

    data[
        "percentile_range"
    ],

    bins=[
        -np.inf,
        5,
        10,
        20,
        np.inf,
    ],

    labels=[
        "Very stable",
        "Stable",
        "Metric-sensitive",
        "Highly metric-sensitive",
    ],
)


# ============================================================
# HEAT POSITION
# ============================================================

data[
    "overall_heat_position"
] = pd.cut(

    data[
        "mean_heat_percentile"
    ],

    bins=[
        -np.inf,
        25,
        50,
        75,
        90,
        np.inf,
    ],

    labels=[
        "Lower quartile",
        "Lower-middle",
        "Upper-middle",
        "Hot",
        "Very hot",
    ],
)


# ============================================================
# STABLE-HOT / STABLE-COOL
# ============================================================

data[
    "stable_hot"
] = (

    (
        data[
            "percentile_utci"
        ]
        >=
        80
    )

    &

    (
        data[
            "percentile_air"
        ]
        >=
        80
    )

    &

    (
        data[
            "percentile_night"
        ]
        >=
        80
    )
)


data[
    "stable_very_hot"
] = (

    (
        data[
            "percentile_utci"
        ]
        >=
        90
    )

    &

    (
        data[
            "percentile_air"
        ]
        >=
        90
    )

    &

    (
        data[
            "percentile_night"
        ]
        >=
        90
    )
)


data[
    "stable_cool"
] = (

    (
        data[
            "percentile_utci"
        ]
        <=
        20
    )

    &

    (
        data[
            "percentile_air"
        ]
        <=
        20
    )

    &

    (
        data[
            "percentile_night"
        ]
        <=
        20
    )
)


# ============================================================
# DIFFERENCE STRUCTURES
# ============================================================

data[
    "night_minus_air_percentile"
] = (
    data[
        "percentile_night"
    ]
    -
    data[
        "percentile_air"
    ]
)


data[
    "utci_minus_air_percentile"
] = (
    data[
        "percentile_utci"
    ]
    -
    data[
        "percentile_air"
    ]
)


data[
    "utci_minus_night_percentile"
] = (
    data[
        "percentile_utci"
    ]
    -
    data[
        "percentile_night"
    ]
)


# ============================================================
# HEAT TYPOLOGY
# ============================================================

conditions = [

    # Consistently among hottest cities
    data[
        "stable_very_hot"
    ],

    # Strong night signal relative to daytime air temperature
    (
        data[
            "night_minus_air_percentile"
        ]
        >=
        15
    )
    &
    (
        data[
            "percentile_night"
        ]
        >=
        75
    ),

    # Strong daytime air signal, weaker nighttime signal
    (
        data[
            "night_minus_air_percentile"
        ]
        <=
        -15
    )
    &
    (
        data[
            "percentile_air"
        ]
        >=
        75
    ),

    # UTCI particularly elevates the city relative to T2m
    (
        data[
            "utci_minus_air_percentile"
        ]
        >=
        15
    ),

    # Air temperature ranks city considerably higher than UTCI
    (
        data[
            "utci_minus_air_percentile"
        ]
        <=
        -15
    ),

    # All three highly stable
    (
        data[
            "percentile_range"
        ]
        <=
        5
    ),
]


choices = [

    "Consistently extreme heat",

    "Persistent nighttime heat",

    "Daytime-dominant heat",

    "UTCI-elevated thermal stress",

    "Air-temperature-elevated heat",

    "Metric-robust thermal profile",
]


data[
    "heat_typology"
] = np.select(
    conditions,
    choices,
    default="Mixed / moderate metric sensitivity",
)


# ============================================================
# CORRELATION MATRICES
# ============================================================

print()
print("=" * 82)
print("PAIRWISE METRIC CORRELATIONS")
print("=" * 82)


pairs = [

    (
        "UTCI P95",
        "Air T P95",
        "utci_p95_c",
        "t2m_p95_c",
    ),

    (
        "UTCI P95",
        "Night T P95",
        "utci_p95_c",
        "night_t2m_p95_c",
    ),

    (
        "Air T P95",
        "Night T P95",
        "t2m_p95_c",
        "night_t2m_p95_c",
    ),
]


correlation_rows = []


for (
    metric_a,
    metric_b,
    column_a,
    column_b,
) in pairs:

    pearson = correlation(
        data[
            column_a
        ],
        data[
            column_b
        ],
        "pearson",
    )

    spearman = correlation(
        data[
            column_a
        ],
        data[
            column_b
        ],
        "spearman",
    )

    correlation_rows.append(
        {
            "metric_a":
                metric_a,

            "metric_b":
                metric_b,

            "pearson":
                pearson,

            "spearman":
                spearman,
        }
    )

    print()
    print(
        metric_a,
        "vs",
        metric_b,
    )

    print(
        "PEARSON:",
        round(
            pearson,
            4,
        ),
    )

    print(
        "SPEARMAN:",
        round(
            spearman,
            4,
        ),
    )


correlation_table = pd.DataFrame(
    correlation_rows
)


# ============================================================
# GLOBAL STABILITY RESULTS
# ============================================================

print()
print("=" * 82)
print("MULTI-METRIC RANK STABILITY")
print("=" * 82)


median_range = float(
    data[
        "rank_range"
    ].median()
)


mean_range = float(
    data[
        "rank_range"
    ].mean()
)


p90_range = float(
    data[
        "rank_range"
    ].quantile(
        0.90
    )
)


max_range = float(
    data[
        "rank_range"
    ].max()
)


median_percentile_range = float(
    data[
        "percentile_range"
    ].median()
)


print(
    "MEDIAN RANK RANGE:",
    round(
        median_range,
        2,
    ),
)

print(
    "MEAN RANK RANGE:",
    round(
        mean_range,
        2,
    ),
)

print(
    "P90 RANK RANGE:",
    round(
        p90_range,
        2,
    ),
)

print(
    "MAX RANK RANGE:",
    round(
        max_range,
        2,
    ),
)

print(
    "MEDIAN PERCENTILE RANGE:",
    round(
        median_percentile_range,
        2,
    ),
)


# ============================================================
# STABILITY DISTRIBUTION
# ============================================================

print()
print("=" * 82)
print("STABILITY CLASS DISTRIBUTION")
print("=" * 82)


stability_counts = (
    data[
        "metric_stability"
    ]
    .value_counts(
        dropna=False
    )
)


print(
    stability_counts.to_string()
)


# ============================================================
# TYPOLOGY DISTRIBUTION
# ============================================================

print()
print("=" * 82)
print("HEAT TYPOLOGY DISTRIBUTION")
print("=" * 82)


typology_counts = (
    data[
        "heat_typology"
    ]
    .value_counts()
)


print(
    typology_counts.to_string()
)


# ============================================================
# MOST METRIC-SENSITIVE CITIES
# ============================================================

sensitive = (
    data
    .sort_values(
        [
            "percentile_range",
            "rank_range",
        ],
        ascending=False,
    )
    .copy()
)


print()
print("=" * 82)
print("TOP 30 METRIC-SENSITIVE CITIES")
print("=" * 82)


display_columns = [
    column
    for column in [
        "city_name",
        "country",
        "utci_p95_c",
        "t2m_p95_c",
        "night_t2m_p95_c",
        "rank_utci",
        "rank_air",
        "rank_night",
        "percentile_utci",
        "percentile_air",
        "percentile_night",
        "percentile_range",
        "hottest_metric",
        "metric_stability",
        "heat_typology",
    ]
    if column
    in data.columns
]


print(
    sensitive[
        display_columns
    ]
    .head(
        30
    )
    .to_string(
        index=False
    )
)


# ============================================================
# STABLE-HOT CITIES
# ============================================================

stable_hot = (
    data[
        data[
            "stable_hot"
        ]
    ]
    .sort_values(
        "mean_heat_percentile",
        ascending=False,
    )
    .copy()
)


print()
print("=" * 82)
print("STABLE-HOT CITIES")
print("=" * 82)


print(
    "COUNT:",
    len(
        stable_hot
    ),
)


if not stable_hot.empty:

    print()

    print(
        stable_hot[
            display_columns
        ]
        .head(
            30
        )
        .to_string(
            index=False
        )
    )


# ============================================================
# REFERENCE CITIES
# ============================================================

print()
print("=" * 82)
print("REFERENCE CITY ROBUSTNESS")
print("=" * 82)


reference_names = [
    "Milan",
    "Rome",
    "Paris",
    "London",
    "Berlin",
    "Madrid",
]


reference = data[
    data[
        "city_name"
    ].isin(
        reference_names
    )
]


if not reference.empty:

    print(
        reference[
            display_columns
        ]
        .sort_values(
            "city_name"
        )
        .to_string(
            index=False
        )
    )


# ============================================================
# QA
# ============================================================

print()
print("=" * 82)
print("MULTI-METRIC ANALYSIS QA")
print("=" * 82)


checks = {

    "city count":
        data[
            "city_id"
        ].nunique()
        ==
        EXPECTED_CITIES,

    "missing UTCI":
        data[
            "utci_p95_c"
        ].isna()
        .sum()
        ==
        0,

    "missing air temperature":
        data[
            "t2m_p95_c"
        ].isna()
        .sum()
        ==
        0,

    "missing night heat":
        data[
            "night_t2m_p95_c"
        ].isna()
        .sum()
        ==
        0,

    "missing rank range":
        data[
            "rank_range"
        ].isna()
        .sum()
        ==
        0,

    "rank range nonnegative":
        bool(
            (
                data[
                    "rank_range"
                ]
                >=
                0
            ).all()
        ),

    "percentiles valid":
        bool(
            data[
                percentile_columns
            ]
            .ge(
                0
            )
            .all()
            .all()
            and
            data[
                percentile_columns
            ]
            .le(
                100
            )
            .all()
            .all()
        ),

    "correlations finite":
        bool(
            correlation_table[
                [
                    "pearson",
                    "spearman",
                ]
            ]
            .apply(
                np.isfinite
            )
            .all()
            .all()
        ),
}


failed = []


for label, passed in checks.items():

    print(
        label.upper(),
        ":",
        "PASS"
        if passed
        else
        "FAIL",
    )

    if not passed:

        failed.append(
            label
        )


if failed:

    raise RuntimeError(
        "Multi-metric analysis QA failed: "
        +
        ", ".join(
            failed
        )
    )


# ============================================================
# WRITE OUTPUTS
# ============================================================

data.to_parquet(
    FULL_PARQUET,
    index=False,
)


data.to_csv(
    FULL_CSV,
    index=False,
    encoding="utf-8",
)


correlation_table.to_csv(
    CORRELATION_CSV,
    index=False,
    encoding="utf-8",
)


sensitive.to_csv(
    SENSITIVE_CSV,
    index=False,
    encoding="utf-8",
)


stable_hot.to_csv(
    STABLE_HOT_CSV,
    index=False,
    encoding="utf-8",
)


typology_columns = [
    column
    for column in [
        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "scope_latitude",
        "scope_longitude",
        "utci_p95_c",
        "t2m_p95_c",
        "night_t2m_p95_c",
        "rank_utci",
        "rank_air",
        "rank_night",
        "percentile_utci",
        "percentile_air",
        "percentile_night",
        "rank_range",
        "percentile_range",
        "mean_heat_percentile",
        "hottest_metric",
        "coolest_metric",
        "metric_stability",
        "overall_heat_position",
        "stable_hot",
        "stable_very_hot",
        "stable_cool",
        "night_minus_air_percentile",
        "utci_minus_air_percentile",
        "utci_minus_night_percentile",
        "heat_typology",
    ]
    if column
    in data.columns
]


data[
    typology_columns
].to_csv(
    TYPOLOGY_CSV,
    index=False,
    encoding="utf-8",
)


# ============================================================
# SUMMARY JSON
# ============================================================

summary = {

    "scope":
        "europe_scope_v2",

    "period":
        "JJA 2024",

    "city_count":
        int(
            city_count
        ),

    "metrics": [
        "UTCI P95",
        "ERA5 2 m air-temperature P95",
        "local-night 2 m air-temperature P95",
    ],

    "rank_stability": {

        "median_rank_range":
            median_range,

        "mean_rank_range":
            mean_range,

        "p90_rank_range":
            p90_range,

        "max_rank_range":
            max_range,

        "median_percentile_range":
            median_percentile_range,
    },

    "stable_hot_city_count":
        int(
            data[
                "stable_hot"
            ].sum()
        ),

    "stable_very_hot_city_count":
        int(
            data[
                "stable_very_hot"
            ].sum()
        ),

    "stable_cool_city_count":
        int(
            data[
                "stable_cool"
            ].sum()
        ),

    "metric_stability_distribution":
        {
            str(key):
                int(value)

            for key, value
            in stability_counts.items()
        },

    "heat_typology_distribution":
        {
            str(key):
                int(value)

            for key, value
            in typology_counts.items()
        },

    "pairwise_correlations":
        correlation_rows,

    "interpretation": (
        "Rank disagreement quantifies sensitivity of city heat "
        "interpretation to metric choice. It is not treated as "
        "measurement error. UTCI, daytime 2 m air temperature "
        "and local-night air temperature represent related but "
        "different thermal dimensions."
    ),
}


SUMMARY_JSON.write_text(
    json.dumps(
        summary,
        indent=2,
    ),
    encoding="utf-8",
)


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 82)
print("OUTPUTS")
print("=" * 82)


for label, path in [

    (
        "FULL DATA",
        FULL_PARQUET,
    ),

    (
        "FULL CSV",
        FULL_CSV,
    ),

    (
        "CORRELATIONS",
        CORRELATION_CSV,
    ),

    (
        "METRIC-SENSITIVE CITIES",
        SENSITIVE_CSV,
    ),

    (
        "STABLE-HOT CITIES",
        STABLE_HOT_CSV,
    ),

    (
        "TYPOLOGY",
        TYPOLOGY_CSV,
    ),

    (
        "SUMMARY",
        SUMMARY_JSON,
    ),
]:

    print()
    print(
        label + ":"
    )

    print(
        path
    )


print()
print("=" * 82)
print(
    "EUROPE SCOPE V2 MULTI-METRIC "
    "HEAT ROBUSTNESS ANALYSIS: PASS"
)
print("=" * 82)