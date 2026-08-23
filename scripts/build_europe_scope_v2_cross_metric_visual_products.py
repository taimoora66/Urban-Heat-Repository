"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
CROSS-METRIC VISUAL PRODUCTS + RESEARCH TABLES
JJA 2024

Purpose
-------
Transform the validated UTCI + air-temperature + night-heat
multi-metric analysis into compact quantitative products for:

1. scientific interpretation,
2. reproducible figures,
3. Observatory visualisations,
4. City Lab visualisations,
5. future publication/report tables.

This script does NOT recompute the underlying climate metrics.
It derives visual-analysis products from the validated
multi-metric city dataset.

Main products
-------------
A. Correlation / rank relationships
B. Rank-shift distributions
C. Metric-sensitivity classes
D. Heat typology summaries
E. Stable-hot consensus results
F. Pairwise "same city, different metric" data
G. Country-level metric robustness
H. Subregional metric robustness
I. City-level research result table
J. Reference-city comparison table

Outputs
-------
work/processed/europe_scope_v2/visual_products/

    cross_metric_scatter_utci_air.csv
    cross_metric_scatter_utci_night.csv
    cross_metric_scatter_air_night.csv

    rank_range_distribution.csv
    percentile_range_distribution.csv
    stability_class_summary.csv
    heat_typology_summary.csv

    stable_hot_consensus_top100.csv
    metric_sensitive_top100.csv

    country_multimetric_summary.csv
    subregion_multimetric_summary.csv

    city_cross_metric_research_table.csv
    reference_city_cross_metric_table.csv

    research_headline_metrics.json

All outputs are research products, not UI styling data.
"""

from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd


# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# INPUT
# ============================================================

INPUT_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "analysis"
    / "europe_scope_v2_multimetric_heat_2024_jja.parquet"
)


# ============================================================
# OUTPUT DIRECTORY
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "visual_products"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# OUTPUT FILES
# ============================================================

SCATTER_UTCI_AIR = (
    OUTPUT_DIR
    / "cross_metric_scatter_utci_air.csv"
)

SCATTER_UTCI_NIGHT = (
    OUTPUT_DIR
    / "cross_metric_scatter_utci_night.csv"
)

SCATTER_AIR_NIGHT = (
    OUTPUT_DIR
    / "cross_metric_scatter_air_night.csv"
)

RANK_RANGE_DIST = (
    OUTPUT_DIR
    / "rank_range_distribution.csv"
)

PERCENTILE_RANGE_DIST = (
    OUTPUT_DIR
    / "percentile_range_distribution.csv"
)

STABILITY_SUMMARY = (
    OUTPUT_DIR
    / "stability_class_summary.csv"
)

TYPOLOGY_SUMMARY = (
    OUTPUT_DIR
    / "heat_typology_summary.csv"
)

STABLE_HOT_TOP100 = (
    OUTPUT_DIR
    / "stable_hot_consensus_top100.csv"
)

SENSITIVE_TOP100 = (
    OUTPUT_DIR
    / "metric_sensitive_top100.csv"
)

COUNTRY_SUMMARY = (
    OUTPUT_DIR
    / "country_multimetric_summary.csv"
)

SUBREGION_SUMMARY = (
    OUTPUT_DIR
    / "subregion_multimetric_summary.csv"
)

CITY_RESEARCH_TABLE = (
    OUTPUT_DIR
    / "city_cross_metric_research_table.csv"
)

REFERENCE_TABLE = (
    OUTPUT_DIR
    / "reference_city_cross_metric_table.csv"
)

HEADLINE_JSON = (
    OUTPUT_DIR
    / "research_headline_metrics.json"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100


# ============================================================
# HELPERS
# ============================================================

def safe_float(
    value,
):

    if value is None:
        return None

    value = float(
        value
    )

    if math.isnan(
        value
    ):

        return None

    if math.isinf(
        value
    ):

        return None

    return value


def write_csv(
    frame: pd.DataFrame,
    path: Path,
):

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8",
    )


def pairwise_scatter(
    data: pd.DataFrame,
    x_metric: str,
    y_metric: str,
    x_rank: str,
    y_rank: str,
    x_percentile: str,
    y_percentile: str,
) -> pd.DataFrame:

    columns = [
        column
        for column in [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "scope_latitude",
            "scope_longitude",
            x_metric,
            y_metric,
            x_rank,
            y_rank,
            x_percentile,
            y_percentile,
            "percentile_range",
            "rank_range",
            "metric_stability",
            "heat_typology",
            "stable_hot",
            "stable_very_hot",
        ]
        if column
        in data.columns
    ]

    output = data[
        columns
    ].copy()

    output[
        "metric_value_difference"
    ] = (
        output[
            x_metric
        ]
        -
        output[
            y_metric
        ]
    )

    output[
        "rank_difference"
    ] = (
        output[
            x_rank
        ]
        -
        output[
            y_rank
        ]
    )

    output[
        "percentile_difference"
    ] = (
        output[
            x_percentile
        ]
        -
        output[
            y_percentile
        ]
    )

    return output


# ============================================================
# READ
# ============================================================

print()
print("=" * 84)
print("ORBIDENSE")
print("EUROPE SCOPE V2")
print("CROSS-METRIC VISUAL PRODUCTS")
print("JJA 2024")
print("=" * 84)


if not INPUT_FILE.exists():

    raise FileNotFoundError(
        f"Missing input:\n{INPUT_FILE}"
    )


data = pd.read_parquet(
    INPUT_FILE
)


data[
    "city_id"
] = data[
    "city_id"
].astype(str)


city_count = len(
    data
)


print()
print(
    "CITIES:",
    city_count,
)


if city_count != EXPECTED_CITIES:

    raise RuntimeError(
        f"Expected {EXPECTED_CITIES} cities, "
        f"found {city_count}."
    )


# ============================================================
# REQUIRED FIELDS
# ============================================================

required_columns = {

    "city_id",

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

    "metric_stability",
    "heat_typology",

    "stable_hot",
    "stable_very_hot",
}


missing = (
    required_columns
    -
    set(
        data.columns
    )
)


if missing:

    raise RuntimeError(
        "Input dataset missing columns: "
        +
        ", ".join(
            sorted(
                missing
            )
        )
    )


# ============================================================
# 1. PAIRWISE SCATTER PRODUCTS
# ============================================================

print()
print("=" * 84)
print("1. BUILDING PAIRWISE SCATTER PRODUCTS")
print("=" * 84)


utci_air = pairwise_scatter(

    data,

    "utci_p95_c",
    "t2m_p95_c",

    "rank_utci",
    "rank_air",

    "percentile_utci",
    "percentile_air",
)


utci_night = pairwise_scatter(

    data,

    "utci_p95_c",
    "night_t2m_p95_c",

    "rank_utci",
    "rank_night",

    "percentile_utci",
    "percentile_night",
)


air_night = pairwise_scatter(

    data,

    "t2m_p95_c",
    "night_t2m_p95_c",

    "rank_air",
    "rank_night",

    "percentile_air",
    "percentile_night",
)


write_csv(
    utci_air,
    SCATTER_UTCI_AIR,
)

write_csv(
    utci_night,
    SCATTER_UTCI_NIGHT,
)

write_csv(
    air_night,
    SCATTER_AIR_NIGHT,
)


print(
    "UTCI ↔ AIR:",
    len(
        utci_air
    ),
)

print(
    "UTCI ↔ NIGHT:",
    len(
        utci_night
    ),
)

print(
    "AIR ↔ NIGHT:",
    len(
        air_night
    ),
)


# ============================================================
# 2. RANK RANGE DISTRIBUTION
# ============================================================

print()
print("=" * 84)
print("2. BUILDING RANK-RANGE DISTRIBUTION")
print("=" * 84)


rank_bins = [
    -0.001,
    25,
    50,
    100,
    150,
    250,
    400,
    700,
]


rank_labels = [
    "0–25",
    "26–50",
    "51–100",
    "101–150",
    "151–250",
    "251–400",
    "401+",
]


rank_category = pd.cut(

    data[
        "rank_range"
    ],

    bins=rank_bins,

    labels=rank_labels,

    include_lowest=True,
)


rank_distribution = (
    rank_category
    .value_counts()
    .reindex(
        rank_labels,
        fill_value=0,
    )
    .rename(
        "city_count"
    )
    .reset_index()
    .rename(
        columns={
            "index":
                "rank_range_class"
        }
    )
)


rank_distribution[
    "fraction"
] = (
    rank_distribution[
        "city_count"
    ]
    /
    city_count
)


write_csv(
    rank_distribution,
    RANK_RANGE_DIST,
)


# ============================================================
# 3. PERCENTILE RANGE DISTRIBUTION
# ============================================================

print()
print("=" * 84)
print("3. BUILDING PERCENTILE-RANGE DISTRIBUTION")
print("=" * 84)


percentile_bins = [
    -0.001,
    5,
    10,
    20,
    30,
    40,
    50,
    100,
]


percentile_labels = [
    "0–5",
    "5–10",
    "10–20",
    "20–30",
    "30–40",
    "40–50",
    "50+",
]


percentile_category = pd.cut(

    data[
        "percentile_range"
    ],

    bins=percentile_bins,

    labels=percentile_labels,

    include_lowest=True,
)


percentile_distribution = (
    percentile_category
    .value_counts()
    .reindex(
        percentile_labels,
        fill_value=0,
    )
    .rename(
        "city_count"
    )
    .reset_index()
    .rename(
        columns={
            "index":
                "percentile_range_class"
        }
    )
)


percentile_distribution[
    "fraction"
] = (
    percentile_distribution[
        "city_count"
    ]
    /
    city_count
)


write_csv(
    percentile_distribution,
    PERCENTILE_RANGE_DIST,
)


# ============================================================
# 4. STABILITY SUMMARY
# ============================================================

print()
print("=" * 84)
print("4. BUILDING STABILITY CLASS SUMMARY")
print("=" * 84)


stability = (
    data
    .groupby(
        "metric_stability",
        observed=False,
    )
    .agg(

        city_count=(
            "city_id",
            "count",
        ),

        mean_rank_range=(
            "rank_range",
            "mean",
        ),

        median_rank_range=(
            "rank_range",
            "median",
        ),

        mean_percentile_range=(
            "percentile_range",
            "mean",
        ),

        median_percentile_range=(
            "percentile_range",
            "median",
        ),

        mean_heat_percentile=(
            "mean_heat_percentile",
            "mean",
        ),
    )
    .reset_index()
)


stability[
    "fraction"
] = (
    stability[
        "city_count"
    ]
    /
    city_count
)


write_csv(
    stability,
    STABILITY_SUMMARY,
)


# ============================================================
# 5. TYPOLOGY SUMMARY
# ============================================================

print()
print("=" * 84)
print("5. BUILDING HEAT TYPOLOGY SUMMARY")
print("=" * 84)


typology = (
    data
    .groupby(
        "heat_typology",
        observed=False,
    )
    .agg(

        city_count=(
            "city_id",
            "count",
        ),

        mean_utci_p95_c=(
            "utci_p95_c",
            "mean",
        ),

        mean_air_p95_c=(
            "t2m_p95_c",
            "mean",
        ),

        mean_night_p95_c=(
            "night_t2m_p95_c",
            "mean",
        ),

        mean_rank_range=(
            "rank_range",
            "mean",
        ),

        mean_percentile_range=(
            "percentile_range",
            "mean",
        ),

        mean_heat_percentile=(
            "mean_heat_percentile",
            "mean",
        ),
    )
    .reset_index()
)


typology[
    "fraction"
] = (
    typology[
        "city_count"
    ]
    /
    city_count
)


typology = typology.sort_values(
    "city_count",
    ascending=False,
)


write_csv(
    typology,
    TYPOLOGY_SUMMARY,
)


# ============================================================
# 6. STABLE HOT CONSENSUS TABLE
# ============================================================

print()
print("=" * 84)
print("6. BUILDING STABLE-HOT CONSENSUS TABLE")
print("=" * 84)


stable_hot = (
    data[
        data[
            "stable_hot"
        ]
    ]
    .copy()
)


stable_hot[
    "consensus_rank"
] = (
    stable_hot[
        "mean_heat_percentile"
    ]
    .rank(
        method="min",
        ascending=False,
    )
)


stable_hot = stable_hot.sort_values(
    [
        "mean_heat_percentile",
        "percentile_range",
    ],
    ascending=[
        False,
        True,
    ],
)


stable_hot_columns = [
    column
    for column in [

        "consensus_rank",

        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",

        "utci_p95_c",
        "t2m_p95_c",
        "night_t2m_p95_c",

        "rank_utci",
        "rank_air",
        "rank_night",

        "percentile_utci",
        "percentile_air",
        "percentile_night",

        "mean_heat_percentile",
        "percentile_range",
        "rank_range",

        "metric_stability",
        "heat_typology",

        "population_2025",
    ]
    if column
    in stable_hot.columns
]


write_csv(

    stable_hot[
        stable_hot_columns
    ]
    .head(
        100
    ),

    STABLE_HOT_TOP100,
)


print(
    "STABLE-HOT CITIES:",
    len(
        stable_hot
    ),
)


# ============================================================
# 7. METRIC-SENSITIVE TABLE
# ============================================================

print()
print("=" * 84)
print("7. BUILDING METRIC-SENSITIVE TABLE")
print("=" * 84)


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


sensitive[
    "sensitivity_rank"
] = np.arange(
    1,
    len(
        sensitive
    )
    +
    1,
)


sensitive_columns = [
    column
    for column in [

        "sensitivity_rank",

        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",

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

        "hottest_metric",
        "coolest_metric",

        "metric_stability",
        "heat_typology",

        "population_2025",
    ]
    if column
    in sensitive.columns
]


write_csv(

    sensitive[
        sensitive_columns
    ]
    .head(
        100
    ),

    SENSITIVE_TOP100,
)


# ============================================================
# 8. COUNTRY-LEVEL ROBUSTNESS
# ============================================================

print()
print("=" * 84)
print("8. BUILDING COUNTRY-LEVEL ROBUSTNESS")
print("=" * 84)


country = (
    data
    .groupby(
        "country",
        dropna=False,
    )
    .agg(

        city_count=(
            "city_id",
            "count",
        ),

        median_utci_p95_c=(
            "utci_p95_c",
            "median",
        ),

        median_air_p95_c=(
            "t2m_p95_c",
            "median",
        ),

        median_night_p95_c=(
            "night_t2m_p95_c",
            "median",
        ),

        median_rank_range=(
            "rank_range",
            "median",
        ),

        mean_rank_range=(
            "rank_range",
            "mean",
        ),

        median_percentile_range=(
            "percentile_range",
            "median",
        ),

        mean_heat_percentile=(
            "mean_heat_percentile",
            "mean",
        ),

        stable_hot_city_count=(
            "stable_hot",
            "sum",
        ),

        stable_very_hot_city_count=(
            "stable_very_hot",
            "sum",
        ),
    )
    .reset_index()
)


country[
    "stable_hot_fraction"
] = (
    country[
        "stable_hot_city_count"
    ]
    /
    country[
        "city_count"
    ]
)


sensitivity_country = (
    data
    .assign(
        is_sensitive=(
            data[
                "metric_stability"
            ]
            .astype(str)
            .isin(
                [
                    "Metric-sensitive",
                    "Highly metric-sensitive",
                ]
            )
        )
    )
    .groupby(
        "country",
        dropna=False,
    )[
        "is_sensitive"
    ]
    .mean()
    .rename(
        "metric_sensitive_fraction"
    )
    .reset_index()
)


country = country.merge(
    sensitivity_country,
    on="country",
    how="left",
)


country = country.sort_values(
    [
        "mean_heat_percentile",
        "city_count",
    ],
    ascending=[
        False,
        False,
    ],
)


write_csv(
    country,
    COUNTRY_SUMMARY,
)


# ============================================================
# 9. SUBREGIONAL ROBUSTNESS
# ============================================================

print()
print("=" * 84)
print("9. BUILDING SUBREGIONAL ROBUSTNESS")
print("=" * 84)


if "un_m49_subregion" in data.columns:

    subregion = (
        data
        .groupby(
            "un_m49_subregion",
            dropna=False,
        )
        .agg(

            city_count=(
                "city_id",
                "count",
            ),

            median_utci_p95_c=(
                "utci_p95_c",
                "median",
            ),

            median_air_p95_c=(
                "t2m_p95_c",
                "median",
            ),

            median_night_p95_c=(
                "night_t2m_p95_c",
                "median",
            ),

            median_rank_range=(
                "rank_range",
                "median",
            ),

            median_percentile_range=(
                "percentile_range",
                "median",
            ),

            mean_heat_percentile=(
                "mean_heat_percentile",
                "mean",
            ),

            stable_hot_city_count=(
                "stable_hot",
                "sum",
            ),
        )
        .reset_index()
    )


    subregion[
        "stable_hot_fraction"
    ] = (
        subregion[
            "stable_hot_city_count"
        ]
        /
        subregion[
            "city_count"
        ]
    )


    subregion = subregion.sort_values(
        "mean_heat_percentile",
        ascending=False,
    )


else:

    subregion = pd.DataFrame()


write_csv(
    subregion,
    SUBREGION_SUMMARY,
)


# ============================================================
# 10. FULL CITY RESEARCH TABLE
# ============================================================

print()
print("=" * 84)
print("10. BUILDING CITY RESEARCH TABLE")
print("=" * 84)


research_columns = [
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
        "rank_sd",

        "percentile_range",
        "mean_heat_percentile",

        "hottest_metric",
        "coolest_metric",

        "metric_stability",
        "heat_typology",

        "stable_hot",
        "stable_very_hot",
        "stable_cool",

        "night_minus_air_percentile",
        "utci_minus_air_percentile",
        "utci_minus_night_percentile",

        "nights_tmin_ge_20",
        "nights_tmin_ge_22",
        "nights_tmean_ge_20",
        "nights_tmean_ge_22",
    ]
    if column
    in data.columns
]


city_table = data[
    research_columns
].copy()


city_table = city_table.sort_values(
    [
        "mean_heat_percentile",
        "percentile_range",
    ],
    ascending=[
        False,
        True,
    ],
)


write_csv(
    city_table,
    CITY_RESEARCH_TABLE,
)


# ============================================================
# 11. REFERENCE CITY TABLE
# ============================================================

print()
print("=" * 84)
print("11. BUILDING REFERENCE CITY TABLE")
print("=" * 84)


reference_names = [
    "Milan",
    "Rome",
    "Paris",
    "London",
    "Berlin",
    "Madrid",
]


reference = (
    city_table[
        city_table[
            "city_name"
        ].isin(
            reference_names
        )
    ]
    .sort_values(
        "city_name"
    )
)


write_csv(
    reference,
    REFERENCE_TABLE,
)


# ============================================================
# 12. HEADLINE RESEARCH RESULTS
# ============================================================

print()
print("=" * 84)
print("12. BUILDING RESEARCH HEADLINE METRICS")
print("=" * 84)


sensitive_mask = (
    data[
        "metric_stability"
    ]
    .astype(str)
    .isin(
        [
            "Metric-sensitive",
            "Highly metric-sensitive",
        ]
    )
)


highly_sensitive_mask = (
    data[
        "metric_stability"
    ]
    .astype(str)
    .eq(
        "Highly metric-sensitive"
    )
)


stable_mask = (
    data[
        "metric_stability"
    ]
    .astype(str)
    .isin(
        [
            "Stable",
            "Very stable",
        ]
    )
)


correlations = {

    "utci_air_pearson":
        safe_float(
            data[
                "utci_p95_c"
            ].corr(
                data[
                    "t2m_p95_c"
                ],
                method="pearson",
            )
        ),

    "utci_air_spearman":
        safe_float(
            data[
                "utci_p95_c"
            ].corr(
                data[
                    "t2m_p95_c"
                ],
                method="spearman",
            )
        ),

    "utci_night_pearson":
        safe_float(
            data[
                "utci_p95_c"
            ].corr(
                data[
                    "night_t2m_p95_c"
                ],
                method="pearson",
            )
        ),

    "utci_night_spearman":
        safe_float(
            data[
                "utci_p95_c"
            ].corr(
                data[
                    "night_t2m_p95_c"
                ],
                method="spearman",
            )
        ),

    "air_night_pearson":
        safe_float(
            data[
                "t2m_p95_c"
            ].corr(
                data[
                    "night_t2m_p95_c"
                ],
                method="pearson",
            )
        ),

    "air_night_spearman":
        safe_float(
            data[
                "t2m_p95_c"
            ].corr(
                data[
                    "night_t2m_p95_c"
                ],
                method="spearman",
            )
        ),
}


headline = {

    "scope":
        "Europe Scope V2",

    "period":
        "JJA 2024",

    "city_count":
        city_count,

    "correlations":
        correlations,

    "rank_stability": {

        "median_rank_range":
            safe_float(
                data[
                    "rank_range"
                ].median()
            ),

        "mean_rank_range":
            safe_float(
                data[
                    "rank_range"
                ].mean()
            ),

        "p90_rank_range":
            safe_float(
                data[
                    "rank_range"
                ].quantile(
                    0.90
                )
            ),

        "max_rank_range":
            safe_float(
                data[
                    "rank_range"
                ].max()
            ),

        "median_percentile_range":
            safe_float(
                data[
                    "percentile_range"
                ].median()
            ),
    },

    "city_classification": {

        "stable_or_very_stable_count":
            int(
                stable_mask.sum()
            ),

        "stable_or_very_stable_fraction":
            safe_float(
                stable_mask.mean()
            ),

        "metric_sensitive_count":
            int(
                sensitive_mask.sum()
            ),

        "metric_sensitive_fraction":
            safe_float(
                sensitive_mask.mean()
            ),

        "highly_metric_sensitive_count":
            int(
                highly_sensitive_mask.sum()
            ),

        "highly_metric_sensitive_fraction":
            safe_float(
                highly_sensitive_mask.mean()
            ),

        "stable_hot_count":
            int(
                data[
                    "stable_hot"
                ].sum()
            ),

        "stable_very_hot_count":
            int(
                data[
                    "stable_very_hot"
                ].sum()
            ),
    },

    "typology_counts":
        {

            str(
                key
            ):
                int(
                    value
                )

            for key, value
            in data[
                "heat_typology"
            ]
            .astype(str)
            .value_counts()
            .items()
        },

    "interpretation":
        (
            "European city heat rankings are strongly correlated "
            "across UTCI, daytime air temperature and nighttime "
            "air temperature at continental scale, while a substantial "
            "subset of cities undergoes meaningful rank shifts. "
            "The result therefore supports a metric-sensitivity "
            "interpretation rather than a claim of general metric disagreement."
        ),
}


HEADLINE_JSON.write_text(

    json.dumps(
        headline,
        indent=2,
        ensure_ascii=False,
    ),

    encoding="utf-8",
)


# ============================================================
# QA
# ============================================================

print()
print("=" * 84)
print("VISUAL PRODUCT QA")
print("=" * 84)


checks = {

    "city count":
        city_count
        ==
        EXPECTED_CITIES,

    "UTCI-air scatter":
        len(
            utci_air
        )
        ==
        EXPECTED_CITIES,

    "UTCI-night scatter":
        len(
            utci_night
        )
        ==
        EXPECTED_CITIES,

    "air-night scatter":
        len(
            air_night
        )
        ==
        EXPECTED_CITIES,

    "rank distribution total":
        int(
            rank_distribution[
                "city_count"
            ].sum()
        )
        ==
        EXPECTED_CITIES,

    "percentile distribution total":
        int(
            percentile_distribution[
                "city_count"
            ].sum()
        )
        ==
        EXPECTED_CITIES,

    "stability total":
        int(
            stability[
                "city_count"
            ].sum()
        )
        ==
        EXPECTED_CITIES,

    "typology total":
        int(
            typology[
                "city_count"
            ].sum()
        )
        ==
        EXPECTED_CITIES,

    "city research table":
        len(
            city_table
        )
        ==
        EXPECTED_CITIES,

    "stable hot count":
        len(
            stable_hot
        )
        ==
        129,

    "missing key metrics":
        data[
            [
                "utci_p95_c",
                "t2m_p95_c",
                "night_t2m_p95_c",
            ]
        ]
        .isna()
        .sum()
        .sum()
        ==
        0,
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
        "Cross-metric visual product QA failed: "
        +
        ", ".join(
            failed
        )
    )


# ============================================================
# DISPLAY RESEARCH RESULTS
# ============================================================

print()
print("=" * 84)
print("RESEARCH RESULT SUMMARY")
print("=" * 84)

print(
    "CITIES:",
    city_count,
)

print()

print(
    "UTCI ↔ AIR SPEARMAN:",
    round(
        correlations[
            "utci_air_spearman"
        ],
        4,
    ),
)

print(
    "UTCI ↔ NIGHT SPEARMAN:",
    round(
        correlations[
            "utci_night_spearman"
        ],
        4,
    ),
)

print(
    "AIR ↔ NIGHT SPEARMAN:",
    round(
        correlations[
            "air_night_spearman"
        ],
        4,
    ),
)

print()

print(
    "MEDIAN RANK RANGE:",
    round(
        headline[
            "rank_stability"
        ][
            "median_rank_range"
        ],
        2,
    ),
)

print(
    "P90 RANK RANGE:",
    round(
        headline[
            "rank_stability"
        ][
            "p90_rank_range"
        ],
        2,
    ),
)

print(
    "MAX RANK RANGE:",
    round(
        headline[
            "rank_stability"
        ][
            "max_rank_range"
        ],
        2,
    ),
)

print()

print(
    "METRIC-SENSITIVE CITIES:",
    headline[
        "city_classification"
    ][
        "metric_sensitive_count"
    ],
)

print(
    "HIGHLY METRIC-SENSITIVE:",
    headline[
        "city_classification"
    ][
        "highly_metric_sensitive_count"
    ],
)

print(
    "STABLE-HOT CITIES:",
    headline[
        "city_classification"
    ][
        "stable_hot_count"
    ],
)


# ============================================================
# OUTPUTS
# ============================================================

print()
print("=" * 84)
print("OUTPUT FILES")
print("=" * 84)


for path in [

    SCATTER_UTCI_AIR,
    SCATTER_UTCI_NIGHT,
    SCATTER_AIR_NIGHT,

    RANK_RANGE_DIST,
    PERCENTILE_RANGE_DIST,

    STABILITY_SUMMARY,
    TYPOLOGY_SUMMARY,

    STABLE_HOT_TOP100,
    SENSITIVE_TOP100,

    COUNTRY_SUMMARY,
    SUBREGION_SUMMARY,

    CITY_RESEARCH_TABLE,
    REFERENCE_TABLE,

    HEADLINE_JSON,
]:

    print(
        path
    )


print()
print("=" * 84)
print(
    "EUROPE SCOPE V2 CROSS-METRIC "
    "VISUAL PRODUCTS: PASS"
)
print("=" * 84)