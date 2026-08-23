"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
RESEARCH APPLICATION DATA BUILDER
JJA 2024

Purpose
-------
Convert the validated cross-metric research products into compact
JSON files consumed directly by the Observatory and City Lab.

Scientific calculations have already been completed upstream.
This script performs only:
- selection
- serialization
- organization
- API/application packaging

Inputs
------
work/processed/europe_scope_v2/visual_products/

Outputs
-------
work/outputs/europe_scope_v2/research_app_data/

    overview.json
    correlations.json
    rank_stability.json
    stability_classes.json
    heat_typologies.json
    stable_hot.json
    metric_sensitive.json
    country_summary.json
    subregion_summary.json
    reference_cities.json
    city_index.json

    cities/
        <city_id>.json
"""

from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd


# ============================================================
# PROJECT
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# INPUT DIRECTORY
# ============================================================

INPUT_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "visual_products"
)


# ============================================================
# INPUT FILES
# ============================================================

CITY_TABLE = (
    INPUT_DIR
    / "city_cross_metric_research_table.csv"
)

REFERENCE_TABLE = (
    INPUT_DIR
    / "reference_city_cross_metric_table.csv"
)

COUNTRY_TABLE = (
    INPUT_DIR
    / "country_multimetric_summary.csv"
)

SUBREGION_TABLE = (
    INPUT_DIR
    / "subregion_multimetric_summary.csv"
)

STABILITY_TABLE = (
    INPUT_DIR
    / "stability_class_summary.csv"
)

TYPOLOGY_TABLE = (
    INPUT_DIR
    / "heat_typology_summary.csv"
)

RANK_DISTRIBUTION = (
    INPUT_DIR
    / "rank_range_distribution.csv"
)

PERCENTILE_DISTRIBUTION = (
    INPUT_DIR
    / "percentile_range_distribution.csv"
)

STABLE_HOT_TABLE = (
    INPUT_DIR
    / "stable_hot_consensus_top100.csv"
)

SENSITIVE_TABLE = (
    INPUT_DIR
    / "metric_sensitive_top100.csv"
)

HEADLINE_FILE = (
    INPUT_DIR
    / "research_headline_metrics.json"
)

SCATTER_UTCI_AIR = (
    INPUT_DIR
    / "cross_metric_scatter_utci_air.csv"
)

SCATTER_UTCI_NIGHT = (
    INPUT_DIR
    / "cross_metric_scatter_utci_night.csv"
)

SCATTER_AIR_NIGHT = (
    INPUT_DIR
    / "cross_metric_scatter_air_night.csv"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "work"
    / "outputs"
    / "europe_scope_v2"
    / "research_app_data"
)

CITY_OUTPUT_DIR = (
    OUTPUT_DIR
    / "cities"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CITY_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100


# ============================================================
# JSON CLEANING
# ============================================================

def clean_value(value):

    if value is None:
        return None

    if isinstance(
        value,
        (
            np.bool_,
            bool,
        ),
    ):
        return bool(value)

    if isinstance(
        value,
        (
            np.integer,
            int,
        ),
    ):
        return int(value)

    if isinstance(
        value,
        (
            np.floating,
            float,
        ),
    ):

        value = float(value)

        if math.isnan(value):
            return None

        if math.isinf(value):
            return None

        return value

    if pd.isna(value):
        return None

    return value


def clean_record(record: dict) -> dict:

    return {
        key: clean_value(value)
        for key, value in record.items()
    }


def dataframe_records(frame: pd.DataFrame) -> list[dict]:

    return [
        clean_record(record)
        for record
        in frame.to_dict(
            orient="records"
        )
    ]


def write_json(
    filename: str,
    payload,
):

    path = (
        OUTPUT_DIR
        / filename
    )

    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(
                ",",
                ":",
            ),
        ),
        encoding="utf-8",
    )

    return path


# ============================================================
# INPUT CHECK
# ============================================================

required_files = [

    CITY_TABLE,
    REFERENCE_TABLE,

    COUNTRY_TABLE,
    SUBREGION_TABLE,

    STABILITY_TABLE,
    TYPOLOGY_TABLE,

    RANK_DISTRIBUTION,
    PERCENTILE_DISTRIBUTION,

    STABLE_HOT_TABLE,
    SENSITIVE_TABLE,

    HEADLINE_FILE,

    SCATTER_UTCI_AIR,
    SCATTER_UTCI_NIGHT,
    SCATTER_AIR_NIGHT,
]


for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing research product:\n{path}"
        )


# ============================================================
# READ
# ============================================================

print()
print("=" * 84)
print("ORBIDENSE")
print("EUROPE SCOPE V2")
print("RESEARCH APPLICATION DATA BUILDER")
print("=" * 84)


cities = pd.read_csv(
    CITY_TABLE,
    dtype={
        "city_id": str,
    },
)


reference = pd.read_csv(
    REFERENCE_TABLE,
    dtype={
        "city_id": str,
    },
)


country = pd.read_csv(
    COUNTRY_TABLE
)


subregion = pd.read_csv(
    SUBREGION_TABLE
)


stability = pd.read_csv(
    STABILITY_TABLE
)


typology = pd.read_csv(
    TYPOLOGY_TABLE
)


rank_distribution = pd.read_csv(
    RANK_DISTRIBUTION
)


percentile_distribution = pd.read_csv(
    PERCENTILE_DISTRIBUTION
)


stable_hot = pd.read_csv(
    STABLE_HOT_TABLE,
    dtype={
        "city_id": str,
    },
)


sensitive = pd.read_csv(
    SENSITIVE_TABLE,
    dtype={
        "city_id": str,
    },
)


scatter_utci_air = pd.read_csv(
    SCATTER_UTCI_AIR,
    dtype={
        "city_id": str,
    },
)


scatter_utci_night = pd.read_csv(
    SCATTER_UTCI_NIGHT,
    dtype={
        "city_id": str,
    },
)


scatter_air_night = pd.read_csv(
    SCATTER_AIR_NIGHT,
    dtype={
        "city_id": str,
    },
)


headline = json.loads(
    HEADLINE_FILE.read_text(
        encoding="utf-8"
    )
)


print()
print(
    "CITY RESEARCH ROWS:",
    len(cities),
)


if len(cities) != EXPECTED_CITIES:

    raise RuntimeError(
        f"Expected {EXPECTED_CITIES} research cities, "
        f"found {len(cities)}."
    )


# ============================================================
# 1. OVERVIEW
# ============================================================

print()
print("=" * 84)
print("BUILDING OVERVIEW")
print("=" * 84)


overview = {

    "scope": {
        "id":
            "europe_scope_v2",

        "label":
            "Europe Scope V2",

        "city_count":
            EXPECTED_CITIES,

        "period":
            "JJA 2024",
    },

    "available_modules": {

        "utci":
            True,

        "air_temperature":
            True,

        "night_heat":
            True,

        "metric_disagreement":
            True,

        "rank_stability":
            True,

        "heat_typology":
            True,

        "stable_hot_consensus":
            True,

        "surface_temperature":
            False,

        "long_term_climatology":
            False,

        "trend_analysis":
            False,

        "cooling_equity":
            False,

        "intervention_evidence":
            False,
    },

    "headline_results":
        headline,

    "interpretation": (
        "UTCI, air temperature and nighttime temperature are strongly "
        "correlated across the European city system, but individual "
        "cities can shift materially in relative position depending "
        "on the metric used."
    ),
}


write_json(
    "overview.json",
    overview,
)


# ============================================================
# 2. CORRELATIONS
# ============================================================

print(
    "BUILDING CORRELATIONS..."
)


correlations = {

    "city_count":
        EXPECTED_CITIES,

    "pairs": [

        {
            "metric_x":
                "UTCI P95",

            "metric_y":
                "Air temperature P95",

            "pearson":
                headline[
                    "correlations"
                ][
                    "utci_air_pearson"
                ],

            "spearman":
                headline[
                    "correlations"
                ][
                    "utci_air_spearman"
                ],
        },

        {
            "metric_x":
                "UTCI P95",

            "metric_y":
                "Night heat P95",

            "pearson":
                headline[
                    "correlations"
                ][
                    "utci_night_pearson"
                ],

            "spearman":
                headline[
                    "correlations"
                ][
                    "utci_night_spearman"
                ],
        },

        {
            "metric_x":
                "Air temperature P95",

            "metric_y":
                "Night heat P95",

            "pearson":
                headline[
                    "correlations"
                ][
                    "air_night_pearson"
                ],

            "spearman":
                headline[
                    "correlations"
                ][
                    "air_night_spearman"
                ],
        },
    ],

    "scatter": {

        "utci_air":
            dataframe_records(
                scatter_utci_air
            ),

        "utci_night":
            dataframe_records(
                scatter_utci_night
            ),

        "air_night":
            dataframe_records(
                scatter_air_night
            ),
    },
}


write_json(
    "correlations.json",
    correlations,
)


# ============================================================
# 3. RANK STABILITY
# ============================================================

print(
    "BUILDING RANK STABILITY..."
)


rank_stability = {

    "summary":
        headline[
            "rank_stability"
        ],

    "rank_range_distribution":
        dataframe_records(
            rank_distribution
        ),

    "percentile_range_distribution":
        dataframe_records(
            percentile_distribution
        ),
}


write_json(
    "rank_stability.json",
    rank_stability,
)


# ============================================================
# 4. STABILITY CLASSES
# ============================================================

print(
    "BUILDING STABILITY CLASSES..."
)


write_json(

    "stability_classes.json",

    {
        "city_count":
            EXPECTED_CITIES,

        "classes":
            dataframe_records(
                stability
            ),
    },
)


# ============================================================
# 5. HEAT TYPOLOGY
# ============================================================

print(
    "BUILDING HEAT TYPOLOGY..."
)


write_json(

    "heat_typologies.json",

    {
        "city_count":
            EXPECTED_CITIES,

        "typologies":
            dataframe_records(
                typology
            ),
    },
)


# ============================================================
# 6. STABLE HOT
# ============================================================

print(
    "BUILDING STABLE-HOT TABLE..."
)


write_json(

    "stable_hot.json",

    {
        "total_stable_hot":
            int(
                headline[
                    "city_classification"
                ][
                    "stable_hot_count"
                ]
            ),

        "top":
            dataframe_records(
                stable_hot
            ),
    },
)


# ============================================================
# 7. METRIC SENSITIVE
# ============================================================

print(
    "BUILDING METRIC-SENSITIVE TABLE..."
)


write_json(

    "metric_sensitive.json",

    {
        "metric_sensitive_count":
            int(
                headline[
                    "city_classification"
                ][
                    "metric_sensitive_count"
                ]
            ),

        "highly_metric_sensitive_count":
            int(
                headline[
                    "city_classification"
                ][
                    "highly_metric_sensitive_count"
                ]
            ),

        "top":
            dataframe_records(
                sensitive
            ),
    },
)


# ============================================================
# 8. COUNTRY
# ============================================================

print(
    "BUILDING COUNTRY SUMMARY..."
)


write_json(

    "country_summary.json",

    {
        "countries":
            dataframe_records(
                country
            ),
    },
)


# ============================================================
# 9. SUBREGION
# ============================================================

print(
    "BUILDING SUBREGION SUMMARY..."
)


write_json(

    "subregion_summary.json",

    {
        "subregions":
            dataframe_records(
                subregion
            ),
    },
)


# ============================================================
# 10. REFERENCE CITIES
# ============================================================

print(
    "BUILDING REFERENCE CITIES..."
)


write_json(

    "reference_cities.json",

    {
        "cities":
            dataframe_records(
                reference
            ),
    },
)


# ============================================================
# 11. CITY INDEX
# ============================================================

print(
    "BUILDING CITY INDEX..."
)


index_columns = [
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

        "metric_stability",
        "heat_typology",

        "stable_hot",
        "stable_very_hot",
    ]
    if column
    in cities.columns
]


city_index = cities[
    index_columns
].copy()


write_json(

    "city_index.json",

    {
        "city_count":
            len(
                city_index
            ),

        "cities":
            dataframe_records(
                city_index
            ),
    },
)


# ============================================================
# 12. INDIVIDUAL CITY RESEARCH FILES
# ============================================================

print()
print("=" * 84)
print("BUILDING INDIVIDUAL CITY RESEARCH FILES")
print("=" * 84)


for number, record in enumerate(

    cities.to_dict(
        orient="records"
    ),

    start=1,
):

    if (
        number == 1
        or
        number % 100 == 0
        or
        number == len(cities)
    ):

        print(
            f"CITY JSON {number}/{len(cities)}"
        )

    record = clean_record(
        record
    )

    city_id = str(
        record[
            "city_id"
        ]
    )

    payload = {

        "identity": {

            "city_id":
                city_id,

            "city_name":
                record.get(
                    "city_name"
                ),

            "country":
                record.get(
                    "country"
                ),

            "subregion":
                record.get(
                    "un_m49_subregion"
                ),

            "population_2025":
                record.get(
                    "population_2025"
                ),

            "latitude":
                record.get(
                    "scope_latitude"
                ),

            "longitude":
                record.get(
                    "scope_longitude"
                ),
        },

        "metrics": {

            "utci_p95_c":
                record.get(
                    "utci_p95_c"
                ),

            "air_temperature_p95_c":
                record.get(
                    "t2m_p95_c"
                ),

            "night_temperature_p95_c":
                record.get(
                    "night_t2m_p95_c"
                ),
        },

        "ranking": {

            "utci_rank":
                record.get(
                    "rank_utci"
                ),

            "air_temperature_rank":
                record.get(
                    "rank_air"
                ),

            "night_heat_rank":
                record.get(
                    "rank_night"
                ),

            "utci_percentile":
                record.get(
                    "percentile_utci"
                ),

            "air_temperature_percentile":
                record.get(
                    "percentile_air"
                ),

            "night_heat_percentile":
                record.get(
                    "percentile_night"
                ),
        },

        "robustness": {

            "rank_range":
                record.get(
                    "rank_range"
                ),

            "rank_sd":
                record.get(
                    "rank_sd"
                ),

            "percentile_range":
                record.get(
                    "percentile_range"
                ),

            "mean_heat_percentile":
                record.get(
                    "mean_heat_percentile"
                ),

            "hottest_metric":
                record.get(
                    "hottest_metric"
                ),

            "coolest_metric":
                record.get(
                    "coolest_metric"
                ),

            "metric_stability":
                record.get(
                    "metric_stability"
                ),
        },

        "typology": {

            "heat_typology":
                record.get(
                    "heat_typology"
                ),

            "stable_hot":
                record.get(
                    "stable_hot"
                ),

            "stable_very_hot":
                record.get(
                    "stable_very_hot"
                ),

            "stable_cool":
                record.get(
                    "stable_cool"
                ),
        },

        "differences": {

            "night_minus_air_percentile":
                record.get(
                    "night_minus_air_percentile"
                ),

            "utci_minus_air_percentile":
                record.get(
                    "utci_minus_air_percentile"
                ),

            "utci_minus_night_percentile":
                record.get(
                    "utci_minus_night_percentile"
                ),
        },

        "night_persistence": {

            "nights_tmin_ge_20":
                record.get(
                    "nights_tmin_ge_20"
                ),

            "nights_tmin_ge_22":
                record.get(
                    "nights_tmin_ge_22"
                ),

            "nights_tmean_ge_20":
                record.get(
                    "nights_tmean_ge_20"
                ),

            "nights_tmean_ge_22":
                record.get(
                    "nights_tmean_ge_22"
                ),
        },

        "evidence": {

            "reanalysis":
                True,

            "computational_qa":
                True,

            "multi_metric_analysis":
                True,

            "independent_validation":
                False,

            "long_term_climatology":
                False,

            "causal_evidence":
                False,

            "decision_support":
                False,
        },
    }


    city_path = (
        CITY_OUTPUT_DIR
        / f"{city_id}.json"
    )


    city_path.write_text(

        json.dumps(
            payload,
            ensure_ascii=False,
            separators=(
                ",",
                ":",
            ),
        ),

        encoding="utf-8",
    )


# ============================================================
# QA
# ============================================================

print()
print("=" * 84)
print("RESEARCH APPLICATION DATA QA")
print("=" * 84)


actual_city_files = len(
    list(
        CITY_OUTPUT_DIR.glob(
            "*.json"
        )
    )
)


checks = {

    "city table":
        len(cities)
        ==
        EXPECTED_CITIES,

    "city index":
        len(city_index)
        ==
        EXPECTED_CITIES,

    "individual city files":
        actual_city_files
        ==
        EXPECTED_CITIES,

    "UTCI values complete":
        cities[
            "utci_p95_c"
        ].isna().sum()
        ==
        0,

    "air-temperature values complete":
        cities[
            "t2m_p95_c"
        ].isna().sum()
        ==
        0,

    "night-heat values complete":
        cities[
            "night_t2m_p95_c"
        ].isna().sum()
        ==
        0,

    "stability complete":
        cities[
            "metric_stability"
        ].isna().sum()
        ==
        0,

    "typology complete":
        cities[
            "heat_typology"
        ].isna().sum()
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
        "Research application data QA failed: "
        +
        ", ".join(
            failed
        )
    )


# ============================================================
# SUMMARY
# ============================================================

print()
print("=" * 84)
print("RESEARCH APPLICATION PACKAGE")
print("=" * 84)

print(
    "CITIES:",
    EXPECTED_CITIES,
)

print(
    "CITY JSON FILES:",
    actual_city_files,
)

print(
    "METRIC-SENSITIVE CITIES:",
    headline[
        "city_classification"
    ][
        "metric_sensitive_count"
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

print()
print(
    "OUTPUT:"
)

print(
    OUTPUT_DIR
)


print()
print("=" * 84)
print(
    "EUROPE SCOPE V2 RESEARCH APPLICATION "
    "DATA BUILD: PASS"
)
print("=" * 84)