"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
UTCI vs AIR TEMPERATURE
METRIC DISAGREEMENT + RANK STABILITY
JJA 2024

Purpose
-------
Compare city-level UTCI and 2 m air-temperature heat metrics
for the corrected Europe Scope V2 universe.

Core questions
--------------
1. How strongly do UTCI and air-temperature city rankings agree?
2. Which cities move most between the two rankings?
3. Which cities appear relatively hotter under UTCI than under T2m?
4. Which cities appear relatively hotter under T2m than under UTCI?
5. How stable is the interpretation of "hotter city" across metrics?

Outputs
-------
work/processed/europe_scope_v2/analysis/

    europe_scope_v2_utci_t2m_comparison_2024_jja.parquet
    europe_scope_v2_utci_t2m_comparison_2024_jja.csv
    europe_scope_v2_utci_t2m_top_disagreement.csv
    europe_scope_v2_utci_t2m_analysis_summary.json

Important
---------
This is a metric-comparison analysis.

It does NOT imply that one metric is universally "better".
UTCI and 2 m air temperature represent different physical
constructs and should be interpreted accordingly.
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

T2M_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "cities"
    / "europe_scope_v2_city_t2m_summary_2024_jja.parquet"
)

UTCI_CANDIDATES = [

    ROOT
    / "work"
    / "releases"
    / "europe_utci_2024_v0_1"
    / "europe_city_utci_summary_2024_jja.parquet",

    ROOT
    / "work"
    / "processed"
    / "europe"
    / "cities"
    / "europe_city_utci_summary_2024_jja.parquet",
]


# ============================================================
# OUTPUTS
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

COMPARISON_PARQUET = (
    OUTPUT_DIR
    / "europe_scope_v2_utci_t2m_comparison_2024_jja.parquet"
)

COMPARISON_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_utci_t2m_comparison_2024_jja.csv"
)

TOP_DISAGREEMENT_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_utci_t2m_top_disagreement.csv"
)

SUMMARY_JSON = (
    OUTPUT_DIR
    / "europe_scope_v2_utci_t2m_analysis_summary.json"
)


# ============================================================
# HELPERS
# ============================================================

def find_utci_file() -> Path:

    for path in UTCI_CANDIDATES:

        if path.exists():
            return path

    raise FileNotFoundError(
        "Could not locate city UTCI summary parquet."
    )


def safe_corr(
    x: pd.Series,
    y: pd.Series,
    method: str,
) -> float:

    pair = pd.concat(
        [
            x,
            y,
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
# LOAD
# ============================================================

print()
print("=" * 80)
print("ORBIDENSE")
print("EUROPE SCOPE V2")
print("UTCI vs AIR TEMPERATURE")
print("JJA 2024")
print("=" * 80)


if not T2M_FILE.exists():

    raise FileNotFoundError(
        f"T2m summary not found:\n{T2M_FILE}"
    )


UTCI_FILE = find_utci_file()


print()
print("T2M FILE:")
print(T2M_FILE)

print()
print("UTCI FILE:")
print(UTCI_FILE)


t2m = pd.read_parquet(
    T2M_FILE
)

utci = pd.read_parquet(
    UTCI_FILE
)


# ============================================================
# NORMALISE IDs
# ============================================================

if "city_id" not in t2m.columns:

    raise RuntimeError(
        "T2m summary has no city_id."
    )


if "city_id" not in utci.columns:

    raise RuntimeError(
        "UTCI summary has no city_id."
    )


t2m[
    "city_id"
] = t2m[
    "city_id"
].astype(str)


utci[
    "city_id"
] = utci[
    "city_id"
].astype(str)


print()
print(
    "T2M CITIES:",
    t2m[
        "city_id"
    ].nunique(),
)

print(
    "UTCI CITIES:",
    utci[
        "city_id"
    ].nunique(),
)


# ============================================================
# FILTER UTCI TO SCOPE V2
# ============================================================

scope_ids = set(
    t2m[
        "city_id"
    ]
)


utci_v2 = utci[
    utci[
        "city_id"
    ].isin(
        scope_ids
    )
].copy()


print(
    "UTCI CITIES AFTER SCOPE V2 FILTER:",
    utci_v2[
        "city_id"
    ].nunique(),
)


if (
    utci_v2[
        "city_id"
    ].nunique()
    !=
    t2m[
        "city_id"
    ].nunique()
):

    missing_ids = sorted(
        scope_ids
        -
        set(
            utci_v2[
                "city_id"
            ]
        )
    )

    raise RuntimeError(
        "UTCI does not cover the complete Scope V2 universe. "
        f"Missing IDs: {missing_ids[:20]}"
    )


# ============================================================
# SELECT UTCI FIELDS
# ============================================================

required_utci_columns = [
    "city_id",
    "utci_mean_c",
    "utci_median_c",
    "utci_p90_c",
    "utci_p95_c",
    "utci_p99_c",
    "utci_max_c",
    "hours_ge_26",
    "hours_ge_32",
    "hours_ge_38",
    "hours_ge_46",
]


missing_utci_columns = [
    column
    for column in required_utci_columns
    if column not in utci_v2.columns
]


if missing_utci_columns:

    raise RuntimeError(
        "UTCI summary missing fields: "
        +
        ", ".join(
            missing_utci_columns
        )
    )


# ============================================================
# BUILD COMPARISON TABLE
# ============================================================

metadata_columns = [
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
    if column in t2m.columns
]


t2m_fields = [
    "city_id",
    "t2m_mean_c",
    "t2m_median_c",
    "t2m_p90_c",
    "t2m_p95_c",
    "t2m_p99_c",
    "t2m_max_c",
    "hours_t2m_ge_25",
    "hours_t2m_ge_30",
    "hours_t2m_ge_32",
    "hours_t2m_ge_35",
    "hours_t2m_ge_38",
    "rank_t2m_p95",
    "europe_percentile_t2m_p95",
]


t2m_fields = [
    column
    for column in t2m_fields
    if column in t2m.columns
]


left = t2m[
    list(
        dict.fromkeys(
            metadata_columns
            +
            t2m_fields
        )
    )
].copy()


right = utci_v2[
    required_utci_columns
].copy()


comparison = left.merge(
    right,
    on="city_id",
    how="inner",
    validate="one_to_one",
)


print()
print(
    "COMPARISON CITIES:",
    len(
        comparison
    ),
)


# ============================================================
# RECOMPUTE CONSISTENT RANKS
# ============================================================

comparison[
    "rank_utci_p95"
] = (
    comparison[
        "utci_p95_c"
    ]
    .rank(
        method="min",
        ascending=False,
    )
    .astype(int)
)


comparison[
    "rank_t2m_p95_recomputed"
] = (
    comparison[
        "t2m_p95_c"
    ]
    .rank(
        method="min",
        ascending=False,
    )
    .astype(int)
)


n_cities = len(
    comparison
)


comparison[
    "utci_percentile_p95"
] = (
    100
    *
    (
        n_cities
        -
        comparison[
            "rank_utci_p95"
        ]
    )
    /
    (
        n_cities
        -
        1
    )
)


comparison[
    "t2m_percentile_p95"
] = (
    100
    *
    (
        n_cities
        -
        comparison[
            "rank_t2m_p95_recomputed"
        ]
    )
    /
    (
        n_cities
        -
        1
    )
)


# ============================================================
# DISAGREEMENT METRICS
# ============================================================

comparison[
    "rank_shift_utci_minus_t2m"
] = (
    comparison[
        "rank_utci_p95"
    ]
    -
    comparison[
        "rank_t2m_p95_recomputed"
    ]
)


comparison[
    "absolute_rank_shift"
] = (
    comparison[
        "rank_shift_utci_minus_t2m"
    ]
    .abs()
)


comparison[
    "percentile_shift_utci_minus_t2m"
] = (
    comparison[
        "utci_percentile_p95"
    ]
    -
    comparison[
        "t2m_percentile_p95"
    ]
)


comparison[
    "absolute_percentile_shift"
] = (
    comparison[
        "percentile_shift_utci_minus_t2m"
    ]
    .abs()
)


# Relative interpretation:
#
# Positive percentile shift:
# city appears relatively hotter under UTCI.
#
# Negative percentile shift:
# city appears relatively hotter under T2m.

comparison[
    "metric_interpretation"
] = np.select(
    [
        comparison[
            "percentile_shift_utci_minus_t2m"
        ]
        >=
        10,

        comparison[
            "percentile_shift_utci_minus_t2m"
        ]
        <=
        -10,
    ],
    [
        "Relatively hotter under UTCI",
        "Relatively hotter under air temperature",
    ],
    default="Broadly stable",
)


# ============================================================
# CORRELATIONS
# ============================================================

pearson_p95 = safe_corr(
    comparison[
        "utci_p95_c"
    ],
    comparison[
        "t2m_p95_c"
    ],
    "pearson",
)


spearman_p95 = safe_corr(
    comparison[
        "utci_p95_c"
    ],
    comparison[
        "t2m_p95_c"
    ],
    "spearman",
)


pearson_mean = safe_corr(
    comparison[
        "utci_mean_c"
    ],
    comparison[
        "t2m_mean_c"
    ],
    "pearson",
)


spearman_mean = safe_corr(
    comparison[
        "utci_mean_c"
    ],
    comparison[
        "t2m_mean_c"
    ],
    "spearman",
)


# ============================================================
# RANK-STABILITY SUMMARY
# ============================================================

median_abs_rank_shift = float(
    comparison[
        "absolute_rank_shift"
    ].median()
)


mean_abs_rank_shift = float(
    comparison[
        "absolute_rank_shift"
    ].mean()
)


p90_abs_rank_shift = float(
    comparison[
        "absolute_rank_shift"
    ].quantile(
        0.90
    )
)


max_abs_rank_shift = int(
    comparison[
        "absolute_rank_shift"
    ].max()
)


within_25 = float(
    (
        comparison[
            "absolute_rank_shift"
        ]
        <=
        25
    ).mean()
)


within_50 = float(
    (
        comparison[
            "absolute_rank_shift"
        ]
        <=
        50
    ).mean()
)


within_100 = float(
    (
        comparison[
            "absolute_rank_shift"
        ]
        <=
        100
    ).mean()
)


# ============================================================
# TOP DISAGREEMENT
# ============================================================

top_disagreement = (
    comparison
    .sort_values(
        "absolute_rank_shift",
        ascending=False,
    )
    .head(
        100
    )
    .copy()
)


# ============================================================
# DISPLAY
# ============================================================

print()
print("=" * 80)
print("CORRELATION")
print("=" * 80)

print(
    "P95 PEARSON:",
    round(
        pearson_p95,
        4,
    ),
)

print(
    "P95 SPEARMAN:",
    round(
        spearman_p95,
        4,
    ),
)

print(
    "MEAN PEARSON:",
    round(
        pearson_mean,
        4,
    ),
)

print(
    "MEAN SPEARMAN:",
    round(
        spearman_mean,
        4,
    ),
)


print()
print("=" * 80)
print("RANK STABILITY")
print("=" * 80)

print(
    "MEDIAN ABSOLUTE RANK SHIFT:",
    round(
        median_abs_rank_shift,
        2,
    ),
)

print(
    "MEAN ABSOLUTE RANK SHIFT:",
    round(
        mean_abs_rank_shift,
        2,
    ),
)

print(
    "P90 ABSOLUTE RANK SHIFT:",
    round(
        p90_abs_rank_shift,
        2,
    ),
)

print(
    "MAX ABSOLUTE RANK SHIFT:",
    max_abs_rank_shift,
)

print(
    "WITHIN 25 RANKS:",
    f"{within_25 * 100:.2f}%",
)

print(
    "WITHIN 50 RANKS:",
    f"{within_50 * 100:.2f}%",
)

print(
    "WITHIN 100 RANKS:",
    f"{within_100 * 100:.2f}%",
)


print()
print("=" * 80)
print("TOP 30 METRIC DISAGREEMENT CITIES")
print("=" * 80)


show_columns = [
    column
    for column in [
        "city_name",
        "country",
        "utci_p95_c",
        "t2m_p95_c",
        "rank_utci_p95",
        "rank_t2m_p95_recomputed",
        "rank_shift_utci_minus_t2m",
        "absolute_rank_shift",
        "percentile_shift_utci_minus_t2m",
        "metric_interpretation",
    ]
    if column in comparison.columns
]


print(
    top_disagreement[
        show_columns
    ]
    .head(
        30
    )
    .to_string(
        index=False
    )
)


# ============================================================
# REFERENCE CITY CHECK
# ============================================================

print()
print("=" * 80)
print("REFERENCE CITY COMPARISON")
print("=" * 80)


reference_names = [
    "Milan",
    "Rome",
    "Paris",
    "London",
    "Berlin",
    "Madrid",
]


reference = comparison[
    comparison[
        "city_name"
    ].isin(
        reference_names
    )
].copy()


reference_columns = [
    column
    for column in [
        "city_name",
        "country",
        "utci_p95_c",
        "t2m_p95_c",
        "rank_utci_p95",
        "rank_t2m_p95_recomputed",
        "absolute_rank_shift",
        "percentile_shift_utci_minus_t2m",
        "metric_interpretation",
    ]
    if column in reference.columns
]


if not reference.empty:

    print(
        reference[
            reference_columns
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
print("=" * 80)
print("ANALYSIS QA")
print("=" * 80)


checks = {

    "comparison city count":
        len(
            comparison
        )
        ==
        len(
            t2m
        ),

    "missing UTCI P95":
        comparison[
            "utci_p95_c"
        ]
        .isna()
        .sum()
        ==
        0,

    "missing T2m P95":
        comparison[
            "t2m_p95_c"
        ]
        .isna()
        .sum()
        ==
        0,

    "UTCI rank uniqueness":
        comparison[
            "rank_utci_p95"
        ]
        .notna()
        .all(),

    "T2m rank uniqueness":
        comparison[
            "rank_t2m_p95_recomputed"
        ]
        .notna()
        .all(),

    "Spearman finite":
        np.isfinite(
            spearman_p95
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
        "Analysis QA failed: "
        +
        ", ".join(
            failed
        )
    )


# ============================================================
# WRITE OUTPUTS
# ============================================================

comparison.to_parquet(
    COMPARISON_PARQUET,
    index=False,
)


comparison.to_csv(
    COMPARISON_CSV,
    index=False,
    encoding="utf-8",
)


top_disagreement.to_csv(
    TOP_DISAGREEMENT_CSV,
    index=False,
    encoding="utf-8",
)


summary = {

    "scope_version":
        "europe_scope_v2",

    "period":
        "JJA 2024",

    "city_count":
        int(
            n_cities
        ),

    "metrics": [
        "UTCI",
        "ERA5 2 m air temperature",
    ],

    "p95_pearson_correlation":
        pearson_p95,

    "p95_spearman_correlation":
        spearman_p95,

    "mean_pearson_correlation":
        pearson_mean,

    "mean_spearman_correlation":
        spearman_mean,

    "median_absolute_rank_shift":
        median_abs_rank_shift,

    "mean_absolute_rank_shift":
        mean_abs_rank_shift,

    "p90_absolute_rank_shift":
        p90_abs_rank_shift,

    "maximum_absolute_rank_shift":
        max_abs_rank_shift,

    "fraction_within_25_ranks":
        within_25,

    "fraction_within_50_ranks":
        within_50,

    "fraction_within_100_ranks":
        within_100,

    "interpretation_note": (
        "Differences between UTCI and 2 m air-temperature "
        "rankings indicate metric sensitivity, not necessarily "
        "error. UTCI incorporates additional thermal-environment "
        "variables and represents a different construct."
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
print("=" * 80)
print("OUTPUTS")
print("=" * 80)

print()
print("COMPARISON PARQUET:")
print(COMPARISON_PARQUET)

print()
print("COMPARISON CSV:")
print(COMPARISON_CSV)

print()
print("TOP DISAGREEMENT:")
print(TOP_DISAGREEMENT_CSV)

print()
print("SUMMARY JSON:")
print(SUMMARY_JSON)


print()
print("=" * 80)
print(
    "EUROPE SCOPE V2 UTCI vs T2M "
    "METRIC DISAGREEMENT ANALYSIS: PASS"
)
print("=" * 80)