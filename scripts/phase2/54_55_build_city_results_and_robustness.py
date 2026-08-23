# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 54–55
#
# CITY-LEVEL PUBLICATION RESULTS
# +
# HOSTILE ROBUSTNESS AUDIT
#
# PURPOSE
# =============================================================================
#
# STEP 54
# -------
# Build publication- and website-ready city-level results from frozen
# Phase-2 outputs:
#
#   1. One-row-per-city publication table.
#   2. Top / bottom warming cities for:
#        - UTCI P95
#        - T2M P95
#        - nighttime Tmean P95
#   3. Fastest-warming city figure.
#   4. Daytime-versus-nighttime divergence figure.
#   5. Selected-city 1991–2025 trajectories.
#   6. Geographic distribution of extreme trajectory classes.
#
#
# STEP 55
# -------
# Attempt to break / falsify the named-city conclusions using:
#
#   1. Alternative time windows:
#        - 1991–2025
#        - 1995–2025
#        - 2000–2025
#
#   2. Rank stability across alternative windows.
#
#   3. Top-20 membership overlap across alternative windows.
#
#   4. Leave-one-year-out trend stability:
#        35 trend recalculations per city × dimension.
#
#   5. OLS / Theil-Sen / Mann-Kendall directional agreement.
#
#   6. HAC-FDR inference.
#
#   7. Selected-city hostile publication audit.
#
#   8. Spatial concentration of top-ranked cities.
#
#
# IMPORTANT
# =============================================================================
#
# This script DOES NOT modify upstream scientific results.
#
# It consumes frozen outputs from:
#
#   Step 42 — multimetric historical panel
#   Step 44 — inferential city trend models
#   Step 52 — city trajectory extremes
#   Step 53 — objective selected-city profiles
#
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone

import json
import math

import numpy as np
import pandas as pd

from scipy import stats

import matplotlib.pyplot as plt


# =============================================================================
# PROJECT PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = (
    ROOT
    / "work"
    / "phase2_longterm"
)

ANALYSIS_DIR = (
    PHASE2
    / "analysis"
)

PROCESSED_DIR = (
    PHASE2
    / "processed"
)

VALIDATION_DIR = (
    PHASE2
    / "validation"
)


# =============================================================================
# INPUTS
# =============================================================================

TREND_FILE = (
    ANALYSIS_DIR
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

MULTIMETRIC_FILE = (
    PROCESSED_DIR
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

MASTER_52_FILE = (
    ANALYSIS_DIR
    / "city_trajectory_extremes"
    / "city_thermal_trajectory_master.parquet"
)

CASES_53_FILE = (
    ANALYSIS_DIR
    / "city_profiles"
    / "phase2_city_profile_case_selection.parquet"
)


# =============================================================================
# OUTPUTS
# =============================================================================

OUTPUT_ROOT = (
    PHASE2
    / "visual_products"
    / "step54_55_city_results"
)

FIGURE_DIR = (
    OUTPUT_ROOT
    / "figures"
)

SOURCE_DIR = (
    OUTPUT_ROOT
    / "sources"
)

TABLE_DIR = (
    OUTPUT_ROOT
    / "tables"
)

ROBUSTNESS_DIR = (
    OUTPUT_ROOT
    / "robustness"
)

METADATA_DIR = (
    OUTPUT_ROOT
    / "metadata"
)


for folder in [
    OUTPUT_ROOT,
    FIGURE_DIR,
    SOURCE_DIR,
    TABLE_DIR,
    ROBUSTNESS_DIR,
    METADATA_DIR,
    VALIDATION_DIR,
]:
    folder.mkdir(
        parents=True,
        exist_ok=True,
    )


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_MODELS = 3300

TOP_N = 20

WINDOWS = {
    "1991_2025": (1991, 2025),
    "1995_2025": (1995, 2025),
    "2000_2025": (2000, 2025),
}

DIMENSION_CONFIG = {

    "UTCI": {
        "annual_column": "utci_p95_c",
        "trend_column": "utci_trend",
        "label": "UTCI P95",
    },

    "T2M": {
        "annual_column": "t2m_p95_c",
        "trend_column": "t2m_trend",
        "label": "T2M P95",
    },

    "NIGHT": {
        "annual_column": "night_tmean_p95_c",
        "trend_column": "night_trend",
        "label": "Night P95",
    },

}

NEARBY_DISTANCE_KM = 100.0


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 112
    )

    print(text)

    print(
        "=" * 112
    )


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def save_json(
    path,
    payload,
):

    temporary = (
        path.with_suffix(
            path.suffix
            +
            ".tmp"
        )
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    temporary.replace(
        path
    )


def save_figure(
    figure,
    filename_stem,
):

    png_path = (
        FIGURE_DIR
        /
        f"{filename_stem}.png"
    )

    pdf_path = (
        FIGURE_DIR
        /
        f"{filename_stem}.pdf"
    )

    figure.savefig(
        png_path,
        dpi=300,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(
        figure
    )

    return (
        png_path,
        pdf_path,
    )


def linear_slope_per_decade(
    years,
    values,
):

    years = np.asarray(
        years,
        dtype=float,
    )

    values = np.asarray(
        values,
        dtype=float,
    )

    valid = (
        np.isfinite(
            years
        )
        &
        np.isfinite(
            values
        )
    )

    years = years[
        valid
    ]

    values = values[
        valid
    ]

    if len(values) < 3:

        return np.nan

    x = (
        years
        -
        years.mean()
    )

    slope_per_year = (
        np.polyfit(
            x,
            values,
            1,
        )[0]
    )

    return float(
        slope_per_year
        *
        10.0
    )


def safe_spearman(
    x,
    y,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    y = np.asarray(
        y,
        dtype=float,
    )

    valid = (
        np.isfinite(x)
        &
        np.isfinite(y)
    )

    if valid.sum() < 3:

        return (
            np.nan,
            np.nan,
        )

    result = stats.spearmanr(
        x[valid],
        y[valid],
    )

    return (
        float(
            result.statistic
        ),
        float(
            result.pvalue
        ),
    )


def haversine_km(
    lat1,
    lon1,
    lat2,
    lon2,
):

    earth_radius_km = 6371.0088

    phi1 = math.radians(
        lat1
    )

    phi2 = math.radians(
        lat2
    )

    delta_phi = math.radians(
        lat2
        -
        lat1
    )

    delta_lambda = math.radians(
        lon2
        -
        lon1
    )

    a = (
        math.sin(
            delta_phi
            /
            2.0
        ) ** 2
        +
        math.cos(
            phi1
        )
        *
        math.cos(
            phi2
        )
        *
        math.sin(
            delta_lambda
            /
            2.0
        ) ** 2
    )

    return float(
        2.0
        *
        earth_radius_km
        *
        math.asin(
            math.sqrt(
                a
            )
        )
    )


# =============================================================================
# LOAD INPUTS
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 54–55 — CITY RESULTS + HOSTILE ROBUSTNESS AUDIT"
)


for required_path in [
    TREND_FILE,
    MULTIMETRIC_FILE,
    MASTER_52_FILE,
    CASES_53_FILE,
]:

    if not required_path.exists():

        raise FileNotFoundError(
            f"Required input does not exist:\n{required_path}"
        )


trends = pd.read_parquet(
    TREND_FILE
)

panel = pd.read_parquet(
    MULTIMETRIC_FILE
)

master = pd.read_parquet(
    MASTER_52_FILE
)

cases = pd.read_parquet(
    CASES_53_FILE
)


print(
    f"TREND MODELS: {len(trends):,}"
)

print(
    f"MASTER CITIES: {len(master):,}"
)

print(
    f"PANEL ROWS: {len(panel):,}"
)

print(
    f"SELECTED CASE RECORDS: {len(cases):,}"
)


# =============================================================================
# BASIC INPUT QA
# =============================================================================

if len(trends) != EXPECTED_MODELS:

    raise RuntimeError(
        f"Expected {EXPECTED_MODELS:,} trend models; "
        f"found {len(trends):,}."
    )


if len(master) != EXPECTED_CITIES:

    raise RuntimeError(
        f"Expected {EXPECTED_CITIES:,} cities in Step-52 master; "
        f"found {len(master):,}."
    )


if (
    master["city_id"]
    .nunique()
    !=
    EXPECTED_CITIES
):

    raise RuntimeError(
        "Step-52 master does not contain exactly "
        "1,100 unique city IDs."
    )


expected_panel_rows = (
    EXPECTED_CITIES
    *
    EXPECTED_YEARS
)


if len(panel) != expected_panel_rows:

    raise RuntimeError(
        f"Expected {expected_panel_rows:,} city-year rows; "
        f"found {len(panel):,}."
    )


# =============================================================================
# NORMALIZE IDENTIFIERS
# =============================================================================

for dataframe in [
    trends,
    panel,
    master,
    cases,
]:

    dataframe[
        "city_id"
    ] = (
        dataframe[
            "city_id"
        ]
        .astype(str)
    )


panel[
    "year"
] = (
    panel[
        "year"
    ]
    .astype(int)
)


# =============================================================================
# VERIFY REQUIRED PANEL FIELDS
# =============================================================================

required_panel_fields = [
    "city_id",
    "city_name",
    "country",
    "year",
    "utci_p95_c",
    "t2m_p95_c",
    "night_tmean_p95_c",
]


missing_panel_fields = [
    column
    for column in required_panel_fields
    if column not in panel.columns
]


if missing_panel_fields:

    raise RuntimeError(
        "Historical panel is missing required fields: "
        f"{missing_panel_fields}"
    )


# =============================================================================
# STEP-53 CASE MAP
# =============================================================================

case_map = (
    cases
    .groupby(
        "city_id"
    )[
        "case_type"
    ]
    .apply(
        lambda values:
            " | ".join(
                sorted(
                    set(
                        values
                    )
                )
            )
    )
    .reset_index()
)


master = (
    master
    .drop(
        columns=[
            "case_type",
        ],
        errors="ignore",
    )
    .merge(
        case_map,
        on="city_id",
        how="left",
        validate="one_to_one",
    )
)


master[
    "selected_case"
] = (
    master[
        "case_type"
    ]
    .notna()
)


# =============================================================================
# STEP 54A
# BUILD PUBLICATION CITY TABLE
# =============================================================================

banner(
    "STEP 54A — BUILDING PUBLICATION CITY RESULTS TABLE"
)


publication_columns = [

    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "population_2025",
    "scope_latitude",
    "scope_longitude",

    "utci_trend",
    "t2m_trend",
    "night_trend",

    "utci_warming_rank",
    "t2m_warming_rank",
    "night_warming_rank",

    "utci_minus_t2m",
    "utci_minus_night",
    "t2m_minus_night",

    "abs_utci_t2m_gap",
    "abs_utci_night_gap",
    "abs_t2m_night_gap",

    "trend_crossmetric_range",
    "trend_crossmetric_mean",

    "positive_dimensions",

    "hac_fdr_significant_dimensions",
    "hac_fdr_significant_all_three",

    "strong_all_dimension_warming",
    "daytime_dominant_warming",
    "nighttime_dominant_warming",

    "trajectory_class",

    "selected_case",
    "case_type",

]


missing_publication_fields = [
    column
    for column in publication_columns
    if column not in master.columns
]


if missing_publication_fields:

    raise RuntimeError(
        "Step-52 master is missing publication fields: "
        f"{missing_publication_fields}"
    )


publication_city = (
    master[
        publication_columns
    ]
    .copy()
)


publication_parquet = (
    TABLE_DIR
    / "phase2_city_publication_results.parquet"
)


publication_csv = (
    TABLE_DIR
    / "phase2_city_publication_results.csv"
)


publication_city.to_parquet(
    publication_parquet,
    index=False,
)


publication_city.to_csv(
    publication_csv,
    index=False,
)


# =============================================================================
# STEP 54B
# TOP AND BOTTOM NAMED CITY TABLES
# =============================================================================

banner(
    "STEP 54B — BUILDING NAMED-CITY RESULT TABLES"
)


ranked_outputs = {}


for (
    dimension,
    config,
) in DIMENSION_CONFIG.items():

    trend_column = (
        config[
            "trend_column"
        ]
    )


    top = (
        publication_city
        .sort_values(
            trend_column,
            ascending=False,
        )
        .head(
            TOP_N
        )
        .copy()
    )


    bottom = (
        publication_city
        .sort_values(
            trend_column,
            ascending=True,
        )
        .head(
            TOP_N
        )
        .copy()
    )


    top.insert(
        0,
        "rank",
        np.arange(
            1,
            len(top)
            +
            1,
        ),
    )


    bottom.insert(
        0,
        "rank",
        np.arange(
            1,
            len(bottom)
            +
            1,
        ),
    )


    top.to_parquet(
        TABLE_DIR
        /
        f"top20_{dimension.lower()}_warming_publication.parquet",
        index=False,
    )


    bottom.to_parquet(
        TABLE_DIR
        /
        f"bottom20_{dimension.lower()}_warming_publication.parquet",
        index=False,
    )


    ranked_outputs[
        f"{dimension}_top"
    ] = top


    ranked_outputs[
        f"{dimension}_bottom"
    ] = bottom


# =============================================================================
# FIGURE 54-1
# FASTEST WARMING CITIES
# =============================================================================

banner(
    "FIGURE 54-1 — FASTEST WARMING CITIES"
)


figure, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(
        16,
        9,
    ),
)


for (
    axis,
    dimension,
) in zip(
    axes,
    DIMENSION_CONFIG.keys(),
):

    config = (
        DIMENSION_CONFIG[
            dimension
        ]
    )


    top = (
        ranked_outputs[
            f"{dimension}_top"
        ]
        .head(
            12
        )
        .sort_values(
            config[
                "trend_column"
            ],
            ascending=True,
        )
    )


    axis.barh(
        top[
            "city_name"
        ],
        top[
            config[
                "trend_column"
            ]
        ],
    )


    axis.set_title(
        config[
            "label"
        ]
    )


    axis.set_xlabel(
        "Trend (°C per decade)"
    )


    axis.grid(
        axis="x",
        alpha=0.2,
    )


figure.suptitle(
    "Fastest-warming European urban centres, 1991–2025",
    fontsize=16,
)


figure.tight_layout()


save_figure(
    figure,
    "fig54_01_fastest_warming_cities",
)


fastest_source = pd.concat(
    [
        ranked_outputs[
            f"{dimension}_top"
        ]
        .head(
            12
        )
        .assign(
            dimension=dimension
        )

        for dimension in (
            DIMENSION_CONFIG.keys()
        )
    ],
    ignore_index=True,
)


fastest_source.to_parquet(
    SOURCE_DIR
    / "fig54_01_fastest_warming_cities_source.parquet",
    index=False,
)


# =============================================================================
# FIGURE 54-2
# DAYTIME VS NIGHTTIME TREND DIVERGENCE
# =============================================================================

banner(
    "FIGURE 54-2 — DAYTIME VS NIGHTTIME TREND DIVERGENCE"
)


figure, axis = plt.subplots(
    figsize=(
        11,
        9,
    )
)


axis.scatter(
    publication_city[
        "t2m_trend"
    ],
    publication_city[
        "night_trend"
    ],
    alpha=0.45,
    s=28,
)


minimum_axis = float(
    min(
        publication_city[
            "t2m_trend"
        ].min(),
        publication_city[
            "night_trend"
        ].min(),
    )
)


maximum_axis = float(
    max(
        publication_city[
            "t2m_trend"
        ].max(),
        publication_city[
            "night_trend"
        ].max(),
    )
)


axis.plot(
    [
        minimum_axis,
        maximum_axis,
    ],
    [
        minimum_axis,
        maximum_axis,
    ],
    linestyle="--",
    linewidth=1.2,
)


selected_rows = (
    publication_city.loc[
        publication_city[
            "selected_case"
        ]
    ]
    .copy()
)


axis.scatter(
    selected_rows[
        "t2m_trend"
    ],
    selected_rows[
        "night_trend"
    ],
    s=80,
)


for _, row in (
    selected_rows.iterrows()
):

    axis.annotate(
        row[
            "city_name"
        ],
        (
            row[
                "t2m_trend"
            ],
            row[
                "night_trend"
            ],
        ),
        xytext=(
            5,
            5,
        ),
        textcoords="offset points",
        fontsize=8,
    )


axis.set_xlabel(
    "T2M P95 trend (°C per decade)"
)


axis.set_ylabel(
    "Night P95 trend (°C per decade)"
)


axis.set_title(
    "Daytime versus nighttime heat trends across 1,100 European cities"
)


axis.grid(
    alpha=0.2
)


figure.tight_layout()


save_figure(
    figure,
    "fig54_02_day_vs_night_divergence",
)


publication_city[
    [
        "city_id",
        "city_name",
        "country",
        "t2m_trend",
        "night_trend",
        "t2m_minus_night",
        "selected_case",
        "case_type",
    ]
].to_parquet(
    SOURCE_DIR
    / "fig54_02_day_vs_night_divergence_source.parquet",
    index=False,
)


# =============================================================================
# FIGURE 54-3
# SELECTED CITY TRAJECTORIES
#
# IMPORTANT FIX:
# city_name and country ALREADY exist in the historical panel.
# We merge ONLY case_type to prevent:
#
#   city_name_x
#   city_name_y
#
# and the previous KeyError.
# =============================================================================

banner(
    "FIGURE 54-3 — SELECTED CITY TRAJECTORIES"
)


selected_ids = (
    selected_rows[
        "city_id"
    ]
    .unique()
    .tolist()
)


selected_panel = (
    panel.loc[
        panel[
            "city_id"
        ]
        .isin(
            selected_ids
        )
    ]
    .copy()
)


selected_case_labels = (
    publication_city.loc[
        publication_city[
            "selected_case"
        ],
        [
            "city_id",
            "case_type",
        ],
    ]
    .drop_duplicates(
        subset=[
            "city_id",
        ]
    )
)


selected_panel = (
    selected_panel
    .merge(
        selected_case_labels,
        on="city_id",
        how="left",
        validate="many_to_one",
    )
)


required_selected_panel_fields = [
    "city_id",
    "city_name",
    "country",
    "year",
    "case_type",
]


missing_selected_panel_fields = [
    column
    for column in required_selected_panel_fields
    if column not in selected_panel.columns
]


if missing_selected_panel_fields:

    raise RuntimeError(
        "Selected city panel is missing required fields "
        f"after case-label merge: "
        f"{missing_selected_panel_fields}"
    )


trajectory_records = []


for (
    city_id,
    group,
) in (
    selected_panel
    .groupby(
        "city_id"
    )
):

    group = (
        group
        .sort_values(
            "year"
        )
        .copy()
    )


    for (
        dimension,
        config,
    ) in (
        DIMENSION_CONFIG.items()
    ):

        value_column = (
            config[
                "annual_column"
            ]
        )


        values = pd.to_numeric(
            group[
                value_column
            ],
            errors="coerce",
        )


        baseline_rows = (
            group.loc[
                group[
                    "year"
                ]
                ==
                1991,
                value_column,
            ]
        )


        if len(
            baseline_rows
        ) == 0:

            baseline = float(
                values.iloc[
                    0
                ]
            )

        else:

            baseline = float(
                baseline_rows.iloc[
                    0
                ]
            )


        for (
            year,
            value,
        ) in zip(
            group[
                "year"
            ],
            values,
        ):

            trajectory_records.append(
                {
                    "city_id":
                        city_id,

                    "city_name":
                        str(
                            group[
                                "city_name"
                            ]
                            .iloc[
                                0
                            ]
                        ),

                    "country":
                        str(
                            group[
                                "country"
                            ]
                            .iloc[
                                0
                            ]
                        ),

                    "case_type":
                        str(
                            group[
                                "case_type"
                            ]
                            .iloc[
                                0
                            ]
                        ),

                    "year":
                        int(
                            year
                        ),

                    "dimension":
                        dimension,

                    "value":
                        (
                            float(
                                value
                            )
                            if pd.notna(
                                value
                            )
                            else
                            np.nan
                        ),

                    "baseline_1991":
                        baseline,

                    "change_from_1991":
                        (
                            float(
                                value
                                -
                                baseline
                            )
                            if pd.notna(
                                value
                            )
                            else
                            np.nan
                        ),
                }
            )


trajectory_source = pd.DataFrame(
    trajectory_records
)


trajectory_source.to_parquet(
    SOURCE_DIR
    / "fig54_03_selected_city_trajectories_source.parquet",
    index=False,
)


city_order = (
    selected_rows[
        [
            "city_id",
            "city_name",
        ]
    ]
    .drop_duplicates()
    .sort_values(
        "city_name"
    )
)


number_of_cities = len(
    city_order
)


figure, axes = plt.subplots(
    nrows=number_of_cities,
    ncols=1,
    figsize=(
        12,
        max(
            3.0
            *
            number_of_cities,
            12,
        ),
    ),
    sharex=True,
)


if number_of_cities == 1:

    axes = [
        axes
    ]


for (
    axis,
    city_row,
) in zip(
    axes,
    city_order.itertuples(
        index=False
    ),
):

    city_id = str(
        city_row.city_id
    )


    city_data = (
        trajectory_source.loc[
            trajectory_source[
                "city_id"
            ]
            ==
            city_id
        ]
    )


    for dimension in (
        DIMENSION_CONFIG.keys()
    ):

        metric_data = (
            city_data.loc[
                city_data[
                    "dimension"
                ]
                ==
                dimension
            ]
        )


        axis.plot(
            metric_data[
                "year"
            ],
            metric_data[
                "change_from_1991"
            ],
            marker="o",
            markersize=2.5,
            label=dimension,
        )


    case_type = (
        selected_rows.loc[
            selected_rows[
                "city_id"
            ]
            ==
            city_id,
            "case_type",
        ]
        .iloc[
            0
        ]
    )


    axis.set_title(
        f"{city_row.city_name} — {case_type}",
        loc="left",
        fontsize=10,
    )


    axis.axhline(
        0,
        linewidth=0.8,
    )


    axis.grid(
        alpha=0.2
    )


    axis.set_ylabel(
        "Δ from 1991 (°C)"
    )


axes[
    0
].legend(
    ncol=3,
    frameon=False,
)


axes[
    -1
].set_xlabel(
    "Summer year"
)


figure.suptitle(
    "Selected city thermal trajectories relative to 1991",
    fontsize=16,
)


figure.tight_layout()


save_figure(
    figure,
    "fig54_03_selected_city_trajectories",
)


# =============================================================================
# FIGURE 54-4
# GEOGRAPHIC DISTRIBUTION OF EXTREME TRAJECTORIES
# =============================================================================

banner(
    "FIGURE 54-4 — GEOGRAPHIC DISTRIBUTION OF EXTREME TRAJECTORIES"
)


figure, axis = plt.subplots(
    figsize=(
        14,
        10,
    )
)


axis.scatter(
    publication_city[
        "scope_longitude"
    ],
    publication_city[
        "scope_latitude"
    ],
    s=12,
    alpha=0.25,
)


category_masks = {

    "strong_all_dimensions":
        publication_city[
            "strong_all_dimension_warming"
        ],

    "daytime_dominant":
        publication_city[
            "daytime_dominant_warming"
        ],

    "nighttime_dominant":
        publication_city[
            "nighttime_dominant_warming"
        ],

}


category_markers = {

    "strong_all_dimensions": "o",

    "daytime_dominant": "^",

    "nighttime_dominant": "s",

}


for (
    category_name,
    category_mask,
) in (
    category_masks.items()
):

    subset = (
        publication_city.loc[
            category_mask
        ]
    )


    axis.scatter(
        subset[
            "scope_longitude"
        ],
        subset[
            "scope_latitude"
        ],
        marker=category_markers[
            category_name
        ],
        s=34,
        alpha=0.75,
        label=category_name.replace(
            "_",
            " "
        ),
    )


for _, row in (
    selected_rows.iterrows()
):

    axis.annotate(
        row[
            "city_name"
        ],
        (
            row[
                "scope_longitude"
            ],
            row[
                "scope_latitude"
            ],
        ),
        xytext=(
            4,
            4,
        ),
        textcoords="offset points",
        fontsize=7,
    )


axis.set_xlabel(
    "Longitude"
)


axis.set_ylabel(
    "Latitude"
)


axis.set_title(
    "Geographic distribution of extreme thermal trajectories"
)


axis.grid(
    alpha=0.15
)


axis.legend(
    frameon=False
)


figure.tight_layout()


save_figure(
    figure,
    "fig54_04_extreme_trajectory_map",
)


# =============================================================================
# STEP 55A
# ALTERNATIVE TEMPORAL WINDOWS
# =============================================================================

banner(
    "STEP 55A — TEMPORAL-WINDOW ROBUSTNESS"
)


window_records = []


for (
    city_id,
    city_group,
) in (
    panel
    .groupby(
        "city_id"
    )
):

    city_group = (
        city_group
        .sort_values(
            "year"
        )
    )


    publication_row = (
        publication_city.loc[
            publication_city[
                "city_id"
            ]
            ==
            city_id
        ]
        .iloc[
            0
        ]
    )


    for (
        dimension,
        config,
    ) in (
        DIMENSION_CONFIG.items()
    ):

        value_column = (
            config[
                "annual_column"
            ]
        )


        for (
            window_name,
            window_limits,
        ) in (
            WINDOWS.items()
        ):

            start_year = (
                window_limits[
                    0
                ]
            )

            end_year = (
                window_limits[
                    1
                ]
            )


            subset = (
                city_group.loc[
                    city_group[
                        "year"
                    ]
                    .between(
                        start_year,
                        end_year,
                    )
                ]
            )


            slope = (
                linear_slope_per_decade(
                    subset[
                        "year"
                    ],
                    subset[
                        value_column
                    ],
                )
            )


            window_records.append(
                {
                    "city_id":
                        city_id,

                    "city_name":
                        publication_row[
                            "city_name"
                        ],

                    "country":
                        publication_row[
                            "country"
                        ],

                    "dimension":
                        dimension,

                    "window":
                        window_name,

                    "start_year":
                        start_year,

                    "end_year":
                        end_year,

                    "slope_c_per_decade":
                        slope,
                }
            )


window_slopes = pd.DataFrame(
    window_records
)


window_slopes[
    "warming_rank"
] = (
    window_slopes
    .groupby(
        [
            "dimension",
            "window",
        ]
    )[
        "slope_c_per_decade"
    ]
    .rank(
        ascending=False,
        method="min",
    )
)


window_slopes.to_parquet(
    ROBUSTNESS_DIR
    / "phase2_city_temporal_window_slopes.parquet",
    index=False,
)


# =============================================================================
# WINDOW RANK CORRELATIONS
# =============================================================================

rank_correlation_records = []


for dimension in (
    DIMENSION_CONFIG.keys()
):

    dimension_data = (
        window_slopes.loc[
            window_slopes[
                "dimension"
            ]
            ==
            dimension
        ]
    )


    rank_wide = (
        dimension_data
        .pivot(
            index="city_id",
            columns="window",
            values="warming_rank",
        )
    )


    for comparison_window in [
        "1995_2025",
        "2000_2025",
    ]:

        rho, p_value = (
            safe_spearman(
                rank_wide[
                    "1991_2025"
                ],
                rank_wide[
                    comparison_window
                ],
            )
        )


        rank_correlation_records.append(
            {
                "dimension":
                    dimension,

                "reference_window":
                    "1991_2025",

                "comparison_window":
                    comparison_window,

                "spearman_rho":
                    rho,

                "p_value":
                    p_value,
            }
        )


rank_correlations = pd.DataFrame(
    rank_correlation_records
)


rank_correlations.to_parquet(
    ROBUSTNESS_DIR
    / "phase2_window_rank_correlations.parquet",
    index=False,
)


print(
    "\nWINDOW RANK CORRELATIONS"
)

print(
    rank_correlations.to_string(
        index=False
    )
)


# =============================================================================
# TOP-20 OVERLAP ACROSS WINDOWS
# =============================================================================

top_overlap_records = []


for dimension in (
    DIMENSION_CONFIG.keys()
):

    reference_ids = set(
        window_slopes.loc[
            (
                window_slopes[
                    "dimension"
                ]
                ==
                dimension
            )
            &
            (
                window_slopes[
                    "window"
                ]
                ==
                "1991_2025"
            )
        ]
        .sort_values(
            "slope_c_per_decade",
            ascending=False,
        )
        .head(
            TOP_N
        )[
            "city_id"
        ]
    )


    for comparison_window in [
        "1995_2025",
        "2000_2025",
    ]:

        comparison_ids = set(
            window_slopes.loc[
                (
                    window_slopes[
                        "dimension"
                    ]
                    ==
                    dimension
                )
                &
                (
                    window_slopes[
                        "window"
                    ]
                    ==
                    comparison_window
                )
            ]
            .sort_values(
                "slope_c_per_decade",
                ascending=False,
            )
            .head(
                TOP_N
            )[
                "city_id"
            ]
        )


        overlap = (
            reference_ids
            &
            comparison_ids
        )


        top_overlap_records.append(
            {
                "dimension":
                    dimension,

                "reference_window":
                    "1991_2025",

                "comparison_window":
                    comparison_window,

                "top_n":
                    TOP_N,

                "overlap_count":
                    len(
                        overlap
                    ),

                "overlap_percent":
                    float(
                        100
                        *
                        len(
                            overlap
                        )
                        /
                        TOP_N
                    ),
            }
        )


top_overlap = pd.DataFrame(
    top_overlap_records
)


top_overlap.to_parquet(
    ROBUSTNESS_DIR
    / "phase2_top20_window_overlap.parquet",
    index=False,
)


print(
    "\nTOP-20 WINDOW OVERLAP"
)

print(
    top_overlap.to_string(
        index=False
    )
)


# =============================================================================
# STEP 55B
# LEAVE-ONE-YEAR-OUT ROBUSTNESS
# =============================================================================

banner(
    "STEP 55B — LEAVE-ONE-YEAR-OUT TREND ROBUSTNESS"
)


loo_records = []


for city_counter, (
    city_id,
    city_group,
) in enumerate(
    panel.groupby(
        "city_id"
    ),
    start=1,
):

    city_group = (
        city_group
        .sort_values(
            "year"
        )
    )


    publication_row = (
        publication_city.loc[
            publication_city[
                "city_id"
            ]
            ==
            city_id
        ]
        .iloc[
            0
        ]
    )


    for (
        dimension,
        config,
    ) in (
        DIMENSION_CONFIG.items()
    ):

        value_column = (
            config[
                "annual_column"
            ]
        )


        full_slope = (
            linear_slope_per_decade(
                city_group[
                    "year"
                ],
                city_group[
                    value_column
                ],
            )
        )


        slopes = []


        for omitted_year in (
            sorted(
                city_group[
                    "year"
                ]
                .unique()
            )
        ):

            subset = (
                city_group.loc[
                    city_group[
                        "year"
                    ]
                    !=
                    omitted_year
                ]
            )


            slope = (
                linear_slope_per_decade(
                    subset[
                        "year"
                    ],
                    subset[
                        value_column
                    ],
                )
            )


            slopes.append(
                slope
            )


        slopes = np.asarray(
            slopes,
            dtype=float,
        )


        finite_slopes = (
            slopes[
                np.isfinite(
                    slopes
                )
            ]
        )


        if len(
            finite_slopes
        ) == 0:

            raise RuntimeError(
                f"No valid LOO slopes for city {city_id}, "
                f"dimension {dimension}."
            )


        sign_agreement = (
            np.sign(
                finite_slopes
            )
            ==
            np.sign(
                full_slope
            )
        )


        loo_records.append(
            {
                "city_id":
                    city_id,

                "city_name":
                    publication_row[
                        "city_name"
                    ],

                "country":
                    publication_row[
                        "country"
                    ],

                "dimension":
                    dimension,

                "full_slope":
                    float(
                        full_slope
                    ),

                "loo_min_slope":
                    float(
                        finite_slopes.min()
                    ),

                "loo_max_slope":
                    float(
                        finite_slopes.max()
                    ),

                "loo_mean_slope":
                    float(
                        finite_slopes.mean()
                    ),

                "loo_sd_slope":
                    float(
                        finite_slopes.std(
                            ddof=1
                        )
                    ),

                "loo_sign_agreement_percent":
                    float(
                        100
                        *
                        sign_agreement.mean()
                    ),

                "loo_all_same_direction":
                    bool(
                        sign_agreement.all()
                    ),
            }
        )


    if (
        city_counter == 1
        or
        city_counter % 100 == 0
        or
        city_counter == EXPECTED_CITIES
    ):

        print(
            f"LOO PROGRESS: "
            f"{city_counter} / {EXPECTED_CITIES}"
        )


loo = pd.DataFrame(
    loo_records
)


loo.to_parquet(
    ROBUSTNESS_DIR
    / "phase2_leave_one_year_out_trend_robustness.parquet",
    index=False,
)


# =============================================================================
# STEP 55C
# ESTIMATOR + INFERENCE ROBUSTNESS
# =============================================================================

banner(
    "STEP 55C — ESTIMATOR + INFERENCE ROBUSTNESS"
)


trend_audit = (
    trends.copy()
)


trend_audit[
    "ols_positive"
] = (
    trend_audit[
        "slope_c_per_decade"
    ]
    >
    0
)


trend_audit[
    "theilsen_positive"
] = (
    trend_audit[
        "theil_sen_c_per_decade"
    ]
    >
    0
)


trend_audit[
    "mk_positive"
] = (
    trend_audit[
        "mk_tau"
    ]
    >
    0
)


trend_audit[
    "three_direction_agreement"
] = (
    (
        trend_audit[
            "ols_positive"
        ]
        ==
        trend_audit[
            "theilsen_positive"
        ]
    )
    &
    (
        trend_audit[
            "ols_positive"
        ]
        ==
        trend_audit[
            "mk_positive"
        ]
    )
)


trend_audit[
    "hac_fdr_significant_05"
] = (
    trend_audit[
        "hac_fdr_significant_05"
    ]
    .fillna(
        False
    )
    .astype(bool)
)


trend_audit[
    "publication_robust"
] = (
    trend_audit[
        "three_direction_agreement"
    ]
    &
    trend_audit[
        "hac_fdr_significant_05"
    ]
)


trend_audit.to_parquet(
    ROBUSTNESS_DIR
    / "phase2_estimator_inference_robustness.parquet",
    index=False,
)


# =============================================================================
# STEP 55D
# HOSTILE AUDIT OF SELECTED CITY EXAMPLES
# =============================================================================

banner(
    "STEP 55D — HOSTILE AUDIT OF SELECTED CITY EXAMPLES"
)


selected_audit_records = []


for city_id in (
    selected_ids
):

    publication_row = (
        publication_city.loc[
            publication_city[
                "city_id"
            ]
            ==
            city_id
        ]
        .iloc[
            0
        ]
    )


    for dimension in (
        DIMENSION_CONFIG.keys()
    ):

        trend_row = (
            trend_audit.loc[
                (
                    trend_audit[
                        "city_id"
                    ]
                    ==
                    city_id
                )
                &
                (
                    trend_audit[
                        "dimension"
                    ]
                    ==
                    dimension
                )
            ]
            .iloc[
                0
            ]
        )


        loo_row = (
            loo.loc[
                (
                    loo[
                        "city_id"
                    ]
                    ==
                    city_id
                )
                &
                (
                    loo[
                        "dimension"
                    ]
                    ==
                    dimension
                )
            ]
            .iloc[
                0
            ]
        )


        window_city = (
            window_slopes.loc[
                (
                    window_slopes[
                        "city_id"
                    ]
                    ==
                    city_id
                )
                &
                (
                    window_slopes[
                        "dimension"
                    ]
                    ==
                    dimension
                )
            ]
        )


        slope_1991_2025 = float(
            window_city.loc[
                window_city[
                    "window"
                ]
                ==
                "1991_2025",
                "slope_c_per_decade",
            ]
            .iloc[
                0
            ]
        )


        slope_1995_2025 = float(
            window_city.loc[
                window_city[
                    "window"
                ]
                ==
                "1995_2025",
                "slope_c_per_decade",
            ]
            .iloc[
                0
            ]
        )


        slope_2000_2025 = float(
            window_city.loc[
                window_city[
                    "window"
                ]
                ==
                "2000_2025",
                "slope_c_per_decade",
            ]
            .iloc[
                0
            ]
        )


        window_same_direction = bool(
            (
                np.sign(
                    slope_1991_2025
                )
                ==
                np.sign(
                    slope_1995_2025
                )
            )
            and
            (
                np.sign(
                    slope_1991_2025
                )
                ==
                np.sign(
                    slope_2000_2025
                )
            )
        )


        publication_safe = bool(
            trend_row[
                "three_direction_agreement"
            ]
            and
            loo_row[
                "loo_all_same_direction"
            ]
            and
            window_same_direction
        )


        headline_safe = bool(
            publication_safe
            and
            trend_row[
                "hac_fdr_significant_05"
            ]
        )


        selected_audit_records.append(
            {
                "city_id":
                    city_id,

                "city_name":
                    publication_row[
                        "city_name"
                    ],

                "country":
                    publication_row[
                        "country"
                    ],

                "case_type":
                    publication_row[
                        "case_type"
                    ],

                "dimension":
                    dimension,

                "step44_slope":
                    float(
                        trend_row[
                            "slope_c_per_decade"
                        ]
                    ),

                "theil_sen_slope":
                    float(
                        trend_row[
                            "theil_sen_c_per_decade"
                        ]
                    ),

                "mk_tau":
                    float(
                        trend_row[
                            "mk_tau"
                        ]
                    ),

                "hac_q_value":
                    float(
                        trend_row[
                            "hac_q_value"
                        ]
                    ),

                "hac_fdr_significant":
                    bool(
                        trend_row[
                            "hac_fdr_significant_05"
                        ]
                    ),

                "three_estimator_direction_agreement":
                    bool(
                        trend_row[
                            "three_direction_agreement"
                        ]
                    ),

                "slope_1991_2025":
                    slope_1991_2025,

                "slope_1995_2025":
                    slope_1995_2025,

                "slope_2000_2025":
                    slope_2000_2025,

                "window_same_direction":
                    window_same_direction,

                "loo_min_slope":
                    float(
                        loo_row[
                            "loo_min_slope"
                        ]
                    ),

                "loo_max_slope":
                    float(
                        loo_row[
                            "loo_max_slope"
                        ]
                    ),

                "loo_sign_agreement_percent":
                    float(
                        loo_row[
                            "loo_sign_agreement_percent"
                        ]
                    ),

                "loo_all_same_direction":
                    bool(
                        loo_row[
                            "loo_all_same_direction"
                        ]
                    ),

                "publication_safe":
                    publication_safe,

                "headline_safe":
                    headline_safe,
            }
        )


selected_audit = pd.DataFrame(
    selected_audit_records
)


selected_audit.to_parquet(
    ROBUSTNESS_DIR
    / "phase2_selected_city_hostile_robustness_audit.parquet",
    index=False,
)


# =============================================================================
# AGGREGATE SELECTED CITY AUDIT
# =============================================================================

city_audit_summary = (
    selected_audit
    .groupby(
        [
            "city_id",
            "city_name",
            "country",
            "case_type",
        ],
        as_index=False,
    )
    .agg(
        dimensions=(
            "dimension",
            "nunique",
        ),

        publication_safe_dimensions=(
            "publication_safe",
            "sum",
        ),

        headline_safe_dimensions=(
            "headline_safe",
            "sum",
        ),

        minimum_loo_sign_agreement=(
            "loo_sign_agreement_percent",
            "min",
        ),

        maximum_hac_q_value=(
            "hac_q_value",
            "max",
        ),
    )
)


city_audit_summary[
    "safe_all_three_dimensions"
] = (
    city_audit_summary[
        "publication_safe_dimensions"
    ]
    ==
    3
)


city_audit_summary[
    "headline_safe_all_three_dimensions"
] = (
    city_audit_summary[
        "headline_safe_dimensions"
    ]
    ==
    3
)


city_audit_summary.to_parquet(
    ROBUSTNESS_DIR
    / "phase2_selected_city_hostile_audit_summary.parquet",
    index=False,
)


print(
    city_audit_summary.to_string(
        index=False
    )
)


# =============================================================================
# STEP 55E
# SPATIAL CONCENTRATION OF TOP-20 EXTREMES
# =============================================================================

banner(
    "STEP 55E — SPATIAL CONCENTRATION OF EXTREME CITY RANKINGS"
)


spatial_records = []


for (
    dimension,
    config,
) in (
    DIMENSION_CONFIG.items()
):

    top = (
        publication_city
        .sort_values(
            config[
                "trend_column"
            ],
            ascending=False,
        )
        .head(
            TOP_N
        )
        .reset_index(
            drop=True
        )
    )


    pair_distances = []


    same_country_pairs = 0

    total_pairs = 0


    for i in range(
        len(top)
    ):

        for j in range(
            i + 1,
            len(top)
        ):

            distance = (
                haversine_km(
                    float(
                        top.loc[
                            i,
                            "scope_latitude",
                        ]
                    ),
                    float(
                        top.loc[
                            i,
                            "scope_longitude",
                        ]
                    ),
                    float(
                        top.loc[
                            j,
                            "scope_latitude",
                        ]
                    ),
                    float(
                        top.loc[
                            j,
                            "scope_longitude",
                        ]
                    ),
                )
            )


            pair_distances.append(
                distance
            )


            total_pairs += 1


            if (
                top.loc[
                    i,
                    "country",
                ]
                ==
                top.loc[
                    j,
                    "country",
                ]
            ):

                same_country_pairs += 1


    pair_distances = np.asarray(
        pair_distances,
        dtype=float,
    )


    spatial_records.append(
        {
            "dimension":
                dimension,

            "top_n":
                TOP_N,

            "unique_countries":
                int(
                    top[
                        "country"
                    ]
                    .nunique()
                ),

            "median_pair_distance_km":
                float(
                    np.median(
                        pair_distances
                    )
                ),

            "minimum_pair_distance_km":
                float(
                    np.min(
                        pair_distances
                    )
                ),

            "pairs_within_100km":
                int(
                    (
                        pair_distances
                        <=
                        NEARBY_DISTANCE_KM
                    )
                    .sum()
                ),

            "percent_pairs_within_100km":
                float(
                    100
                    *
                    (
                        pair_distances
                        <=
                        NEARBY_DISTANCE_KM
                    )
                    .mean()
                ),

            "same_country_pairs":
                int(
                    same_country_pairs
                ),

            "same_country_pair_percent":
                float(
                    100
                    *
                    same_country_pairs
                    /
                    total_pairs
                ),
        }
    )


spatial_audit = pd.DataFrame(
    spatial_records
)


spatial_audit.to_parquet(
    ROBUSTNESS_DIR
    / "phase2_top20_spatial_concentration_audit.parquet",
    index=False,
)


print(
    spatial_audit.to_string(
        index=False
    )
)


# =============================================================================
# FIGURE 55-1
# TEMPORAL WINDOW RANK ROBUSTNESS
# =============================================================================

figure, axis = plt.subplots(
    figsize=(
        10,
        6,
    )
)


positions = np.arange(
    len(
        rank_correlations
    )
)


axis.bar(
    positions,
    rank_correlations[
        "spearman_rho"
    ],
)


labels = [
    (
        f"{row.dimension}\n"
        f"{row.comparison_window.replace('_', '–')}"
    )

    for row in (
        rank_correlations.itertuples()
    )
]


axis.set_xticks(
    positions
)


axis.set_xticklabels(
    labels
)


axis.set_ylim(
    0,
    1.05,
)


axis.set_ylabel(
    "Spearman rank correlation"
)


axis.set_title(
    "Stability of city warming ranks under alternative trend windows"
)


axis.grid(
    axis="y",
    alpha=0.2,
)


figure.tight_layout()


save_figure(
    figure,
    "fig55_01_window_rank_robustness",
)


# =============================================================================
# FIGURE 55-2
# SELECTED CITY ROBUSTNESS
# =============================================================================

figure, axis = plt.subplots(
    figsize=(
        12,
        7,
    )
)


plot_audit = (
    city_audit_summary
    .sort_values(
        [
            "headline_safe_dimensions",
            "publication_safe_dimensions",
        ],
        ascending=False,
    )
)


positions = np.arange(
    len(
        plot_audit
    )
)


axis.bar(
    positions
    -
    0.18,
    plot_audit[
        "publication_safe_dimensions"
    ],
    width=0.36,
    label="Direction/window/LOO robust",
)


axis.bar(
    positions
    +
    0.18,
    plot_audit[
        "headline_safe_dimensions"
    ],
    width=0.36,
    label="Also HAC-FDR significant",
)


axis.set_xticks(
    positions
)


axis.set_xticklabels(
    plot_audit[
        "city_name"
    ],
    rotation=45,
    ha="right",
)


axis.set_ylim(
    0,
    3.3,
)


axis.set_ylabel(
    "Dimensions passing audit (0–3)"
)


axis.set_title(
    "Hostile robustness audit of selected city examples"
)


axis.legend(
    frameon=False
)


axis.grid(
    axis="y",
    alpha=0.2,
)


figure.tight_layout()


save_figure(
    figure,
    "fig55_02_selected_city_robustness",
)


# =============================================================================
# FINAL QA
# =============================================================================

banner(
    "FINAL STEP 54–55 QA"
)


qa_records = []


def add_qa(
    test,
    observed,
    expected,
    passed,
):

    qa_records.append(
        {
            "test":
                test,

            "observed":
                str(
                    observed
                ),

            "expected":
                str(
                    expected
                ),

            "pass":
                bool(
                    passed
                ),
        }
    )


add_qa(
    "publication_city_rows",
    len(
        publication_city
    ),
    EXPECTED_CITIES,
    (
        len(
            publication_city
        )
        ==
        EXPECTED_CITIES
    ),
)


expected_window_rows = (
    EXPECTED_CITIES
    *
    3
    *
    len(
        WINDOWS
    )
)


add_qa(
    "window_slope_rows",
    len(
        window_slopes
    ),
    expected_window_rows,
    (
        len(
            window_slopes
        )
        ==
        expected_window_rows
    ),
)


expected_loo_rows = (
    EXPECTED_CITIES
    *
    3
)


add_qa(
    "leave_one_year_out_rows",
    len(
        loo
    ),
    expected_loo_rows,
    (
        len(
            loo
        )
        ==
        expected_loo_rows
    ),
)


selected_dimensions_min = int(
    selected_audit
    .groupby(
        "city_id"
    )[
        "dimension"
    ]
    .nunique()
    .min()
)


add_qa(
    "selected_city_dimensions",
    selected_dimensions_min,
    3,
    (
        selected_dimensions_min
        ==
        3
    ),
)


add_qa(
    "rank_correlation_tests",
    len(
        rank_correlations
    ),
    6,
    (
        len(
            rank_correlations
        )
        ==
        6
    ),
)


add_qa(
    "top_overlap_tests",
    len(
        top_overlap
    ),
    6,
    (
        len(
            top_overlap
        )
        ==
        6
    ),
)


qa = pd.DataFrame(
    qa_records
)


qa_path = (
    VALIDATION_DIR
    / "phase2_step54_55_city_results_robustness_qa.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


print(
    qa.to_string(
        index=False
    )
)


if not qa[
    "pass"
].all():

    raise RuntimeError(
        "Step 54–55 QA failed."
    )


# =============================================================================
# PUBLICATION DEFENSE VERDICT
# =============================================================================

banner(
    "PUBLICATION-DEFENSE VERDICT"
)


minimum_rank_rho = float(
    rank_correlations[
        "spearman_rho"
    ]
    .min()
)


minimum_top20_overlap = float(
    top_overlap[
        "overlap_percent"
    ]
    .min()
)


selected_safe_all_three = int(
    city_audit_summary[
        "safe_all_three_dimensions"
    ]
    .sum()
)


selected_headline_safe_all_three = int(
    city_audit_summary[
        "headline_safe_all_three_dimensions"
    ]
    .sum()
)


loo_direction_by_dimension = (
    loo
    .groupby(
        "dimension"
    )[
        "loo_all_same_direction"
    ]
    .mean()
    *
    100
)


print(
    "MINIMUM WINDOW RANK CORRELATION:",
    round(
        minimum_rank_rho,
        4,
    )
)


print(
    "MINIMUM TOP-20 WINDOW OVERLAP:",
    round(
        minimum_top20_overlap,
        2,
    ),
    "%",
)


print(
    "SELECTED CITIES ROBUST IN ALL 3 DIMENSIONS:",
    selected_safe_all_three,
    "/",
    len(
        city_audit_summary
    ),
)


print(
    "SELECTED CITIES HEADLINE-SAFE IN ALL 3:",
    selected_headline_safe_all_three,
    "/",
    len(
        city_audit_summary
    ),
)


print(
    "\nLEAVE-ONE-YEAR-OUT SAME-DIRECTION PERCENT:"
)


for (
    dimension,
    percentage,
) in (
    loo_direction_by_dimension.items()
):

    print(
        dimension,
        ":",
        round(
            float(
                percentage
            ),
            2,
        ),
        "%",
    )


# =============================================================================
# SAFE CITY TABLES
# =============================================================================

publication_safe_cities = (
    city_audit_summary.loc[
        city_audit_summary[
            "safe_all_three_dimensions"
        ]
    ]
    .copy()
)


headline_safe_cities = (
    city_audit_summary.loc[
        city_audit_summary[
            "headline_safe_all_three_dimensions"
        ]
    ]
    .copy()
)


publication_safe_cities.to_parquet(
    TABLE_DIR
    / "phase2_publication_safe_city_examples.parquet",
    index=False,
)


headline_safe_cities.to_parquet(
    TABLE_DIR
    / "phase2_headline_safe_city_examples.parquet",
    index=False,
)


# =============================================================================
# MANIFEST
# =============================================================================

manifest = {

    "created_utc":
        utc_now(),

    "step":
        "54-55",

    "project":
        "ORBIDENSE Phase 2",

    "analysis":
        (
            "City-level publication results and "
            "hostile robustness audit"
        ),

    "period":
        "1991-2025",

    "cities":
        EXPECTED_CITIES,

    "selected_case_cities":
        int(
            len(
                city_audit_summary
            )
        ),

    "minimum_window_rank_correlation":
        minimum_rank_rho,

    "minimum_top20_overlap_percent":
        minimum_top20_overlap,

    "selected_publication_safe_all_three":
        selected_safe_all_three,

    "selected_headline_safe_all_three":
        selected_headline_safe_all_three,

    "leave_one_year_out_same_direction_percent":
        {
            str(
                dimension
            ):
                float(
                    percentage
                )

            for (
                dimension,
                percentage,
            ) in (
                loo_direction_by_dimension.items()
            )
        },

    "inputs": {

        "step44_trend_models":
            str(
                TREND_FILE
            ),

        "step42_multimetric_panel":
            str(
                MULTIMETRIC_FILE
            ),

        "step52_city_master":
            str(
                MASTER_52_FILE
            ),

        "step53_case_selection":
            str(
                CASES_53_FILE
            ),

    },

    "outputs": {

        "publication_city_table":
            str(
                publication_parquet
            ),

        "publication_safe_cities":
            str(
                TABLE_DIR
                / "phase2_publication_safe_city_examples.parquet"
            ),

        "headline_safe_cities":
            str(
                TABLE_DIR
                / "phase2_headline_safe_city_examples.parquet"
            ),

        "temporal_window_slopes":
            str(
                ROBUSTNESS_DIR
                / "phase2_city_temporal_window_slopes.parquet"
            ),

        "window_rank_correlations":
            str(
                ROBUSTNESS_DIR
                / "phase2_window_rank_correlations.parquet"
            ),

        "top20_window_overlap":
            str(
                ROBUSTNESS_DIR
                / "phase2_top20_window_overlap.parquet"
            ),

        "leave_one_year_out":
            str(
                ROBUSTNESS_DIR
                / "phase2_leave_one_year_out_trend_robustness.parquet"
            ),

        "selected_city_audit":
            str(
                ROBUSTNESS_DIR
                / "phase2_selected_city_hostile_robustness_audit.parquet"
            ),

        "spatial_concentration":
            str(
                ROBUSTNESS_DIR
                / "phase2_top20_spatial_concentration_audit.parquet"
            ),

        "qa":
            str(
                qa_path
            ),
    },
}


manifest_path = (
    METADATA_DIR
    / "phase2_step54_55_manifest.json"
)


save_json(
    manifest_path,
    manifest,
)


# =============================================================================
# FINAL OUTPUT INVENTORY
# =============================================================================

banner(
    "FINAL OUTPUT INVENTORY"
)


print(
    "\nPUBLICATION TABLES:"
)

print(
    TABLE_DIR
)


print(
    "\nFIGURES:"
)

print(
    FIGURE_DIR
)


print(
    "\nFIGURE SOURCES:"
)

print(
    SOURCE_DIR
)


print(
    "\nROBUSTNESS OUTPUTS:"
)

print(
    ROBUSTNESS_DIR
)


print(
    "\nQA:"
)

print(
    qa_path
)


print(
    "\nMANIFEST:"
)

print(
    manifest_path
)


banner(
    "STEP 54–55 — PASS\n"
    "CITY RESULTS AND HOSTILE ROBUSTNESS AUDIT COMPLETE."
)