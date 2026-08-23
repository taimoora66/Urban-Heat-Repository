# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 59B — FINAL PUBLICATION FIGURE 5
#
# CROSS-DIMENSIONAL DISAGREEMENT:
# EUROPE-WIDE PREVALENCE, CITY FREQUENCY, AND PERSISTENCE
#
# Scientific purpose
# ------------------
# This figure evaluates whether disagreement among three complementary
# thermal dimensions:
#
#   - UTCI P95
#   - T2M P95
#   - nighttime Tmean P95
#
# is:
#
#   1. changing systematically through time across Europe;
#   2. recurrent in particular cities;
#   3. persistent across consecutive summers;
#   4. concentrated in a subset of cities.
#
#
# Panels
# ------
# A. Annual Europe-wide prevalence of high disagreement.
# B. Number of high-disagreement summers experienced by each city.
# C. Longest consecutive high-disagreement episode experienced by each city.
# D. Relationship between disagreement frequency and persistence.
#
#
# Scientific interpretation
# -------------------------
# Panel A:
#     No statistically detectable Europe-wide temporal trend.
#
# Panel B:
#     Strong heterogeneity in how often cities enter high disagreement.
#
# Panel C:
#     Strong heterogeneity in how long disagreement persists.
#
# Panel D:
#     Descriptive relationship between recurrence and persistence.
#     Bubble size represents how many cities share each coordinate.
#     Colour does NOT encode an additional variable.
#
#
# IMPORTANT
# ---------
# No new inferential model is estimated.
# No disagreement thresholds are recalculated.
# No missing city-year classifications are reconstructed.
#
# Statistical values are kept in the caption and metadata rather than
# printed inside the plotting area.
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = (
    ROOT
    / "work"
    / "phase2_longterm"
)

ANALYSIS = (
    PHASE2
    / "analysis"
)

RELEASE = (
    PHASE2
    / "release"
)

DIVERGENCE_DIR = (
    ANALYSIS
    / "divergence"
)


# =============================================================================
# INPUTS
# =============================================================================

PERSISTENCE_FILE = (
    DIVERGENCE_DIR
    / "phase2_city_disagreement_persistence.parquet"
)

EUROPE_YEAR_FILE = (
    DIVERGENCE_DIR
    / "phase2_divergence_europe_year_summary.parquet"
)

EUROPE_TREND_FILE = (
    DIVERGENCE_DIR
    / "phase2_divergence_europe_trends.parquet"
)

CLAIM_REGISTRY_FILE = (
    RELEASE
    / "scientific_claim_freeze"
    / "phase2_final_scientific_claim_registry.parquet"
)


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT = (
    RELEASE
    / "publication_figures"
    / "rendered"
    / "figure05_persistent_disagreement"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35

OBSERVATION_COLOR = "tab:blue"

BASE_MARKER_SIZE = 18
MARKER_SCALE = 8


# =============================================================================
# HELPERS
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

    with path.open(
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


def save_figure(
    figure,
    stem,
):

    png_path = (
        OUTPUT
        / f"{stem}.png"
    )

    pdf_path = (
        OUTPUT
        / f"{stem}.pdf"
    )

    svg_path = (
        OUTPUT
        / f"{stem}.svg"
    )


    figure.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    figure.savefig(
        svg_path,
        bbox_inches="tight",
    )


    return {
        "png": str(png_path),
        "pdf": str(pdf_path),
        "svg": str(svg_path),
    }


def resolve_column(
    dataframe,
    candidates,
    required=True,
):

    exact_lookup = {
        str(column).lower():
            column
        for column in dataframe.columns
    }


    # Exact matching first.
    for candidate in candidates:

        key = candidate.lower()

        if key in exact_lookup:

            return exact_lookup[key]


    # Conservative token matching second.
    for candidate in candidates:

        tokens = (
            candidate
            .lower()
            .replace("-", "_")
            .split("_")
        )


        for column in dataframe.columns:

            normalized = (
                str(column)
                .lower()
                .replace("-", "_")
            )


            if all(
                token in normalized
                for token in tokens
                if token
            ):

                return column


    if required:

        raise RuntimeError(
            "Could not resolve required column.\n"
            f"Candidates: {candidates}\n\n"
            "Available columns:\n"
            +
            "\n".join(
                map(
                    str,
                    dataframe.columns,
                )
            )
        )


    return None


def clean_axes(axis):

    axis.spines[
        "top"
    ].set_visible(
        False
    )

    axis.spines[
        "right"
    ].set_visible(
        False
    )

    axis.grid(
        alpha=0.13,
        linewidth=0.75,
    )

    axis.tick_params(
        labelsize=9,
    )


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 59B — FINAL FIGURE 5"
)


# =============================================================================
# INPUT CHECK
# =============================================================================

for path in [
    PERSISTENCE_FILE,
    EUROPE_YEAR_FILE,
    EUROPE_TREND_FILE,
    CLAIM_REGISTRY_FILE,
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required source:\n{path}"
        )


# =============================================================================
# LOAD
# =============================================================================

persistence = pd.read_parquet(
    PERSISTENCE_FILE
)

europe_year = pd.read_parquet(
    EUROPE_YEAR_FILE
)

europe_trends = pd.read_parquet(
    EUROPE_TREND_FILE
)

claims = pd.read_parquet(
    CLAIM_REGISTRY_FILE
)


print(
    f"PERSISTENCE ROWS: {len(persistence):,}"
)

print(
    f"EUROPE YEAR ROWS: {len(europe_year):,}"
)

print(
    f"EUROPE TREND ROWS: {len(europe_trends):,}"
)


# =============================================================================
# CLAIM AUDIT
# =============================================================================

valid_claim_ids = set(
    claims[
        "claim_id"
    ]
    .astype(str)
)


for claim_id in [
    "C05",
    "C08",
]:

    if claim_id not in valid_claim_ids:

        raise RuntimeError(
            f"Required scientific claim missing: {claim_id}"
        )


# =============================================================================
# RESOLVE CITY-PERSISTENCE SCHEMA
# =============================================================================

banner(
    "RESOLVING CITY PERSISTENCE SCHEMA"
)


city_id_column = resolve_column(
    persistence,
    [
        "city_id",
    ],
)


city_name_column = resolve_column(
    persistence,
    [
        "city_name",
        "name",
    ],
    required=False,
)


country_column = resolve_column(
    persistence,
    [
        "country",
        "country_name",
    ],
    required=False,
)


region_column = resolve_column(
    persistence,
    [
        "un_m49_subregion",
        "subregion",
        "region",
    ],
    required=False,
)


high_years_column = resolve_column(
    persistence,
    [
        "high_disagreement_years",
        "high_disagreement_count",
        "n_high_disagreement_years",
        "years_high_disagreement",
    ],
)


longest_run_column = resolve_column(
    persistence,
    [
        "longest_high_disagreement_run",
        "maximum_high_disagreement_run",
        "max_high_disagreement_run",
        "longest_disagreement_run",
    ],
)


high_percent_column = resolve_column(
    persistence,
    [
        "high_disagreement_percent",
        "high_disagreement_share",
        "percent_high_disagreement",
    ],
    required=False,
)


print(
    "HIGH-DISAGREEMENT YEARS:",
    high_years_column
)

print(
    "LONGEST RUN:",
    longest_run_column
)


# =============================================================================
# BUILD CLEAN CITY SOURCE
# =============================================================================

source_columns = [
    city_id_column,
    high_years_column,
    longest_run_column,
]


for optional_column in [
    city_name_column,
    country_column,
    region_column,
    high_percent_column,
]:

    if optional_column is not None:

        source_columns.append(
            optional_column
        )


city_source = (
    persistence[
        source_columns
    ]
    .copy()
)


rename_map = {
    city_id_column:
        "city_id",

    high_years_column:
        "high_disagreement_years",

    longest_run_column:
        "longest_high_disagreement_run",
}


if city_name_column is not None:

    rename_map[
        city_name_column
    ] = "city_name"


if country_column is not None:

    rename_map[
        country_column
    ] = "country"


if region_column is not None:

    rename_map[
        region_column
    ] = "un_m49_subregion"


if high_percent_column is not None:

    rename_map[
        high_percent_column
    ] = "high_disagreement_percent"


city_source = (
    city_source
    .rename(
        columns=rename_map
    )
)


city_source[
    "city_id"
] = (
    city_source[
        "city_id"
    ]
    .astype(str)
)


city_source[
    "high_disagreement_years"
] = pd.to_numeric(
    city_source[
        "high_disagreement_years"
    ],
    errors="coerce",
)


city_source[
    "longest_high_disagreement_run"
] = pd.to_numeric(
    city_source[
        "longest_high_disagreement_run"
    ],
    errors="coerce",
)


if "high_disagreement_percent" not in city_source.columns:

    city_source[
        "high_disagreement_percent"
    ] = (
        100.0
        *
        city_source[
            "high_disagreement_years"
        ]
        /
        EXPECTED_YEARS
    )


# =============================================================================
# CITY QA
# =============================================================================

if (
    city_source[
        "city_id"
    ]
    .nunique()
    !=
    EXPECTED_CITIES
):

    raise RuntimeError(
        f"Expected {EXPECTED_CITIES} unique cities."
    )


if city_source[
    "high_disagreement_years"
].isna().any():

    raise RuntimeError(
        "Missing high-disagreement-year counts."
    )


if city_source[
    "longest_high_disagreement_run"
].isna().any():

    raise RuntimeError(
        "Missing longest-run values."
    )


valid_run_relation = bool(
    (
        city_source[
            "longest_high_disagreement_run"
        ]
        <=
        city_source[
            "high_disagreement_years"
        ]
    )
    .all()
)


if not valid_run_relation:

    raise RuntimeError(
        "Longest disagreement run exceeds total disagreement years "
        "for at least one city."
    )


city_source.to_parquet(
    OUTPUT
    / "figure05_city_persistence_source.parquet",
    index=False,
)


city_source.to_csv(
    OUTPUT
    / "figure05_city_persistence_source.csv",
    index=False,
)


# =============================================================================
# RESOLVE EUROPE-WIDE SERIES
# =============================================================================

banner(
    "RESOLVING EUROPE-WIDE DISAGREEMENT SERIES"
)


year_column = resolve_column(
    europe_year,
    [
        "year",
    ],
)


share_column = resolve_column(
    europe_year,
    [
        "high_disagreement_share",
        "high_disagreement_percent",
        "percent_high_disagreement",
    ],
)


europe_series = (
    europe_year[
        [
            year_column,
            share_column,
        ]
    ]
    .copy()
)


europe_series.columns = [
    "year",
    "high_disagreement_share",
]


europe_series[
    "year"
] = (
    europe_series[
        "year"
    ]
    .astype(int)
)


europe_series[
    "high_disagreement_share"
] = pd.to_numeric(
    europe_series[
        "high_disagreement_share"
    ],
    errors="coerce",
)


europe_series = (
    europe_series
    .sort_values(
        "year"
    )
    .reset_index(
        drop=True
    )
)


if (
    europe_series[
        "year"
    ]
    .nunique()
    !=
    EXPECTED_YEARS
):

    raise RuntimeError(
        f"Expected {EXPECTED_YEARS} annual observations."
    )


# =============================================================================
# RESOLVE EXISTING EUROPE-WIDE TREND
# =============================================================================

banner(
    "RESOLVING EUROPE-WIDE TREND RESULT"
)


label_column = resolve_column(
    europe_trends,
    [
        "label",
        "metric",
        "statistic",
    ],
)


slope_column = resolve_column(
    europe_trends,
    [
        "slope_units_per_decade",
        "slope_per_decade",
    ],
)


p_column = resolve_column(
    europe_trends,
    [
        "hac_p_value",
        "p_value",
    ],
)


fitted_start_column = resolve_column(
    europe_trends,
    [
        "fitted_start",
        "fitted_1991",
    ],
)


fitted_end_column = resolve_column(
    europe_trends,
    [
        "fitted_end",
        "fitted_2025",
    ],
)


trend_labels = (
    europe_trends[
        label_column
    ]
    .astype(str)
    .str.lower()
)


trend_match = (
    europe_trends.loc[
        trend_labels.str.contains(
            "high disagreement",
            regex=False,
        )
        &
        trend_labels.str.contains(
            "share",
            regex=False,
        )
    ]
)


if len(
    trend_match
) != 1:

    raise RuntimeError(
        "Could not uniquely identify the high-disagreement-share trend."
    )


trend_row = (
    trend_match
    .iloc[
        0
    ]
)


trend_slope = float(
    trend_row[
        slope_column
    ]
)


trend_p = float(
    trend_row[
        p_column
    ]
)


fitted_start = float(
    trend_row[
        fitted_start_column
    ]
)


fitted_end = float(
    trend_row[
        fitted_end_column
    ]
)


print(
    "TREND:",
    trend_slope,
    "percentage points per decade"
)

print(
    "HAC P:",
    trend_p
)


# =============================================================================
# DISPLAY-ONLY FITTED LINE
# =============================================================================

year_min = int(
    europe_series[
        "year"
    ]
    .min()
)


year_max = int(
    europe_series[
        "year"
    ]
    .max()
)


europe_series[
    "fitted_trend"
] = np.interp(
    europe_series[
        "year"
    ],
    [
        year_min,
        year_max,
    ],
    [
        fitted_start,
        fitted_end,
    ],
)


europe_series.to_parquet(
    OUTPUT
    / "figure05_europe_series_source.parquet",
    index=False,
)


europe_series.to_csv(
    OUTPUT
    / "figure05_europe_series_source.csv",
    index=False,
)


# =============================================================================
# SUMMARY STATISTICS
# =============================================================================

cities_ever_high = int(
    (
        city_source[
            "high_disagreement_years"
        ]
        >
        0
    )
    .sum()
)


cities_never_high = int(
    (
        city_source[
            "high_disagreement_years"
        ]
        ==
        0
    )
    .sum()
)


median_high_years = float(
    city_source[
        "high_disagreement_years"
    ]
    .median()
)


maximum_high_years = int(
    city_source[
        "high_disagreement_years"
    ]
    .max()
)


median_longest_run = float(
    city_source[
        "longest_high_disagreement_run"
    ]
    .median()
)


maximum_longest_run = int(
    city_source[
        "longest_high_disagreement_run"
    ]
    .max()
)


# =============================================================================
# BUILD PANEL D SOURCE
#
# Several cities may share identical:
#
#     total high-disagreement summers
#     longest consecutive run
#
# We therefore collapse identical coordinates and encode multiplicity
# using bubble size.
# =============================================================================

relationship = (
    city_source
    .groupby(
        [
            "high_disagreement_years",
            "longest_high_disagreement_run",
        ],
        as_index=False,
    )
    .size()
    .rename(
        columns={
            "size":
                "cities"
        }
    )
)


relationship[
    "marker_size"
] = (
    BASE_MARKER_SIZE
    +
    MARKER_SCALE
    *
    np.sqrt(
        relationship[
            "cities"
        ]
    )
)


relationship.to_parquet(
    OUTPUT
    / "figure05_frequency_persistence_source.parquet",
    index=False,
)


relationship.to_csv(
    OUTPUT
    / "figure05_frequency_persistence_source.csv",
    index=False,
)


# =============================================================================
# RENDER FIGURE
# =============================================================================

banner(
    "RENDERING FINAL FIGURE 5"
)


figure = plt.figure(
    figsize=(
        13.2,
        8.8,
    )
)


grid = figure.add_gridspec(
    nrows=2,
    ncols=2,
    hspace=0.43,
    wspace=0.30,
)


axis_a = figure.add_subplot(
    grid[
        0,
        0
    ]
)


axis_b = figure.add_subplot(
    grid[
        0,
        1
    ]
)


axis_c = figure.add_subplot(
    grid[
        1,
        0
    ]
)


axis_d = figure.add_subplot(
    grid[
        1,
        1
    ]
)


# =============================================================================
# PANEL A — EUROPE-WIDE PREVALENCE
# =============================================================================

axis_a.plot(
    europe_series[
        "year"
    ],
    europe_series[
        "high_disagreement_share"
    ],
    marker="o",
    markersize=3.2,
    linewidth=1.2,
    label="Annual share",
)


axis_a.plot(
    europe_series[
        "year"
    ],
    europe_series[
        "fitted_trend"
    ],
    linestyle="--",
    linewidth=1.8,
    label="Trend",
)


axis_a.set_xlabel(
    "Summer",
    fontsize=10,
)


axis_a.set_ylabel(
    "Cities in high disagreement (%)",
    fontsize=10,
)


axis_a.set_title(
    "A  Europe-wide prevalence",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


axis_a.legend(
    frameon=False,
    loc="upper right",
    fontsize=8.5,
)


clean_axes(
    axis_a
)


# =============================================================================
# PANEL B — FREQUENCY
# =============================================================================

high_year_values = (
    city_source[
        "high_disagreement_years"
    ]
    .astype(int)
)


bins_b = np.arange(
    -0.5,
    int(
        high_year_values.max()
    )
    +
    1.5,
    1,
)


axis_b.hist(
    high_year_values,
    bins=bins_b,
)


axis_b.set_xlabel(
    "Summers in high disagreement",
    fontsize=10,
    labelpad=7,
)


axis_b.set_ylabel(
    "Number of cities",
    fontsize=10,
)


axis_b.set_title(
    "B  Frequency",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


axis_b.xaxis.set_major_locator(
    MaxNLocator(
        integer=True,
        nbins=8,
    )
)


clean_axes(
    axis_b
)


# =============================================================================
# PANEL C — PERSISTENCE
# =============================================================================

run_values = (
    city_source[
        "longest_high_disagreement_run"
    ]
    .astype(int)
)


run_counts = (
    run_values
    .value_counts()
    .sort_index()
)


axis_c.bar(
    run_counts.index,
    run_counts.values,
    width=0.72,
)


axis_c.set_xlabel(
    "Longest consecutive run (summers)",
    fontsize=10,
    labelpad=7,
)


axis_c.set_ylabel(
    "Number of cities",
    fontsize=10,
)


axis_c.set_title(
    "C  Persistence",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


axis_c.xaxis.set_major_locator(
    MaxNLocator(
        integer=True,
        nbins=8,
    )
)


clean_axes(
    axis_c
)


# =============================================================================
# PANEL D — FREQUENCY × PERSISTENCE
# =============================================================================

axis_d.scatter(
    relationship[
        "high_disagreement_years"
    ],
    relationship[
        "longest_high_disagreement_run"
    ],
    s=relationship[
        "marker_size"
    ],
    color=OBSERVATION_COLOR,
    edgecolors=OBSERVATION_COLOR,
    linewidths=0.45,
    alpha=0.58,
)


axis_d.set_xlabel(
    "Summers in high disagreement",
    fontsize=10,
    labelpad=7,
)


axis_d.set_ylabel(
    "Longest consecutive run (summers)",
    fontsize=10,
)


axis_d.set_title(
    "D  Frequency–persistence relationship",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


axis_d.xaxis.set_major_locator(
    MaxNLocator(
        integer=True,
        nbins=8,
    )
)


axis_d.yaxis.set_major_locator(
    MaxNLocator(
        integer=True,
        nbins=8,
    )
)


clean_axes(
    axis_d
)


# =============================================================================
# PANEL D — CONSISTENT BLUE BUBBLE-SIZE LEGEND
#
# Colour does not encode any variable.
# All legend symbols therefore use the same observation colour.
# =============================================================================

legend_counts = [
    1,
    10,
    50,
]


legend_handles = []


for count in legend_counts:

    scatter_area = (
        BASE_MARKER_SIZE
        +
        MARKER_SCALE
        *
        np.sqrt(
            count
        )
    )

    # Line2D markersize is approximately a diameter in points,
    # whereas scatter "s" is area in points squared.
    marker_diameter = max(
        4.0,
        np.sqrt(
            scatter_area
        )
    )


    legend_handles.append(
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor=OBSERVATION_COLOR,
            markeredgecolor=OBSERVATION_COLOR,
            alpha=0.58,
            markersize=marker_diameter,
            label=(
                f"{count} city"
                if count == 1
                else
                f"{count} cities"
            ),
        )
    )


axis_d.legend(
    handles=legend_handles,
    title="Cities per point",
    loc="upper left",
    frameon=False,
    fontsize=7.5,
    title_fontsize=8,
    handletextpad=0.8,
    borderaxespad=0.4,
)


# =============================================================================
# GLOBAL LAYOUT
#
# Deliberately absent from publication graphic:
#
# - overall title
# - statistical prose
# - workflow labels
# - project name
# - methodological footer
# =============================================================================

figure.subplots_adjust(
    left=0.08,
    right=0.98,
    bottom=0.10,
    top=0.97,
)


figure_paths = save_figure(
    figure,
    "Figure_05_persistent_disagreement",
)


plt.close(
    figure
)


# =============================================================================
# CAPTION
# =============================================================================

caption = (
    "Cross-dimensional thermal disagreement across 1,100 European urban "
    "centres during 1991–2025. Panel A shows the annual percentage of cities "
    "classified as high disagreement and the fitted Europe-wide trend. "
    f"The estimated trend was {trend_slope:+.3f} percentage points per "
    f"decade (HAC p={trend_p:.3f}), providing no evidence of a systematic "
    "increase or decrease in Europe-wide high-disagreement prevalence. "
    "Panel B shows how frequently each city entered the high-disagreement "
    "class across the 35 summers. Panel C shows the longest consecutive "
    "high-disagreement episode experienced by each city. Panel D shows the "
    "descriptive relationship between recurrence and persistence. Bubble "
    "size represents the number of cities sharing each frequency-persistence "
    "combination; colour does not encode an additional variable. "
    f"{cities_ever_high:,} cities experienced high disagreement in at least "
    f"one summer, whereas {cities_never_high:,} never did."
)


caption_path = (
    OUTPUT
    / "Figure_05_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 59B QA"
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
            "test": str(test),
            "observed": str(observed),
            "expected": str(expected),
            "pass": bool(passed),
        }
    )


add_qa(
    "city_rows",
    len(
        city_source
    ),
    EXPECTED_CITIES,
    (
        len(
            city_source
        )
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "unique_cities",
    city_source[
        "city_id"
    ]
    .nunique(),
    EXPECTED_CITIES,
    (
        city_source[
            "city_id"
        ]
        .nunique()
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "year_rows",
    len(
        europe_series
    ),
    EXPECTED_YEARS,
    (
        len(
            europe_series
        )
        ==
        EXPECTED_YEARS
    ),
)


add_qa(
    "unique_years",
    europe_series[
        "year"
    ]
    .nunique(),
    EXPECTED_YEARS,
    (
        europe_series[
            "year"
        ]
        .nunique()
        ==
        EXPECTED_YEARS
    ),
)


add_qa(
    "trend_model_resolved",
    len(
        trend_match
    ),
    1,
    (
        len(
            trend_match
        )
        ==
        1
    ),
)


add_qa(
    "ever_plus_never_equals_total",
    (
        cities_ever_high
        +
        cities_never_high
    ),
    EXPECTED_CITIES,
    (
        cities_ever_high
        +
        cities_never_high
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "longest_run_not_greater_than_frequency",
    valid_run_relation,
    True,
    valid_run_relation,
)


for extension in [
    "png",
    "pdf",
    "svg",
]:

    path = Path(
        figure_paths[
            extension
        ]
    )


    add_qa(
        f"figure_{extension}_created",
        path.exists(),
        True,
        path.exists(),
    )


qa = pd.DataFrame(
    qa_records
)


qa[
    "test"
] = qa[
    "test"
].astype(str)


qa[
    "observed"
] = qa[
    "observed"
].astype(str)


qa[
    "expected"
] = qa[
    "expected"
].astype(str)


qa[
    "pass"
] = qa[
    "pass"
].astype(bool)


qa_path = (
    OUTPUT
    / "Figure_05_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTPUT
    / "Figure_05_QA.csv",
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
        "Figure 5 QA failed."
    )


# =============================================================================
# METADATA
# =============================================================================

metadata = {

    "created_utc":
        utc_now(),

    "figure":
        "Figure 5",

    "scientific_role":
        (
            "Temporal prevalence, recurrence and persistence of "
            "cross-dimensional thermal disagreement"
        ),

    "primary_claim":
        "C08",

    "secondary_claims": [
        "C04",
        "C05",
        "C14",
    ],

    "new_inferential_analysis":
        False,

    "trend": {
        "slope_percentage_points_per_decade":
            trend_slope,

        "hac_p_value":
            trend_p,

        "interpretation":
            (
                "No statistically detectable Europe-wide "
                "increase or decrease."
            ),
    },

    "city_summary": {
        "cities_ever_high_disagreement":
            cities_ever_high,

        "cities_never_high_disagreement":
            cities_never_high,

        "median_high_disagreement_summers":
            median_high_years,

        "maximum_high_disagreement_summers":
            maximum_high_years,

        "median_longest_run":
            median_longest_run,

        "maximum_longest_run":
            maximum_longest_run,
    },

    "panel_d_encoding": {
        "x":
            "high_disagreement_years",

        "y":
            "longest_high_disagreement_run",

        "bubble_size":
            "number of cities sharing each coordinate",

        "colour":
            "constant observation colour; no variable encoded",
    },

    "figure_policy": {
        "statistical_text_inside_panels":
            False,

        "global_title":
            False,

        "footer":
            False,

        "single_observation_colour":
            True,

        "bubble_size_legend":
            True,
    },

    "sources": {
        "city_persistence":
            str(
                PERSISTENCE_FILE
            ),

        "europe_year":
            str(
                EUROPE_YEAR_FILE
            ),

        "europe_trends":
            str(
                EUROPE_TREND_FILE
            ),
    },

    "outputs":
        figure_paths,

    "caption":
        str(
            caption_path
        ),

    "qa":
        str(
            qa_path
        ),
}


metadata_path = (
    OUTPUT
    / "Figure_05_metadata.json"
)


save_json(
    metadata_path,
    metadata,
)


# =============================================================================
# SUMMARY
# =============================================================================

banner(
    "FIGURE 5 SCIENTIFIC SUMMARY"
)


print(
    "EUROPE-WIDE HIGH-DISAGREEMENT TREND"
)

print(
    f"Slope: {trend_slope:+.4f} percentage points/decade"
)

print(
    f"HAC p: {trend_p:.4f}"
)

print(
    "Conclusion: no statistically detectable Europe-wide "
    "increase or decrease."
)


print(
    "\nCITY-LEVEL STRUCTURE"
)

print(
    "Ever high disagreement:",
    cities_ever_high,
    "/",
    EXPECTED_CITIES
)

print(
    "Never high disagreement:",
    cities_never_high,
    "/",
    EXPECTED_CITIES
)

print(
    "Median high-disagreement summers:",
    round(
        median_high_years,
        2,
    )
)

print(
    "Maximum high-disagreement summers:",
    maximum_high_years
)

print(
    "Median longest run:",
    round(
        median_longest_run,
        2,
    )
)

print(
    "Maximum longest run:",
    maximum_longest_run
)


banner(
    "OUTPUT INVENTORY"
)


print(
    "\nPNG:"
)

print(
    figure_paths[
        "png"
    ]
)


print(
    "\nPDF:"
)

print(
    figure_paths[
        "pdf"
    ]
)


print(
    "\nSVG:"
)

print(
    figure_paths[
        "svg"
    ]
)


print(
    "\nCAPTION:"
)

print(
    caption_path
)


print(
    "\nMETADATA:"
)

print(
    metadata_path
)


print(
    "\nQA:"
)

print(
    qa_path
)


banner(
    "STEP 59B — PASS\n"
    "FINAL PUBLICATION FIGURE 5 RENDERED."
)