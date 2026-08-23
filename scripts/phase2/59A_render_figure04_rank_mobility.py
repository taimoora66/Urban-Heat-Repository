# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 59A — FINAL PUBLICATION FIGURE 4
#
# LONGITUDINAL RANK MOBILITY
#
# Scientific role
# ---------------
# Figure 4 supports:
#
#   C06 — city heat classifications are not temporally invariant.
#   C07 — exact extreme-city rankings are sensitive to trend window.
#
# Figure panels
# -------------
# A. Distribution of city rank standard deviation.
# B. Distribution of city rank range.
# C. Longitudinal rank trajectories for an objectively selected
#    high-mobility city.
# D. Alternative-window rank correlation with top-20 overlap.
#
# IMPORTANT
# ---------
# No methodological/provenance text is rendered inside the publication figure.
# Such information is stored in metadata and the external caption.
#
# No new inferential model is estimated.
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone

import json

import numpy as np
import pandas as pd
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

ANALYSIS = (
    PHASE2
    / "analysis"
)

PROCESSED = (
    PHASE2
    / "processed"
)

RELEASE = (
    PHASE2
    / "release"
)

STEP5455 = (
    PHASE2
    / "visual_products"
    / "step54_55_city_results"
)


# =============================================================================
# FROZEN INPUTS
# =============================================================================

RANK_MOBILITY_FILE = (
    ANALYSIS
    / "rank_mobility"
    / "phase2_city_metric_rank_mobility.parquet"
)

ANNUAL_PANEL_FILE = (
    PROCESSED
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

WINDOW_RANK_FILE = (
    STEP5455
    / "robustness"
    / "phase2_window_rank_correlations.parquet"
)

TOP20_OVERLAP_FILE = (
    STEP5455
    / "robustness"
    / "phase2_top20_window_overlap.parquet"
)

CLAIM_REGISTRY_FILE = (
    RELEASE
    / "scientific_claim_freeze"
    / "phase2_final_scientific_claim_registry.parquet"
)

CAPTION_SOURCE_FILE = (
    RELEASE
    / "publication_figures"
    / "captions"
    / "Figure_4_caption.txt"
)


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT = (
    RELEASE
    / "publication_figures"
    / "rendered"
    / "figure04_rank_mobility"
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
EXPECTED_DIMENSIONS = 3
EXPECTED_RANK_ROWS = 3300

DIMENSIONS = [
    "UTCI",
    "T2M",
    "NIGHT",
]

DIMENSION_LABELS = {
    "UTCI": "UTCI",
    "T2M": "T2M",
    "NIGHT": "Night",
}

ANNUAL_METRIC_COLUMNS = {
    "UTCI": "utci_p95_c",
    "T2M": "t2m_p95_c",
    "NIGHT": "night_tmean_p95_c",
}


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


def find_column(
    dataframe,
    candidates,
    required=True,
):

    lower_lookup = {
        column.lower(): column
        for column in dataframe.columns
    }


    for candidate in candidates:

        if candidate.lower() in lower_lookup:

            return lower_lookup[
                candidate.lower()
            ]


    for candidate in candidates:

        tokens = (
            candidate
            .lower()
            .replace("-", "_")
            .split("_")
        )


        for column in dataframe.columns:

            normalized = (
                column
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
            f"Candidates: {candidates}\n"
            f"Available columns:\n"
            +
            "\n".join(
                dataframe.columns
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
        alpha=0.18
    )


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 59A — FINAL FIGURE 4: RANK MOBILITY"
)


# =============================================================================
# INPUT CHECK
# =============================================================================

required_files = [
    RANK_MOBILITY_FILE,
    ANNUAL_PANEL_FILE,
    WINDOW_RANK_FILE,
    TOP20_OVERLAP_FILE,
    CLAIM_REGISTRY_FILE,
]


for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing frozen input:\n{path}"
        )


# =============================================================================
# LOAD
# =============================================================================

rank_mobility = pd.read_parquet(
    RANK_MOBILITY_FILE
)

annual_panel = pd.read_parquet(
    ANNUAL_PANEL_FILE
)

window_rank = pd.read_parquet(
    WINDOW_RANK_FILE
)

top20_overlap = pd.read_parquet(
    TOP20_OVERLAP_FILE
)

claims = pd.read_parquet(
    CLAIM_REGISTRY_FILE
)


print(
    f"RANK-MOBILITY ROWS: {len(rank_mobility):,}"
)

print(
    f"ANNUAL PANEL ROWS: {len(annual_panel):,}"
)

print(
    f"WINDOW TESTS: {len(window_rank):,}"
)

print(
    f"TOP-20 OVERLAP TESTS: {len(top20_overlap):,}"
)


# =============================================================================
# CLAIM QA
# =============================================================================

valid_claims = set(
    claims[
        "claim_id"
    ]
    .astype(str)
)


for claim_id in [
    "C06",
    "C07",
]:

    if claim_id not in valid_claims:

        raise RuntimeError(
            f"Required frozen claim missing: {claim_id}"
        )


# =============================================================================
# NORMALIZE IDENTIFIERS
# =============================================================================

for dataframe in [
    rank_mobility,
    annual_panel,
]:

    dataframe[
        "city_id"
    ] = (
        dataframe[
            "city_id"
        ]
        .astype(str)
    )


annual_panel[
    "year"
] = (
    annual_panel[
        "year"
    ]
    .astype(int)
)


# =============================================================================
# RESOLVE STEP-46 SCHEMA
# =============================================================================

banner(
    "RESOLVING RANK-MOBILITY SCHEMA"
)


dimension_column = find_column(
    rank_mobility,
    [
        "dimension",
        "metric_dimension",
        "heat_dimension",
    ],
)


rank_sd_column = find_column(
    rank_mobility,
    [
        "rank_sd",
        "rank_standard_deviation",
        "rank_std",
        "sd_rank",
        "rank_position_sd",
    ],
)


rank_range_column = find_column(
    rank_mobility,
    [
        "rank_range",
        "rank_position_range",
        "max_min_rank_range",
        "rank_max_minus_min",
    ],
)


city_name_column = find_column(
    rank_mobility,
    [
        "city_name",
        "name",
    ],
    required=False,
)


country_column = find_column(
    rank_mobility,
    [
        "country",
        "country_name",
    ],
    required=False,
)


print(
    "DIMENSION COLUMN:",
    dimension_column
)

print(
    "RANK SD COLUMN:",
    rank_sd_column
)

print(
    "RANK RANGE COLUMN:",
    rank_range_column
)


# =============================================================================
# NORMALIZE DIMENSION LABELS
# =============================================================================

rank_mobility[
    "dimension_normalized"
] = (
    rank_mobility[
        dimension_column
    ]
    .astype(str)
    .str.upper()
    .str.strip()
)


rank_mobility[
    "dimension_normalized"
] = (
    rank_mobility[
        "dimension_normalized"
    ]
    .replace(
        {
            "NIGHTTIME": "NIGHT",
            "NIGHT_HEAT": "NIGHT",
            "NIGHT HEAT": "NIGHT",
            "UTCI P95": "UTCI",
            "T2M P95": "T2M",
        }
    )
)


dimension_inventory = sorted(
    rank_mobility[
        "dimension_normalized"
    ]
    .dropna()
    .unique()
)


print(
    "DIMENSIONS:",
    dimension_inventory
)


for dimension in DIMENSIONS:

    if dimension not in dimension_inventory:

        raise RuntimeError(
            f"Missing expected dimension: {dimension}"
        )


# =============================================================================
# BUILD CLEAN RANK SOURCE TABLE
# =============================================================================

rank_source_columns = [
    "city_id",
    "dimension_normalized",
    rank_sd_column,
    rank_range_column,
]


if city_name_column is not None:

    rank_source_columns.append(
        city_name_column
    )


if country_column is not None:

    rank_source_columns.append(
        country_column
    )


rank_source = (
    rank_mobility[
        rank_source_columns
    ]
    .copy()
)


rename_map = {
    rank_sd_column: "rank_sd",
    rank_range_column: "rank_range",
}


if city_name_column is not None:

    rename_map[
        city_name_column
    ] = "city_name"


if country_column is not None:

    rename_map[
        country_column
    ] = "country"


rank_source = (
    rank_source
    .rename(
        columns=rename_map
    )
)


rank_source.to_parquet(
    OUTPUT
    / "figure04_rank_mobility_source.parquet",
    index=False,
)


rank_source.to_csv(
    OUTPUT
    / "figure04_rank_mobility_source.csv",
    index=False,
)


# =============================================================================
# RECONSTRUCT ANNUAL RANKS
# =============================================================================

banner(
    "RECONSTRUCTING ANNUAL CITY RANKS"
)


required_panel_columns = [
    "city_id",
    "city_name",
    "country",
    "year",
    "utci_p95_c",
    "t2m_p95_c",
    "night_tmean_p95_c",
]


missing_panel_columns = [
    column
    for column in required_panel_columns
    if column not in annual_panel.columns
]


if missing_panel_columns:

    raise RuntimeError(
        "Annual panel missing required columns:\n"
        +
        "\n".join(
            missing_panel_columns
        )
    )


annual_rank_frames = []


for year, year_data in (
    annual_panel
    .groupby(
        "year"
    )
):

    year_data = (
        year_data
        .copy()
    )


    if (
        year_data[
            "city_id"
        ]
        .nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{year}: city count mismatch."
        )


    for (
        dimension,
        metric_column,
    ) in (
        ANNUAL_METRIC_COLUMNS.items()
    ):

        values = pd.to_numeric(
            year_data[
                metric_column
            ],
            errors="coerce",
        )


        ranks = (
            values
            .rank(
                ascending=False,
                method="average",
            )
        )


        temporary = pd.DataFrame(
            {
                "city_id":
                    year_data[
                        "city_id"
                    ]
                    .values,

                "city_name":
                    year_data[
                        "city_name"
                    ]
                    .values,

                "country":
                    year_data[
                        "country"
                    ]
                    .values,

                "year":
                    int(
                        year
                    ),

                "dimension":
                    dimension,

                "thermal_value":
                    values.values,

                "annual_rank":
                    ranks.values,
            }
        )


        annual_rank_frames.append(
            temporary
        )


annual_ranks = pd.concat(
    annual_rank_frames,
    ignore_index=True,
)


expected_annual_rank_rows = (
    EXPECTED_CITIES
    *
    EXPECTED_YEARS
    *
    EXPECTED_DIMENSIONS
)


if (
    len(
        annual_ranks
    )
    !=
    expected_annual_rank_rows
):

    raise RuntimeError(
        "Annual rank row count mismatch."
    )


annual_ranks.to_parquet(
    OUTPUT
    / "figure04_annual_rank_trajectories_source.parquet",
    index=False,
)


# =============================================================================
# SELECT OBJECTIVE HIGH-MOBILITY CITY
# =============================================================================

banner(
    "SELECTING OBJECTIVE HIGH-MOBILITY EXEMPLAR"
)


city_mobility = (
    rank_source
    .groupby(
        "city_id",
        as_index=False,
    )
    .agg(
        mean_rank_sd=(
            "rank_sd",
            "mean",
        ),

        mean_rank_range=(
            "rank_range",
            "mean",
        ),
    )
)


selected_city_id = str(
    city_mobility
    .sort_values(
        [
            "mean_rank_sd",
            "mean_rank_range",
        ],
        ascending=False,
    )
    .iloc[
        0
    ][
        "city_id"
    ]
)


identity = (
    annual_panel.loc[
        annual_panel[
            "city_id"
        ]
        ==
        selected_city_id,
        [
            "city_name",
            "country",
        ],
    ]
    .drop_duplicates()
    .iloc[
        0
    ]
)


selected_city_name = str(
    identity[
        "city_name"
    ]
)


selected_country = str(
    identity[
        "country"
    ]
)


print(
    "SELECTED CITY:",
    selected_city_name,
    "|",
    selected_country
)


selected_trajectory = (
    annual_ranks.loc[
        annual_ranks[
            "city_id"
        ]
        ==
        selected_city_id
    ]
    .copy()
)


selected_trajectory.to_parquet(
    OUTPUT
    / "figure04_exemplar_city_rank_trajectory.parquet",
    index=False,
)


# =============================================================================
# NORMALIZE ROBUSTNESS TABLES
# =============================================================================

window_rank[
    "dimension"
] = (
    window_rank[
        "dimension"
    ]
    .astype(str)
    .str.upper()
)


top20_overlap[
    "dimension"
] = (
    top20_overlap[
        "dimension"
    ]
    .astype(str)
    .str.upper()
)


window_rank.to_parquet(
    OUTPUT
    / "figure04_window_rank_robustness_source.parquet",
    index=False,
)


top20_overlap.to_parquet(
    OUTPUT
    / "figure04_top20_overlap_source.parquet",
    index=False,
)


# =============================================================================
# BUILD PANEL D SOURCE
# =============================================================================

comparison_windows = sorted(
    window_rank[
        "comparison_window"
    ]
    .astype(str)
    .unique()
)


panel_d_records = []


for dimension in DIMENSIONS:

    for comparison_window in (
        comparison_windows
    ):

        rank_match = (
            window_rank.loc[
                (
                    window_rank[
                        "dimension"
                    ]
                    ==
                    dimension
                )
                &
                (
                    window_rank[
                        "comparison_window"
                    ]
                    .astype(str)
                    ==
                    comparison_window
                )
            ]
        )


        overlap_match = (
            top20_overlap.loc[
                (
                    top20_overlap[
                        "dimension"
                    ]
                    ==
                    dimension
                )
                &
                (
                    top20_overlap[
                        "comparison_window"
                    ]
                    .astype(str)
                    ==
                    comparison_window
                )
            ]
        )


        if (
            len(
                rank_match
            )
            ==
            1
            and
            len(
                overlap_match
            )
            ==
            1
        ):

            panel_d_records.append(
                {
                    "dimension":
                        dimension,

                    "window":
                        comparison_window,

                    "rank_rho":
                        float(
                            rank_match[
                                "spearman_rho"
                            ]
                            .iloc[
                                0
                            ]
                        ),

                    "top20_overlap":
                        float(
                            overlap_match[
                                "overlap_percent"
                            ]
                            .iloc[
                                0
                            ]
                        ),
                }
            )


panel_d = pd.DataFrame(
    panel_d_records
)


panel_d.to_parquet(
    OUTPUT
    / "figure04_panel_d_source.parquet",
    index=False,
)


panel_d.to_csv(
    OUTPUT
    / "figure04_panel_d_source.csv",
    index=False,
)


# =============================================================================
# RENDER CLEAN JOURNAL FIGURE
# =============================================================================

banner(
    "RENDERING CLEAN JOURNAL FIGURE"
)


figure = plt.figure(
    figsize=(
        13.5,
        9.2,
    )
)


grid = figure.add_gridspec(
    nrows=2,
    ncols=2,
    hspace=0.36,
    wspace=0.27,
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
# PANEL A — RANK VARIABILITY
# =============================================================================

panel_a_data = [
    rank_source.loc[
        rank_source[
            "dimension_normalized"
        ]
        ==
        dimension,
        "rank_sd",
    ]
    .dropna()
    .values

    for dimension in DIMENSIONS
]


axis_a.boxplot(
    panel_a_data,
    tick_labels=[
        DIMENSION_LABELS[
            dimension
        ]
        for dimension in DIMENSIONS
    ],
    showfliers=False,
    widths=0.48,
)


axis_a.set_ylabel(
    "Rank standard deviation"
)


axis_a.set_title(
    "A  Rank variability",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


clean_axes(
    axis_a
)


# =============================================================================
# PANEL B — RANK RANGE
# =============================================================================

panel_b_data = [
    rank_source.loc[
        rank_source[
            "dimension_normalized"
        ]
        ==
        dimension,
        "rank_range",
    ]
    .dropna()
    .values

    for dimension in DIMENSIONS
]


axis_b.boxplot(
    panel_b_data,
    tick_labels=[
        DIMENSION_LABELS[
            dimension
        ]
        for dimension in DIMENSIONS
    ],
    showfliers=False,
    widths=0.48,
)


axis_b.set_ylabel(
    "Rank range"
)


axis_b.set_title(
    "B  Rank range across summers",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


clean_axes(
    axis_b
)


# =============================================================================
# PANEL C — EXAMPLE LONGITUDINAL RANKS
# =============================================================================

for dimension in DIMENSIONS:

    temporary = (
        selected_trajectory.loc[
            selected_trajectory[
                "dimension"
            ]
            ==
            dimension
        ]
        .sort_values(
            "year"
        )
    )


    axis_c.plot(
        temporary[
            "year"
        ],
        temporary[
            "annual_rank"
        ],
        marker="o",
        markersize=2.7,
        linewidth=1.35,
        label=DIMENSION_LABELS[
            dimension
        ],
    )


axis_c.invert_yaxis()


axis_c.set_xlabel(
    "Summer"
)


axis_c.set_ylabel(
    "European rank\n(1 = highest)"
)


axis_c.set_title(
    (
        "C  Example rank trajectories\n"
        f"{selected_city_name}, {selected_country}"
    ),
    loc="left",
    fontweight="bold",
    fontsize=12,
)


axis_c.legend(
    frameon=False,
    ncol=3,
    loc="upper center",
)


clean_axes(
    axis_c
)


# =============================================================================
# PANEL D — ALTERNATIVE-WINDOW STABILITY
# =============================================================================

positions = np.arange(
    len(
        panel_d
    )
)


axis_d.bar(
    positions,
    panel_d[
        "rank_rho"
    ],
    width=0.58,
)


x_labels = []


for row in (
    panel_d.itertuples()
):

    dimension_label = (
        DIMENSION_LABELS[
            row.dimension
        ]
    )


    window_label = (
        row.window
        .replace(
            "_",
            "–"
        )
    )


    x_labels.append(
        f"{dimension_label}\n{window_label}"
    )


axis_d.set_xticks(
    positions
)


axis_d.set_xticklabels(
    x_labels,
    fontsize=8,
)


axis_d.set_ylim(
    0,
    1.0,
)


axis_d.set_ylabel(
    "Spearman rank correlation"
)


axis_d.set_title(
    "D  Alternative-window stability",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


clean_axes(
    axis_d
)


for (
    position,
    row,
) in enumerate(
    panel_d.itertuples()
):

    axis_d.text(
        position,
        row.rank_rho
        +
        0.025,
        f"{row.top20_overlap:.0f}%",
        ha="center",
        va="bottom",
        fontsize=8,
    )


axis_d.text(
    0.98,
    0.03,
    "% = top-20 overlap",
    transform=axis_d.transAxes,
    ha="right",
    va="bottom",
    fontsize=7.5,
)


# =============================================================================
# CLEAN GLOBAL LAYOUT
#
# Deliberately NO:
#
# - figure-level title
# - methodological footer
# - project name
# - internal step numbers
# - "frozen" terminology
#
# =============================================================================

figure.subplots_adjust(
    left=0.08,
    right=0.98,
    bottom=0.08,
    top=0.97,
)


figure_paths = save_figure(
    figure,
    "Figure_04_rank_mobility",
)


plt.close(
    figure
)


# =============================================================================
# EXTERNAL CAPTION
# =============================================================================

if CAPTION_SOURCE_FILE.exists():

    base_caption = (
        CAPTION_SOURCE_FILE
        .read_text(
            encoding="utf-8"
        )
        .strip()
    )

else:

    base_caption = (
        "Longitudinal mobility of European city heat classifications."
    )


caption = (
    base_caption
    +
    "\n\n"
    +
    (
        "Panel A shows the distribution of city-level rank standard "
        "deviation across 35 summers, while Panel B shows each city's "
        "maximum-minus-minimum rank range. Panel C illustrates annual "
        f"rank trajectories for {selected_city_name}, {selected_country}, "
        "selected objectively as the city with the highest mean rank "
        "standard deviation across the three thermal dimensions. "
        "Panel D compares city trend rankings estimated over alternative "
        "start years with the 1991–2025 ranking; percentages indicate "
        "overlap in top-20 membership. Rank 1 denotes the highest annual "
        "thermal value among the 1,100 urban centres."
    )
)


caption_path = (
    OUTPUT
    / "Figure_04_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 59A QA"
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
    "rank_source_rows",
    len(
        rank_source
    ),
    EXPECTED_RANK_ROWS,
    (
        len(
            rank_source
        )
        ==
        EXPECTED_RANK_ROWS
    ),
)


add_qa(
    "rank_source_cities",
    rank_source[
        "city_id"
    ]
    .nunique(),
    EXPECTED_CITIES,
    (
        rank_source[
            "city_id"
        ]
        .nunique()
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "rank_source_dimensions",
    rank_source[
        "dimension_normalized"
    ]
    .nunique(),
    EXPECTED_DIMENSIONS,
    (
        rank_source[
            "dimension_normalized"
        ]
        .nunique()
        ==
        EXPECTED_DIMENSIONS
    ),
)


add_qa(
    "annual_rank_rows",
    len(
        annual_ranks
    ),
    expected_annual_rank_rows,
    (
        len(
            annual_ranks
        )
        ==
        expected_annual_rank_rows
    ),
)


add_qa(
    "annual_rank_years",
    annual_ranks[
        "year"
    ]
    .nunique(),
    EXPECTED_YEARS,
    (
        annual_ranks[
            "year"
        ]
        .nunique()
        ==
        EXPECTED_YEARS
    ),
)


add_qa(
    "window_rank_tests",
    len(
        window_rank
    ),
    6,
    (
        len(
            window_rank
        )
        ==
        6
    ),
)


add_qa(
    "top20_overlap_tests",
    len(
        top20_overlap
    ),
    6,
    (
        len(
            top20_overlap
        )
        ==
        6
    ),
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
    / "Figure_04_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTPUT
    / "Figure_04_QA.csv",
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
        "Figure 4 QA failed."
    )


# =============================================================================
# METADATA
# =============================================================================

metadata = {

    "created_utc":
        utc_now(),

    "step":
        "59A",

    "figure":
        "Figure 4",

    "scientific_role":
        "Longitudinal rank mobility and temporal-window sensitivity",

    "primary_claim":
        "C06",

    "secondary_claims": [
        "C07",
        "C14",
    ],

    "new_inferential_analysis":
        False,

    "rendering_policy": {
        "figure_level_title":
            False,

        "methodological_footer":
            False,

        "internal_project_labels":
            False,

        "mean_annotations_inside_boxplots":
            False,

        "median_annotations_inside_boxplots":
            False,

        "top20_overlap_annotations":
            True,
    },

    "annual_rank_definition":
        (
            "Annual descending rank among 1,100 cities for each thermal "
            "dimension. Rank 1 represents the highest annual value."
        ),

    "selected_exemplar": {
        "city_id":
            selected_city_id,

        "city_name":
            selected_city_name,

        "country":
            selected_country,

        "selection_rule":
            (
                "Highest mean Step-46 rank standard deviation across UTCI, "
                "T2M and Night; mean rank range used as secondary sort."
            ),
    },

    "sources": {
        "rank_mobility":
            str(
                RANK_MOBILITY_FILE
            ),

        "annual_panel":
            str(
                ANNUAL_PANEL_FILE
            ),

        "window_rank":
            str(
                WINDOW_RANK_FILE
            ),

        "top20_overlap":
            str(
                TOP20_OVERLAP_FILE
            ),
    },

    "figure_outputs":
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
    / "Figure_04_metadata.json"
)


save_json(
    metadata_path,
    metadata,
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

banner(
    "FIGURE 4 SCIENTIFIC SUMMARY"
)


for dimension in DIMENSIONS:

    subset = (
        rank_source.loc[
            rank_source[
                "dimension_normalized"
            ]
            ==
            dimension
        ]
    )


    print(
        (
            f"{DIMENSION_LABELS[dimension]} | "
            f"mean rank SD = "
            f"{subset['rank_sd'].mean():.2f} | "
            f"median rank range = "
            f"{subset['rank_range'].median():.0f}"
        )
    )


print(
    "\nOBJECTIVE EXEMPLAR:"
)

print(
    selected_city_name,
    "|",
    selected_country
)


print(
    "\nWINDOW ROBUSTNESS:"
)

print(
    panel_d.to_string(
        index=False
    )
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
    "STEP 59A — PASS\n"
    "CLEAN PUBLICATION FIGURE 4 RENDERED."
)