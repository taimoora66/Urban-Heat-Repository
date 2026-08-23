# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 61 — FINAL PUBLICATION FIGURE 1
#
# STUDY DESIGN AND SPATIAL COVERAGE
#
# Publication design
# ------------------
# A. Spatial coverage of 1,100 European urban centres
# B. Study scope: cities × summers × thermal dimensions
# C. Analytical workflow
#
# Design principles
# -----------------
# - compact journal typography
# - no oversized text
# - no internal workflow terminology
# - no statistical results
# - no long explanatory sentences inside panels
# - no clipped boxes
# - map points remain the scientific data layer
# - country boundaries are contextual only
#
# No new scientific analysis is performed.
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import (
    FancyBboxPatch,
    FancyArrowPatch,
)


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


# =============================================================================
# INPUT
# =============================================================================

CITY_TRENDS_FILE = (
    ANALYSIS
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT = (
    RELEASE
    / "publication_figures"
    / "rendered"
    / "figure01_study_design"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# STUDY CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100

START_YEAR = 1991
END_YEAR = 2025

EXPECTED_YEARS = (
    END_YEAR
    -
    START_YEAR
    +
    1
)


# =============================================================================
# TYPOGRAPHIC SYSTEM
#
# Intentionally restrained and close to standard journal figures.
# =============================================================================

FONT_FAMILY = "DejaVu Sans"

PANEL_TITLE_SIZE = 11.0
AXIS_LABEL_SIZE = 9.0
TICK_SIZE = 8.0
LEGEND_SIZE = 7.8

BOX_MAIN_SIZE = 10.5
BOX_SUB_SIZE = 7.8

SMALL_TEXT_SIZE = 7.7


plt.rcParams.update(
    {
        "font.family":
            FONT_FAMILY,

        "font.size":
            9,

        "axes.titlesize":
            PANEL_TITLE_SIZE,

        "axes.labelsize":
            AXIS_LABEL_SIZE,

        "xtick.labelsize":
            TICK_SIZE,

        "ytick.labelsize":
            TICK_SIZE,

        "legend.fontsize":
            LEGEND_SIZE,

        "axes.linewidth":
            0.8,

        "xtick.major.width":
            0.7,

        "ytick.major.width":
            0.7,

        "savefig.facecolor":
            "white",

        "figure.facecolor":
            "white",
    }
)


# =============================================================================
# SUBREGION DISPLAY ORDER
# =============================================================================

REGION_ORDER = [
    "Northern Europe",
    "Western Europe",
    "Eastern Europe",
    "Southern Europe",
    "Study exception",
]


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 116
    )

    print(text)

    print(
        "=" * 116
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
        facecolor="white",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    figure.savefig(
        svg_path,
        bbox_inches="tight",
        facecolor="white",
    )


    return {
        "png":
            str(
                png_path
            ),

        "pdf":
            str(
                pdf_path
            ),

        "svg":
            str(
                svg_path
            ),
    }


def clean_map_axis(
    axis,
):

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

    axis.spines[
        "left"
    ].set_linewidth(
        0.8
    )

    axis.spines[
        "bottom"
    ].set_linewidth(
        0.8
    )

    axis.grid(
        color="0.90",
        linewidth=0.55,
        zorder=0,
    )

    axis.tick_params(
        labelsize=TICK_SIZE,
    )


def add_card(
    axis,
    x,
    y,
    width,
    height,
    main_text,
    secondary_text,
    main_size=BOX_MAIN_SIZE,
):

    card = FancyBboxPatch(
        (
            x,
            y,
        ),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=0.85,
        edgecolor="0.35",
        facecolor="white",
    )


    axis.add_patch(
        card
    )


    axis.text(
        x
        +
        width
        /
        2,
        y
        +
        height
        *
        0.62,
        main_text,
        ha="center",
        va="center",
        fontsize=main_size,
        fontweight="bold",
    )


    axis.text(
        x
        +
        width
        /
        2,
        y
        +
        height
        *
        0.30,
        secondary_text,
        ha="center",
        va="center",
        fontsize=BOX_SUB_SIZE,
    )


def add_workflow_box(
    axis,
    x,
    y,
    width,
    height,
    main_text,
    secondary_text=None,
):

    patch = FancyBboxPatch(
        (
            x,
            y,
        ),
        width,
        height,
        boxstyle="round,pad=0.014,rounding_size=0.018",
        linewidth=0.85,
        edgecolor="0.35",
        facecolor="white",
    )


    axis.add_patch(
        patch
    )


    if secondary_text is None:

        axis.text(
            x
            +
            width
            /
            2,
            y
            +
            height
            /
            2,
            main_text,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )


    else:

        axis.text(
            x
            +
            width
            /
            2,
            y
            +
            height
            *
            0.61,
            main_text,
            ha="center",
            va="center",
            fontsize=8.4,
            fontweight="bold",
        )

        axis.text(
            x
            +
            width
            /
            2,
            y
            +
            height
            *
            0.31,
            secondary_text,
            ha="center",
            va="center",
            fontsize=7.3,
        )


def add_arrow(
    axis,
    x1,
    y1,
    x2,
    y2,
):

    arrow = FancyArrowPatch(
        (
            x1,
            y1,
        ),
        (
            x2,
            y2,
        ),
        arrowstyle="-|>",
        mutation_scale=9,
        linewidth=0.85,
        color="0.35",
    )


    axis.add_patch(
        arrow
    )


# =============================================================================
# OPTIONAL EUROPE BOUNDARY LAYER
#
# The code deliberately does not require an online download.
# It searches for a local Natural Earth-like shapefile first.
# It then tries older GeoPandas packaged datasets.
#
# If none is available, the scientific city layer still renders.
# =============================================================================

def find_local_country_boundary():

    search_roots = [
        ROOT / "data",
        ROOT / "raw",
        ROOT / "external",
        ROOT / "boundaries",
        PHASE2,
    ]


    patterns = [
        "*admin_0*countries*.shp",
        "*natural*earth*.shp",
        "*ne_110m*.shp",
        "*countries*.shp",
    ]


    for search_root in search_roots:

        if not search_root.exists():

            continue


        for pattern in patterns:

            candidates = list(
                search_root.rglob(
                    pattern
                )
            )


            if candidates:

                return candidates[
                    0
                ]


    return None


def draw_country_boundaries(
    axis,
):

    try:

        import geopandas as gpd

    except Exception:

        return False


    # -------------------------------------------------------------------------
    # Option 1 — local shapefile
    # -------------------------------------------------------------------------

    local_boundary = find_local_country_boundary()


    if local_boundary is not None:

        try:

            world = gpd.read_file(
                local_boundary
            )


            world.boundary.plot(
                ax=axis,
                linewidth=0.42,
                edgecolor="0.65",
                zorder=1,
            )


            print(
                "BOUNDARY SOURCE:",
                local_boundary
            )

            return True


        except Exception as exc:

            warnings.warn(
                f"Could not load local boundary file: {exc}"
            )


    # -------------------------------------------------------------------------
    # Option 2 — older GeoPandas packaged Natural Earth
    # -------------------------------------------------------------------------

    try:

        dataset_path = gpd.datasets.get_path(
            "naturalearth_lowres"
        )


        world = gpd.read_file(
            dataset_path
        )


        world.boundary.plot(
            ax=axis,
            linewidth=0.42,
            edgecolor="0.65",
            zorder=1,
        )


        print(
            "BOUNDARY SOURCE: geopandas naturalearth_lowres"
        )

        return True


    except Exception:

        pass


    return False


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 61 — FINAL FIGURE 1"
)


# =============================================================================
# INPUT VALIDATION
# =============================================================================

if not CITY_TRENDS_FILE.exists():

    raise FileNotFoundError(
        f"Missing city trend source:\n{CITY_TRENDS_FILE}"
    )


# =============================================================================
# LOAD
# =============================================================================

trends = pd.read_parquet(
    CITY_TRENDS_FILE
)


required_columns = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "scope_latitude",
    "scope_longitude",
]


missing_columns = [
    column
    for column in required_columns
    if column not in trends.columns
]


if missing_columns:

    raise RuntimeError(
        "Missing required city fields:\n"
        +
        "\n".join(
            missing_columns
        )
    )


# =============================================================================
# ONE ROW PER CITY
# =============================================================================

cities = (
    trends[
        required_columns
    ]
    .drop_duplicates(
        subset=[
            "city_id",
        ]
    )
    .copy()
)


if len(
    cities
) != EXPECTED_CITIES:

    raise RuntimeError(
        f"Expected {EXPECTED_CITIES} unique cities; "
        f"found {len(cities)}."
    )


if cities[
    [
        "scope_latitude",
        "scope_longitude",
    ]
].isna().any().any():

    raise RuntimeError(
        "Missing study coordinates."
    )


# =============================================================================
# REGION COUNTS
# =============================================================================

region_counts = (
    cities[
        "un_m49_subregion"
    ]
    .value_counts()
    .rename_axis(
        "subregion"
    )
    .reset_index(
        name="cities"
    )
)


region_counts[
    "percent"
] = (
    100.0
    *
    region_counts[
        "cities"
    ]
    /
    EXPECTED_CITIES
)


# =============================================================================
# SAVE SOURCE DATA
# =============================================================================

cities.to_parquet(
    OUTPUT
    / "figure01_city_locations_source.parquet",
    index=False,
)


cities.to_csv(
    OUTPUT
    / "figure01_city_locations_source.csv",
    index=False,
)


region_counts.to_csv(
    OUTPUT
    / "figure01_region_counts_source.csv",
    index=False,
)


# =============================================================================
# FIGURE ARCHITECTURE
#
#            ┌──────────────────┬──────────────────────┐
#            │                  │ B Study scope        │
#            │ A Spatial        │                      │
#            │ coverage         ├──────────────────────┤
#            │                  │ C Analytical         │
#            │                  │   framework          │
#            └──────────────────┴──────────────────────┘
#
# Panel A receives ~61% of total width.
# Right-side panels have sufficient width for clean text.
# =============================================================================

banner(
    "RENDERING FIGURE 1"
)


figure = plt.figure(
    figsize=(
        13.4,
        7.7,
    )
)


outer_grid = figure.add_gridspec(
    nrows=1,
    ncols=2,
    width_ratios=[
        1.58,
        1.00,
    ],
    wspace=0.18,
)


axis_a = figure.add_subplot(
    outer_grid[
        0,
        0
    ]
)


right_grid = outer_grid[
    0,
    1
].subgridspec(
    nrows=2,
    ncols=1,
    height_ratios=[
        0.88,
        1.12,
    ],
    hspace=0.24,
)


axis_b = figure.add_subplot(
    right_grid[
        0,
        0
    ]
)


axis_c = figure.add_subplot(
    right_grid[
        1,
        0
    ]
)


# =============================================================================
# PANEL A — SPATIAL COVERAGE
# =============================================================================

boundary_drawn = draw_country_boundaries(
    axis_a
)


for region in REGION_ORDER:

    subset = (
        cities.loc[
            cities[
                "un_m49_subregion"
            ]
            ==
            region
        ]
    )


    if subset.empty:

        continue


    axis_a.scatter(
        subset[
            "scope_longitude"
        ],
        subset[
            "scope_latitude"
        ],
        s=12,
        alpha=0.68,
        linewidths=0.25,
        label=region,
        zorder=3,
    )


# European analytical extent.
axis_a.set_xlim(
    -12,
    62,
)


axis_a.set_ylim(
    33,
    72,
)


axis_a.set_xlabel(
    "Longitude",
    fontsize=AXIS_LABEL_SIZE,
)


axis_a.set_ylabel(
    "Latitude",
    fontsize=AXIS_LABEL_SIZE,
)


axis_a.set_title(
    "A  Spatial coverage",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=7,
)


# Put legend above/below, not over city observations.
axis_a.legend(
    frameon=False,
    loc="upper center",
    bbox_to_anchor=(
        0.50,
        -0.10,
    ),
    ncol=3,
    fontsize=LEGEND_SIZE,
    handletextpad=0.4,
    columnspacing=1.3,
)


clean_map_axis(
    axis_a
)


# =============================================================================
# PANEL B — STUDY SCOPE
# =============================================================================

axis_b.set_xlim(
    0,
    1
)


axis_b.set_ylim(
    0,
    1
)


axis_b.axis(
    "off"
)


axis_b.set_title(
    "B  Study scope",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=7,
)


# -----------------------------------------------------------------------------
# Row 1 — study dimensions
# -----------------------------------------------------------------------------

card_y = 0.68
card_h = 0.20
card_w = 0.28


add_card(
    axis_b,
    0.03,
    card_y,
    card_w,
    card_h,
    "1,100",
    "urban centres",
)


add_card(
    axis_b,
    0.36,
    card_y,
    card_w,
    card_h,
    "35",
    "JJA seasons",
)


add_card(
    axis_b,
    0.69,
    card_y,
    card_w,
    card_h,
    "1991–2025",
    "study period",
    main_size=9.7,
)


# -----------------------------------------------------------------------------
# Row 2 — heat dimensions
# -----------------------------------------------------------------------------

axis_b.text(
    0.03,
    0.55,
    "Thermal dimensions",
    ha="left",
    va="center",
    fontsize=8.3,
    fontweight="bold",
)


add_card(
    axis_b,
    0.03,
    0.25,
    card_w,
    0.22,
    "UTCI P95",
    "thermal stress",
    main_size=9.5,
)


add_card(
    axis_b,
    0.36,
    0.25,
    card_w,
    0.22,
    "T2M P95",
    "air temperature",
    main_size=9.5,
)


add_card(
    axis_b,
    0.69,
    0.25,
    card_w,
    0.22,
    "Night P95",
    "nighttime heat",
    main_size=9.5,
)


axis_b.text(
    0.03,
    0.08,
    "Season: June–July–August",
    ha="left",
    va="center",
    fontsize=SMALL_TEXT_SIZE,
)


# =============================================================================
# PANEL C — ANALYTICAL FRAMEWORK
# =============================================================================

axis_c.set_xlim(
    0,
    1
)


axis_c.set_ylim(
    0,
    1
)


axis_c.axis(
    "off"
)


axis_c.set_title(
    "C  Analytical framework",
    loc="left",
    fontsize=PANEL_TITLE_SIZE,
    fontweight="bold",
    pad=7,
)


# -----------------------------------------------------------------------------
# Main analytical chain
#
# Short labels only.
# Detailed methods stay in the caption.
# -----------------------------------------------------------------------------

workflow_y = 0.63
workflow_h = 0.19
workflow_w = 0.165


workflow_x = [
    0.015,
    0.215,
    0.415,
    0.615,
    0.815,
]


workflow_text = [
    (
        "Trends",
        "1991–2025",
    ),
    (
        "Regions",
        "heterogeneity",
    ),
    (
        "Ranks",
        "mobility",
    ),
    (
        "Metrics",
        "disagreement",
    ),
    (
        "Typologies",
        "structure",
    ),
]


for index, (
    x,
    texts,
) in enumerate(
    zip(
        workflow_x,
        workflow_text,
    )
):

    add_workflow_box(
        axis_c,
        x,
        workflow_y,
        workflow_w,
        workflow_h,
        texts[
            0
        ],
        texts[
            1
        ],
    )


    if index < (
        len(
            workflow_x
        )
        -
        1
    ):

        add_arrow(
            axis_c,
            x
            +
            workflow_w,
            workflow_y
            +
            workflow_h
            /
            2,
            workflow_x[
                index
                +
                1
            ],
            workflow_y
            +
            workflow_h
            /
            2,
        )


# -----------------------------------------------------------------------------
# Robustness layer
# -----------------------------------------------------------------------------

add_arrow(
    axis_c,
    0.50,
    0.62,
    0.50,
    0.49,
)


add_workflow_box(
    axis_c,
    0.18,
    0.28,
    0.64,
    0.18,
    "Robustness & sensitivity",
    "estimators · FDR · time windows · spatial dependence",
)


axis_c.text(
    0.50,
    0.10,
    "Continental  →  regional  →  city-level interpretation",
    ha="center",
    va="center",
    fontsize=SMALL_TEXT_SIZE,
)


# =============================================================================
# GLOBAL SPACING
# =============================================================================

figure.subplots_adjust(
    left=0.065,
    right=0.985,
    bottom=0.115,
    top=0.965,
)


# =============================================================================
# SAVE
# =============================================================================

figure_paths = save_figure(
    figure,
    "Figure_01_study_design",
)


plt.close(
    figure
)


# =============================================================================
# CAPTION
# =============================================================================

caption = (
    "Study design and spatial coverage. "
    "Panel A shows the 1,100 European urban centres included in the analysis, "
    "grouped by UN M49 European subregion; country boundaries, where available, "
    "are displayed only for geographic context. "
    "Panel B summarizes the study scope: 35 consecutive June–July–August "
    "seasons from 1991 through 2025 and three complementary thermal dimensions: "
    "UTCI P95 representing extreme human thermal stress, T2M P95 representing "
    "extreme near-surface air temperature, and nighttime Tmean P95 representing "
    "extreme nighttime heat. "
    "Panel C summarizes the analytical sequence from long-term trends and "
    "regional heterogeneity through longitudinal rank mobility, cross-dimensional "
    "disagreement and exploratory typologies, with robustness assessment based "
    "on alternative estimators, multiple-testing correction, temporal-window "
    "sensitivity and spatial-dependence diagnostics."
)


caption_path = (
    OUTPUT
    / "Figure_01_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 61 QA"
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
                str(
                    test
                ),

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
    "city_count",
    len(
        cities
    ),
    EXPECTED_CITIES,
    (
        len(
            cities
        )
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "unique_city_ids",
    cities[
        "city_id"
    ]
    .nunique(),
    EXPECTED_CITIES,
    (
        cities[
            "city_id"
        ]
        .nunique()
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "study_years",
    EXPECTED_YEARS,
    35,
    (
        EXPECTED_YEARS
        ==
        35
    ),
)


add_qa(
    "missing_coordinates",
    int(
        cities[
            [
                "scope_latitude",
                "scope_longitude",
            ]
        ]
        .isna()
        .sum()
        .sum()
    ),
    0,
    (
        cities[
            [
                "scope_latitude",
                "scope_longitude",
            ]
        ]
        .isna()
        .sum()
        .sum()
        ==
        0
    ),
)


add_qa(
    "country_boundary_layer",
    boundary_drawn,
    "optional",
    True,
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
    / "Figure_01_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTPUT
    / "Figure_01_QA.csv",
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
        "Figure 1 QA failed."
    )


# =============================================================================
# METADATA
# =============================================================================

metadata = {

    "created_utc":
        utc_now(),

    "figure":
        "Figure 1",

    "role":
        "Study design and spatial coverage",

    "cities":
        EXPECTED_CITIES,

    "period":
        {
            "start_year":
                START_YEAR,

            "end_year":
                END_YEAR,

            "seasons":
                EXPECTED_YEARS,

            "season":
                "JJA",
        },

    "dimensions":
        [
            {
                "metric":
                    "UTCI P95",

                "meaning":
                    "extreme human thermal stress",
            },
            {
                "metric":
                    "T2M P95",

                "meaning":
                    "extreme near-surface air temperature",
            },
            {
                "metric":
                    "Nighttime Tmean P95",

                "meaning":
                    "extreme nighttime heat",
            },
        ],

    "boundary_layer_rendered":
        bool(
            boundary_drawn
        ),

    "subregion_counts":
        {
            str(
                row.subregion
            ):
            int(
                row.cities
            )

            for row in region_counts.itertuples()
        },

    "new_inferential_analysis":
        False,

    "source":
        str(
            CITY_TRENDS_FILE
        ),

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
    / "Figure_01_metadata.json"
)


save_json(
    metadata_path,
    metadata,
)


# =============================================================================
# SUMMARY
# =============================================================================

banner(
    "FIGURE 1 SUMMARY"
)


print(
    "Cities:",
    EXPECTED_CITIES
)

print(
    "Period:",
    START_YEAR,
    "–",
    END_YEAR
)

print(
    "JJA seasons:",
    EXPECTED_YEARS
)

print(
    "Boundary layer rendered:",
    boundary_drawn
)


print(
    "\nSUBREGION COUNTS"
)

print(
    region_counts.to_string(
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
    "STEP 61 — PASS\n"
    "FINAL FIGURE 1 RENDERED."
)