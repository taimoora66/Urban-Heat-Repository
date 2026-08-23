# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 62 — FINAL PUBLICATION FIGURE 2
#
# CITY-LEVEL LONG-TERM HEAT TREND MAPS
#
# Scientific question
# -------------------
# Where and how strongly have UTCI P95, T2M P95 and nighttime heat changed
# across the 1,100-city European sample during 1991–2025?
#
# Visual encoding
# ---------------
# Point colour:
#     fitted long-term trend magnitude, °C / decade
#
# Black marker edge:
#     HAC trend remains significant after FDR correction at q < 0.05
#
# No black edge:
#     fitted trend does not pass the HAC-FDR criterion
#
# Important
# ---------
# - Same colour scale across all three dimensions.
# - Same geographic extent across all three panels.
# - No new trend estimation.
# - No new significance testing.
# - Uses frozen Step-44 city-level outputs.
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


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


CITY_TRENDS_FILE = (
    ANALYSIS
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)


OUTPUT = (
    RELEASE
    / "publication_figures"
    / "rendered"
    / "figure02_city_trend_maps"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_MODELS = 3300

DIMENSION_ORDER = [
    "UTCI",
    "T2M",
    "NIGHT",
]

DIMENSION_TITLES = {
    "UTCI":
        "UTCI P95",

    "T2M":
        "T2M P95",

    "NIGHT":
        "Nighttime Tmean P95",
}

DIMENSION_DESCRIPTIONS = {
    "UTCI":
        "Extreme thermal stress",

    "T2M":
        "Extreme air temperature",

    "NIGHT":
        "Extreme nighttime heat",
}


# =============================================================================
# TYPOGRAPHY
# =============================================================================

plt.rcParams.update(
    {
        "font.family":
            "DejaVu Sans",

        "font.size":
            9,

        "axes.titlesize":
            11,

        "axes.labelsize":
            9,

        "xtick.labelsize":
            7.5,

        "ytick.labelsize":
            7.5,

        "legend.fontsize":
            8,

        "axes.linewidth":
            0.8,

        "figure.facecolor":
            "white",

        "savefig.facecolor":
            "white",
    }
)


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

    outputs = {}


    for extension in [
        "png",
        "pdf",
        "svg",
    ]:

        path = (
            OUTPUT
            / f"{stem}.{extension}"
        )


        if extension == "png":

            figure.savefig(
                path,
                dpi=600,
                bbox_inches="tight",
                facecolor="white",
            )

        else:

            figure.savefig(
                path,
                bbox_inches="tight",
                facecolor="white",
            )


        outputs[
            extension
        ] = str(
            path
        )


    return outputs


def resolve_column(
    dataframe,
    candidates,
    required=True,
):

    lookup = {
        str(column).lower():
            column

        for column in dataframe.columns
    }


    for candidate in candidates:

        key = (
            candidate
            .lower()
        )


        if key in lookup:

            return lookup[
                key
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

        print(
            "\nAVAILABLE COLUMNS:"
        )


        for column in dataframe.columns:

            print(
                "   ",
                column
            )


        raise RuntimeError(
            "Could not resolve required field.\n"
            f"Candidates: {candidates}"
        )


    return None


def normalize_dimension(value):

    text = (
        str(value)
        .strip()
        .upper()
    )


    if "UTCI" in text:

        return "UTCI"


    if (
        "NIGHT" in text
        or
        "NOCT" in text
    ):

        return "NIGHT"


    if (
        "T2M" in text
        or
        "2M" in text
    ):

        return "T2M"


    return text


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

    axis.grid(
        color="0.91",
        linewidth=0.5,
        zorder=0,
    )


# =============================================================================
# BOUNDARY SUPPORT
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


def load_boundary_layer():

    try:

        import geopandas as gpd

    except Exception:

        return None, None


    local_boundary = (
        find_local_country_boundary()
    )


    if local_boundary is not None:

        try:

            world = gpd.read_file(
                local_boundary
            )

            return (
                world,
                str(
                    local_boundary
                ),
            )

        except Exception as exc:

            warnings.warn(
                f"Local boundary could not be loaded: {exc}"
            )


    try:

        dataset_path = (
            gpd.datasets.get_path(
                "naturalearth_lowres"
            )
        )


        world = gpd.read_file(
            dataset_path
        )


        return (
            world,
            "geopandas naturalearth_lowres",
        )

    except Exception:

        return None, None


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 62 — FINAL FIGURE 2"
)


# =============================================================================
# INPUT CHECK
# =============================================================================

if not CITY_TRENDS_FILE.exists():

    raise FileNotFoundError(
        f"Missing city trend file:\n{CITY_TRENDS_FILE}"
    )


# =============================================================================
# LOAD
# =============================================================================

trends = pd.read_parquet(
    CITY_TRENDS_FILE
)


print(
    "RAW TREND ROWS:",
    len(
        trends
    )
)


# =============================================================================
# SCHEMA RESOLUTION
# =============================================================================

banner(
    "RESOLVING TREND TABLE SCHEMA"
)


city_id_column = resolve_column(
    trends,
    [
        "city_id",
    ],
)


city_name_column = resolve_column(
    trends,
    [
        "city_name",
    ],
)


country_column = resolve_column(
    trends,
    [
        "country",
    ],
)


region_column = resolve_column(
    trends,
    [
        "un_m49_subregion",
        "subregion",
    ],
)


latitude_column = resolve_column(
    trends,
    [
        "scope_latitude",
        "latitude",
        "lat",
    ],
)


longitude_column = resolve_column(
    trends,
    [
        "scope_longitude",
        "longitude",
        "lon",
    ],
)


dimension_column = resolve_column(
    trends,
    [
        "dimension",
        "thermal_dimension",
        "metric_dimension",
        "metric",
    ],
)


slope_column = resolve_column(
    trends,
    [
        "slope_c_per_decade",
        "ols_slope_c_per_decade",
        "trend_c_per_decade",
        "mean_slope_c_per_decade",
        "slope_units_per_decade",
    ],
)


significance_column = resolve_column(
    trends,
    [
        "hac_fdr_significant_05",
        "hac_fdr_significant",
        "fdr_significant_05",
    ],
)


q_value_column = resolve_column(
    trends,
    [
        "hac_q_value",
    ],
    required=False,
)


# =============================================================================
# BUILD CLEAN TABLE
# =============================================================================

source_columns = [
    city_id_column,
    city_name_column,
    country_column,
    region_column,
    latitude_column,
    longitude_column,
    dimension_column,
    slope_column,
    significance_column,
]


if q_value_column is not None:

    source_columns.append(
        q_value_column
    )


plot_data = (
    trends[
        source_columns
    ]
    .copy()
)


rename_map = {
    city_id_column:
        "city_id",

    city_name_column:
        "city_name",

    country_column:
        "country",

    region_column:
        "un_m49_subregion",

    latitude_column:
        "latitude",

    longitude_column:
        "longitude",

    dimension_column:
        "dimension",

    slope_column:
        "trend_c_per_decade",

    significance_column:
        "hac_fdr_significant_05",
}


if q_value_column is not None:

    rename_map[
        q_value_column
    ] = "hac_q_value"


plot_data = (
    plot_data
    .rename(
        columns=rename_map
    )
)


plot_data[
    "dimension"
] = (
    plot_data[
        "dimension"
    ]
    .apply(
        normalize_dimension
    )
)


plot_data[
    "trend_c_per_decade"
] = pd.to_numeric(
    plot_data[
        "trend_c_per_decade"
    ],
    errors="coerce",
)


plot_data[
    "hac_fdr_significant_05"
] = (
    plot_data[
        "hac_fdr_significant_05"
    ]
    .astype(bool)
)


plot_data = (
    plot_data.loc[
        plot_data[
            "dimension"
        ]
        .isin(
            DIMENSION_ORDER
        )
    ]
    .copy()
)


# =============================================================================
# HARD QA BEFORE RENDER
# =============================================================================

for dimension in DIMENSION_ORDER:

    subset = (
        plot_data.loc[
            plot_data[
                "dimension"
            ]
            ==
            dimension
        ]
    )


    if len(
        subset
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"{dimension}: expected {EXPECTED_CITIES} cities, "
            f"found {len(subset)}."
        )


    if (
        subset[
            "city_id"
        ]
        .nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{dimension}: duplicate or missing city IDs."
        )


if plot_data[
    [
        "latitude",
        "longitude",
        "trend_c_per_decade",
    ]
].isna().any().any():

    raise RuntimeError(
        "Missing coordinate or trend values."
    )


# =============================================================================
# SUMMARY
# =============================================================================

summary_records = []


for dimension in DIMENSION_ORDER:

    subset = (
        plot_data.loc[
            plot_data[
                "dimension"
            ]
            ==
            dimension
        ]
    )


    summary_records.append(
        {
            "dimension":
                dimension,

            "cities":
                len(
                    subset
                ),

            "mean_trend_c_per_decade":
                float(
                    subset[
                        "trend_c_per_decade"
                    ]
                    .mean()
                ),

            "median_trend_c_per_decade":
                float(
                    subset[
                        "trend_c_per_decade"
                    ]
                    .median()
                ),

            "minimum_trend_c_per_decade":
                float(
                    subset[
                        "trend_c_per_decade"
                    ]
                    .min()
                ),

            "maximum_trend_c_per_decade":
                float(
                    subset[
                        "trend_c_per_decade"
                    ]
                    .max()
                ),

            "positive_cities":
                int(
                    (
                        subset[
                            "trend_c_per_decade"
                        ]
                        >
                        0
                    )
                    .sum()
                ),

            "hac_fdr_significant_cities":
                int(
                    subset[
                        "hac_fdr_significant_05"
                    ]
                    .sum()
                ),
        }
    )


summary = pd.DataFrame(
    summary_records
)


print(
    "\nTREND SUMMARY"
)

print(
    summary.to_string(
        index=False
    )
)


# =============================================================================
# COMMON COLOUR SCALE
# =============================================================================

pooled_slopes = (
    plot_data[
        "trend_c_per_decade"
    ]
    .to_numpy(
        dtype=float
    )
)


lower_quantile = float(
    np.nanquantile(
        pooled_slopes,
        0.01,
    )
)


upper_quantile = float(
    np.nanquantile(
        pooled_slopes,
        0.99,
    )
)


scale_limit = max(
    abs(
        lower_quantile
    ),
    abs(
        upper_quantile
    ),
)


if scale_limit <= 0:

    raise RuntimeError(
        "Invalid common colour scale."
    )


norm = TwoSlopeNorm(
    vmin=-scale_limit,
    vcenter=0.0,
    vmax=scale_limit,
)


# =============================================================================
# BOUNDARIES
# =============================================================================

world_boundaries, boundary_source = (
    load_boundary_layer()
)


# =============================================================================
# RENDER
# =============================================================================

banner(
    "RENDERING FIGURE 2"
)


# -----------------------------------------------------------------------------
# Figure architecture
#
# The maps occupy the upper ~76% of the figure.
#
# Dedicated lower zones:
#
#   y ≈ 0.175   shared Longitude label
#   y ≈ 0.105   colourbar
#   y ≈ 0.035   significance legend
#
# These are manually separated so text can never collide.
# -----------------------------------------------------------------------------

figure, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(
        14.2,
        5.55,
    ),
    sharex=True,
    sharey=True,
)


# Reserve the lower part explicitly for shared annotations.
figure.subplots_adjust(
    left=0.055,
    right=0.985,
    top=0.925,
    bottom=0.265,
    wspace=0.085,
)


panel_letters = {
    "UTCI":
        "A",

    "T2M":
        "B",

    "NIGHT":
        "C",
}


scatter_for_colorbar = None


# =============================================================================
# MAP PANELS
# =============================================================================

for axis, dimension in zip(
    axes,
    DIMENSION_ORDER,
):

    subset = (
        plot_data.loc[
            plot_data[
                "dimension"
            ]
            ==
            dimension
        ]
        .copy()
    )


    # -------------------------------------------------------------------------
    # Geographic context
    # -------------------------------------------------------------------------

    if world_boundaries is not None:

        try:

            world_boundaries.boundary.plot(
                ax=axis,
                linewidth=0.34,
                edgecolor="0.73",
                zorder=1,
            )

        except Exception:

            pass


    # -------------------------------------------------------------------------
    # Non-HAC-FDR-significant trends
    #
    # Trend estimate remains visible.
    # No black edge.
    # -------------------------------------------------------------------------

    nonsig = (
        subset.loc[
            ~subset[
                "hac_fdr_significant_05"
            ]
        ]
    )


    scatter_for_colorbar = axis.scatter(
        nonsig[
            "longitude"
        ],
        nonsig[
            "latitude"
        ],
        c=nonsig[
            "trend_c_per_decade"
        ],
        cmap="coolwarm",
        norm=norm,
        s=15,
        alpha=0.72,
        linewidths=0,
        zorder=3,
    )


    # -------------------------------------------------------------------------
    # HAC-FDR-significant trends
    #
    # Same trend colour.
    # Black edge encodes inferential status only.
    # -------------------------------------------------------------------------

    sig = (
        subset.loc[
            subset[
                "hac_fdr_significant_05"
            ]
        ]
    )


    axis.scatter(
        sig[
            "longitude"
        ],
        sig[
            "latitude"
        ],
        c=sig[
            "trend_c_per_decade"
        ],
        cmap="coolwarm",
        norm=norm,
        s=19,
        alpha=0.94,
        edgecolors="black",
        linewidths=0.40,
        zorder=4,
    )


    # -------------------------------------------------------------------------
    # Common map frame
    # -------------------------------------------------------------------------

    axis.set_xlim(
        -12,
        62,
    )


    axis.set_ylim(
        33,
        72,
    )


    axis.set_aspect(
        1.22
    )


    # -------------------------------------------------------------------------
    # Panel heading
    # -------------------------------------------------------------------------

    axis.set_title(
        (
            f"{panel_letters[dimension]}  "
            f"{DIMENSION_TITLES[dimension]}"
        ),
        loc="left",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )


    # Short descriptive subtitle.
    # Slightly lower than before so it is visually separated from title.
    axis.text(
        0.02,
        0.955,
        DIMENSION_DESCRIPTIONS[
            dimension
        ],
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=7.4,
    )


    # -------------------------------------------------------------------------
    # Axis appearance
    #
    # Do NOT repeat "Longitude" three times.
    # A single shared figure label is added later.
    # -------------------------------------------------------------------------

    axis.set_xlabel(
        ""
    )


    axis.tick_params(
        axis="both",
        labelsize=7.5,
        pad=2,
    )


    clean_map_axis(
        axis
    )


# One latitude label only.
axes[
    0
].set_ylabel(
    "Latitude",
    fontsize=8.7,
    labelpad=5,
)


# Hide repeated y labels on middle/right panels.
for axis in axes[
    1:
]:

    axis.tick_params(
        labelleft=False
    )


# =============================================================================
# SHARED LONGITUDE LABEL
#
# One label for the whole map row.
# This prevents three separate labels from colliding with the colourbar.
# =============================================================================

figure.text(
    0.50,
    0.205,
    "Longitude",
    ha="center",
    va="center",
    fontsize=8.7,
)


# =============================================================================
# DEDICATED COLOURBAR AXIS
#
# Explicit coordinates:
#
# [left, bottom, width, height]
#
# This prevents Matplotlib from moving the colourbar into axis labels.
# =============================================================================

colourbar_axis = figure.add_axes(
    [
        0.18,
        0.115,
        0.64,
        0.032,
    ]
)


colorbar = figure.colorbar(
    scatter_for_colorbar,
    cax=colourbar_axis,
    orientation="horizontal",
)


colorbar.set_label(
    "Long-term trend (°C per decade)",
    fontsize=8.8,
    labelpad=4,
)


colorbar.ax.tick_params(
    labelsize=7.6,
    pad=2,
    length=3,
)


# Use a compact, interpretable set of ticks.
colourbar_ticks = np.linspace(
    -scale_limit,
    scale_limit,
    5,
)


colorbar.set_ticks(
    colourbar_ticks
)


colorbar.set_ticklabels(
    [
        f"{value:.1f}"
        for value in colourbar_ticks
    ]
)


# Thin border so the colourbar does not dominate the figure.
colorbar.outline.set_linewidth(
    0.65
)


# =============================================================================
# SIGNIFICANCE LEGEND
#
# Keep this physically separate from the colour scale.
#
# Compact statistical notation avoids long footer sentences.
# Detailed explanation remains in the caption.
# =============================================================================

significant_handle = plt.Line2D(
    [],
    [],
    marker="o",
    linestyle="None",
    markerfacecolor="0.72",
    markeredgecolor="black",
    markeredgewidth=0.8,
    markersize=5.4,
    label="HAC-FDR q < 0.05",
)


nonsignificant_handle = plt.Line2D(
    [],
    [],
    marker="o",
    linestyle="None",
    markerfacecolor="0.72",
    markeredgecolor="none",
    markersize=5.4,
    label="HAC-FDR q ≥ 0.05",
)


figure.legend(
    handles=[
        significant_handle,
        nonsignificant_handle,
    ],
    loc="lower center",
    bbox_to_anchor=(
        0.50,
        0.020,
    ),
    ncol=2,
    frameon=False,
    fontsize=7.8,
    handletextpad=0.55,
    columnspacing=2.0,
    borderaxespad=0,
)


# =============================================================================
# SAVE FIGURE
# =============================================================================

figure_paths = save_figure(
    figure,
    "Figure_02_city_trend_maps",
)


plt.close(
    figure
)


# =============================================================================
# SAVE SOURCE TABLES
# =============================================================================

plot_data.to_parquet(
    OUTPUT
    / "figure02_city_trend_map_source.parquet",
    index=False,
)


plot_data.to_csv(
    OUTPUT
    / "figure02_city_trend_map_source.csv",
    index=False,
)


summary.to_csv(
    OUTPUT
    / "figure02_trend_summary.csv",
    index=False,
)


# =============================================================================
# CAPTION
# =============================================================================

caption = (
    "City-level trends in three complementary dimensions of extreme summer "
    "heat across 1,100 European urban centres during 1991–2025. "
    "Panels A–C show fitted long-term trends in UTCI P95, T2M P95 and "
    "nighttime Tmean P95. Point colour represents trend magnitude in "
    "°C per decade using a common zero-centred scale across all panels. "
    "Black outlines indicate trends significant after HAC inference and "
    "false-discovery-rate correction at q<0.05. Unoutlined points retain "
    "their fitted trend estimates but do not satisfy this significance "
    "criterion. Colour limits are shared across panels and visually clipped "
    "at the pooled 1st and 99th percentiles; underlying trend estimates are "
    "unchanged."
)


caption_path = (
    OUTPUT
    / "Figure_02_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 62 QA"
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
    "total_rows",
    len(
        plot_data
    ),
    EXPECTED_MODELS,
    (
        len(
            plot_data
        )
        ==
        EXPECTED_MODELS
    ),
)


for dimension in DIMENSION_ORDER:

    subset = (
        plot_data.loc[
            plot_data[
                "dimension"
            ]
            ==
            dimension
        ]
    )


    add_qa(
        f"{dimension.lower()}_cities",
        len(
            subset
        ),
        EXPECTED_CITIES,
        (
            len(
                subset
            )
            ==
            EXPECTED_CITIES
        ),
    )


add_qa(
    "three_dimensions",
    plot_data[
        "dimension"
    ]
    .nunique(),
    3,
    (
        plot_data[
            "dimension"
        ]
        .nunique()
        ==
        3
    ),
)


add_qa(
    "missing_trends",
    int(
        plot_data[
            "trend_c_per_decade"
        ]
        .isna()
        .sum()
    ),
    0,
    (
        plot_data[
            "trend_c_per_decade"
        ]
        .isna()
        .sum()
        ==
        0
    ),
)


add_qa(
    "common_scale_positive",
    scale_limit,
    ">0",
    (
        scale_limit
        >
        0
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
    / "Figure_02_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTPUT
    / "Figure_02_QA.csv",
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
        "Figure 2 QA failed."
    )


# =============================================================================
# METADATA
# =============================================================================

metadata = {

    "created_utc":
        utc_now(),

    "figure":
        "Figure 2",

    "role":
        "City trend maps",

    "scientific_question":
        (
            "Where and how strongly have the three thermal "
            "dimensions changed?"
        ),

    "cities_per_dimension":
        EXPECTED_CITIES,

    "dimensions":
        DIMENSION_ORDER,

    "trend_field":
        slope_column,

    "significance_field":
        significance_column,

    "trend_units":
        "degrees Celsius per decade",

    "colour_scale": {

        "type":
            "common zero-centred diverging scale",

        "visual_lower":
            -scale_limit,

        "visual_upper":
            scale_limit,

        "pooled_lower_quantile":
            lower_quantile,

        "pooled_upper_quantile":
            upper_quantile,

        "clipping":
            (
                "visual only; numerical source values unchanged"
            ),
    },

    "boundary_source":
        boundary_source,

    "new_inferential_analysis":
        False,

    "summary":
        summary.to_dict(
            orient="records"
        ),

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
    / "Figure_02_metadata.json"
)


save_json(
    metadata_path,
    metadata,
)


# =============================================================================
# FINAL SUMMARY
# =============================================================================

banner(
    "FIGURE 2 SCIENTIFIC SUMMARY"
)


print(
    summary.to_string(
        index=False
    )
)


print(
    "\nShared visual colour scale:"
)

print(
    round(
        -scale_limit,
        3,
    ),
    "to",
    round(
        scale_limit,
        3,
    ),
    "°C/decade"
)


print(
    "\nBoundary source:"
)

print(
    boundary_source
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
    "STEP 62 — PASS\n"
    "FINAL FIGURE 2 CITY TREND MAPS RENDERED."
)