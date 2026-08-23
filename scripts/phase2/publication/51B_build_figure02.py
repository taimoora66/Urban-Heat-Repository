"""
ORBIDENSE / HEAT MODELING
STEP 51B — PUBLICATION FIGURE 2

European city-level long-term heat trends, 1991–2025.

PURPOSE
-------
Create the publication-quality spatial figure showing city-level trends
for the three frozen heat dimensions:

    a. UTCI P95
    b. 2 m air temperature P95
    c. Nighttime air temperature P95

SCIENTIFIC RULE
---------------
This script DOES NOT recompute trends, significance tests, FDR corrections,
city membership, or any other scientific quantity.

It only visualizes frozen Step-50 products.

INPUTS
------
work/phase2_longterm/visual_products/step50/source_tables/
    fig02_source.parquet
    fig02_metric_summary.parquet

BASEMAP
-------
data/boundaries/natural_earth/ne_50m_admin_0_countries/
    ne_50m_admin_0_countries.shp

OUTPUTS
-------
work/phase2_longterm/publication/
    figures/
    source_tables/
    captions/
    qa/
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


# =============================================================================
# PROJECT PATHS
# =============================================================================

SCRIPT_PATH = Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[3]

STEP50_SOURCE_DIR = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "visual_products"
    / "step50"
    / "source_tables"
)

FIG02_SOURCE = STEP50_SOURCE_DIR / "fig02_source.parquet"
FIG02_SUMMARY = STEP50_SOURCE_DIR / "fig02_metric_summary.parquet"

COUNTRY_SHP = (
    PROJECT_ROOT
    / "data"
    / "boundaries"
    / "natural_earth"
    / "ne_50m_admin_0_countries"
    / "ne_50m_admin_0_countries.shp"
)

PUBLICATION_DIR = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "publication"
)

FIGURE_DIR = PUBLICATION_DIR / "figures"
SOURCE_DIR = PUBLICATION_DIR / "source_tables"
CAPTION_DIR = PUBLICATION_DIR / "captions"
QA_DIR = PUBLICATION_DIR / "qa"

for directory in [
    FIGURE_DIR,
    SOURCE_DIR,
    CAPTION_DIR,
    QA_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

PNG_OUT = FIGURE_DIR / "fig02_europe_city_heat_trends.png"
PDF_OUT = FIGURE_DIR / "fig02_europe_city_heat_trends.pdf"

SOURCE_OUT = SOURCE_DIR / "fig02_europe_city_heat_trends.parquet"
SUMMARY_OUT = SOURCE_DIR / "fig02_europe_city_heat_trend_summary.parquet"

CAPTION_OUT = CAPTION_DIR / "fig02_caption.txt"
QA_OUT = QA_DIR / "step51B_figure02_qa.json"


# =============================================================================
# PUBLICATION SETTINGS
# =============================================================================

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "figure.titlesize": 14,
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


# =============================================================================
# CONSTANTS
# =============================================================================

DIMENSIONS = ["UTCI", "T2M", "NIGHT"]

PANEL_LABELS = {
    "UTCI": "a",
    "T2M": "b",
    "NIGHT": "c",
}

PANEL_TITLES = {
    "UTCI": "UTCI P95",
    "T2M": "2 m air temperature P95",
    "NIGHT": "Nighttime air temperature P95",
}

# Common symmetric colour scale for all three panels.
TREND_LIMIT = 1.6

# European map extent.
EUROPE_XLIM = (-25.0, 62.0)
EUROPE_YLIM = (33.0, 72.0)

# Point styling.
SIGNIFICANT_SIZE = 13.0
NONSIGNIFICANT_SIZE = 7.0

# Cooling → blue
# Near-zero → neutral
# Warming → red
CMAP = mpl.colormaps["RdBu_r"]


# =============================================================================
# HELPERS
# =============================================================================

def fail(message: str) -> None:
    """Raise a clean fatal error."""
    raise RuntimeError(message)


def require_file(path: Path, label: str) -> None:
    """Ensure required file exists."""
    if not path.exists():
        fail(f"{label} not found:\n{path}")


def validate_columns(
    df: pd.DataFrame,
    required: set[str],
    label: str,
) -> None:
    """Ensure required columns are present."""

    missing = sorted(required.difference(df.columns))

    if missing:
        fail(
            f"{label} is missing required columns:\n"
            + "\n".join(f"  - {column}" for column in missing)
        )


def fmt_signed(value: float, digits: int = 2) -> str:
    """Format a signed numerical value."""
    return f"{value:+.{digits}f}"


def percentage(numerator: int, denominator: int) -> float:
    """Calculate percentage safely."""

    if denominator == 0:
        return float("nan")

    return 100.0 * numerator / denominator


def set_map_axis(ax: plt.Axes) -> None:
    """Apply consistent map geometry and publication styling."""

    ax.set_xlim(*EUROPE_XLIM)
    ax.set_ylim(*EUROPE_YLIM)

    # Approximate geographic aspect correction for Europe.
    mean_latitude = np.mean(EUROPE_YLIM)
    ax.set_aspect(
        1.0 / np.cos(np.deg2rad(mean_latitude))
    )

    ax.set_xticks([-20, 0, 20, 40, 60])
    ax.set_yticks([35, 45, 55, 65, 70])

    ax.set_xticklabels(
        ["20°W", "0°", "20°E", "40°E", "60°E"]
    )

    ax.set_yticklabels(
        ["35°N", "45°N", "55°N", "65°N", "70°N"]
    )

    ax.tick_params(
        axis="both",
        which="major",
        length=2.5,
        width=0.5,
        pad=2.5,
    )

    # Subtle geographic grid.
    ax.grid(
        True,
        linewidth=0.35,
        alpha=0.22,
        color="#9A9A9A",
        zorder=0,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)


# =============================================================================
# LOAD AND VALIDATE FROZEN DATA
# =============================================================================

def load_frozen_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load frozen Step-50 Figure-2 source products."""

    require_file(
        FIG02_SOURCE,
        "Frozen Figure-2 source",
    )

    require_file(
        FIG02_SUMMARY,
        "Frozen Figure-2 metric summary",
    )

    source = pd.read_parquet(FIG02_SOURCE)
    summary = pd.read_parquet(FIG02_SUMMARY)

    required_source_columns = {
        "city_id",
        "dimension",
        "metric",
        "city_name",
        "country",
        "scope_latitude",
        "scope_longitude",
        "slope_c_per_decade",
        "hac_fdr_significant_05",
    }

    required_summary_columns = {
        "dimension",
        "cities",
        "mean_slope_c_per_decade",
        "median_slope_c_per_decade",
        "min_slope_c_per_decade",
        "max_slope_c_per_decade",
        "positive_slopes",
        "fdr_significant",
    }

    validate_columns(
        source,
        required_source_columns,
        "Frozen Figure-2 source",
    )

    validate_columns(
        summary,
        required_summary_columns,
        "Frozen Figure-2 metric summary",
    )

    source = source.copy()
    summary = summary.copy()

    source["dimension"] = (
        source["dimension"]
        .astype(str)
        .str.upper()
    )

    summary["dimension"] = (
        summary["dimension"]
        .astype(str)
        .str.upper()
    )

    source = source[
        source["dimension"].isin(DIMENSIONS)
    ].copy()

    summary = summary[
        summary["dimension"].isin(DIMENSIONS)
    ].copy()

    if source.empty:
        fail(
            "Frozen Figure-2 source contains no expected "
            "heat dimensions."
        )

    if summary.empty:
        fail(
            "Frozen Figure-2 summary contains no expected "
            "heat dimensions."
        )

    # -------------------------------------------------------------------------
    # COORDINATE / VALUE CHECKS
    # -------------------------------------------------------------------------

    if source["scope_longitude"].isna().any():
        fail(
            "Frozen Figure-2 source contains missing "
            "longitude values."
        )

    if source["scope_latitude"].isna().any():
        fail(
            "Frozen Figure-2 source contains missing "
            "latitude values."
        )

    if source["slope_c_per_decade"].isna().any():
        fail(
            "Frozen Figure-2 source contains missing "
            "trend values."
        )

    # -------------------------------------------------------------------------
    # STRUCTURAL CHECKS
    # -------------------------------------------------------------------------

    counts = (
        source.groupby("dimension")
        .size()
        .to_dict()
    )

    for dimension in DIMENSIONS:

        if dimension not in counts:
            fail(
                f"Missing frozen dimension: {dimension}"
            )

        if counts[dimension] != 1100:
            fail(
                f"{dimension}: expected 1,100 frozen city rows, "
                f"found {counts[dimension]:,}."
            )

    duplicates = source.duplicated(
        subset=["city_id", "dimension"],
        keep=False,
    )

    if duplicates.any():
        fail(
            "Frozen Figure-2 source contains duplicated "
            "city_id × dimension records."
        )

    # -------------------------------------------------------------------------
    # EXPECTED FROZEN SCIENTIFIC RESULTS
    # -------------------------------------------------------------------------

    expected = {
        "UTCI": {
            "mean": 0.567610,
            "fdr": 694,
        },
        "T2M": {
            "mean": 0.590443,
            "fdr": 674,
        },
        "NIGHT": {
            "mean": 0.361695,
            "fdr": 501,
        },
    }

    for dimension in DIMENSIONS:

        row = summary.loc[
            summary["dimension"] == dimension
        ]

        if len(row) != 1:
            fail(
                f"Expected exactly one metric-summary row for "
                f"{dimension}; found {len(row)}."
            )

        row = row.iloc[0]

        if int(row["cities"]) != 1100:
            fail(
                f"{dimension}: summary reports "
                f"{int(row['cities']):,} cities instead of 1,100."
            )

        if not np.isclose(
            float(row["mean_slope_c_per_decade"]),
            expected[dimension]["mean"],
            atol=5e-6,
        ):
            fail(
                f"{dimension}: frozen mean trend differs "
                "from the expected Step-50 result."
            )

        if int(row["fdr_significant"]) != expected[dimension]["fdr"]:
            fail(
                f"{dimension}: frozen FDR-significant count "
                "differs from the expected Step-50 result."
            )

        source_dimension = source[
            source["dimension"] == dimension
        ]

        source_fdr = int(
            source_dimension[
                "hac_fdr_significant_05"
            ]
            .astype(bool)
            .sum()
        )

        if source_fdr != int(row["fdr_significant"]):
            fail(
                f"{dimension}: source FDR count "
                f"({source_fdr}) does not equal summary "
                f"FDR count ({int(row['fdr_significant'])})."
            )

        source_mean = float(
            source_dimension[
                "slope_c_per_decade"
            ].mean()
        )

        if not np.isclose(
            source_mean,
            float(row["mean_slope_c_per_decade"]),
            atol=5e-6,
        ):
            fail(
                f"{dimension}: source mean trend and frozen "
                "summary mean trend do not agree."
            )

    return source, summary


# =============================================================================
# LOAD BASEMAP
# =============================================================================

def load_basemap() -> gpd.GeoDataFrame:
    """Load Natural Earth country boundaries."""

    require_file(
        COUNTRY_SHP,
        "Natural Earth country shapefile",
    )

    countries = gpd.read_file(COUNTRY_SHP)

    if countries.empty:
        fail(
            "Natural Earth country shapefile loaded "
            "zero geometries."
        )

    if countries.crs is None:
        fail(
            "Natural Earth country shapefile has no CRS."
        )

    if countries.crs.to_epsg() != 4326:
        countries = countries.to_crs(epsg=4326)

    # Spatial subset for rendering efficiency.
    countries = countries.cx[
        EUROPE_XLIM[0]:EUROPE_XLIM[1],
        EUROPE_YLIM[0]:EUROPE_YLIM[1],
    ].copy()

    if countries.empty:
        fail(
            "No Natural Earth geometries intersect "
            "the Europe extent."
        )

    return countries


# =============================================================================
# FIGURE
# =============================================================================

def build_figure(
    source: pd.DataFrame,
    summary: pd.DataFrame,
    countries: gpd.GeoDataFrame,
) -> plt.Figure:
    """Build publication Figure 2."""

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(11.8, 5.15),
        sharex=True,
        sharey=True,
    )

    # Dedicated vertical zones:
    #
    # title/subtitle
    # maps
    # colorbar
    # colorbar title
    # significance legend
    #
    # This prevents collisions between bottom annotations.
    fig.subplots_adjust(
        left=0.055,
        right=0.985,
        top=0.825,
        bottom=0.245,
        wspace=0.055,
    )

    fig.suptitle(
        "European city-level heat trends, 1991–2025",
        x=0.055,
        y=0.965,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
    )

    fig.text(
        0.055,
        0.918,
        "Long-term June–August trends across 1,100 European cities",
        ha="left",
        va="top",
        fontsize=9.5,
        color="#555555",
    )

    norm = Normalize(
        vmin=-TREND_LIMIT,
        vmax=TREND_LIMIT,
    )

    # =========================================================================
    # PANELS
    # =========================================================================

    for ax, dimension in zip(
        axes,
        DIMENSIONS,
    ):

        panel = source[
            source["dimension"] == dimension
        ].copy()

        summary_row = summary.loc[
            summary["dimension"] == dimension
        ].iloc[0]

        significant = panel[
            panel["hac_fdr_significant_05"]
            .astype(bool)
        ]

        nonsignificant = panel[
            ~panel["hac_fdr_significant_05"]
            .astype(bool)
        ]

        # ---------------------------------------------------------------------
        # BASEMAP
        # ---------------------------------------------------------------------

        countries.plot(
            ax=ax,
            facecolor="#F4F3F0",
            edgecolor="#B7B7B7",
            linewidth=0.38,
            zorder=1,
        )

        # ---------------------------------------------------------------------
        # NON-SIGNIFICANT CITIES
        #
        # These retain their trend colour but are deliberately subordinate
        # to FDR-significant estimates.
        # ---------------------------------------------------------------------

        ax.scatter(
            nonsignificant["scope_longitude"],
            nonsignificant["scope_latitude"],
            c=nonsignificant["slope_c_per_decade"],
            cmap=CMAP,
            norm=norm,
            s=NONSIGNIFICANT_SIZE,
            marker="o",
            linewidths=0.20,
            edgecolors="#8A8A8A",
            alpha=0.28,
            zorder=3,
            rasterized=True,
        )

        # ---------------------------------------------------------------------
        # HAC + FDR SIGNIFICANT CITIES
        # ---------------------------------------------------------------------

        ax.scatter(
            significant["scope_longitude"],
            significant["scope_latitude"],
            c=significant["slope_c_per_decade"],
            cmap=CMAP,
            norm=norm,
            s=SIGNIFICANT_SIZE,
            marker="o",
            linewidths=0.38,
            edgecolors="#202020",
            alpha=0.92,
            zorder=4,
            rasterized=True,
        )

        set_map_axis(ax)

        # ---------------------------------------------------------------------
        # PANEL LABEL
        # ---------------------------------------------------------------------

        ax.text(
            -0.015,
            1.075,
            PANEL_LABELS[dimension],
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

        # ---------------------------------------------------------------------
        # PANEL TITLE
        # ---------------------------------------------------------------------

        ax.text(
            0.0,
            1.075,
            PANEL_TITLES[dimension],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

        # ---------------------------------------------------------------------
        # SUMMARY STATISTICS
        # ---------------------------------------------------------------------

        mean_value = float(
            summary_row[
                "mean_slope_c_per_decade"
            ]
        )

        median_value = float(
            summary_row[
                "median_slope_c_per_decade"
            ]
        )

        fdr_count = int(
            summary_row["fdr_significant"]
        )

        city_count = int(
            summary_row["cities"]
        )

        fdr_percent = percentage(
            fdr_count,
            city_count,
        )

        stats_text = (
            f"Mean {fmt_signed(mean_value)} °C/decade\n"
            f"Median {fmt_signed(median_value)} °C/decade\n"
            f"HAC FDR significant {fdr_count:,}/{city_count:,} "
            f"({fdr_percent:.1f}%)"
        )

        ax.text(
            0.025,
            0.965,
            stats_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            linespacing=1.30,
            color="#202020",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "white",
                "edgecolor": "#D0D0D0",
                "linewidth": 0.45,
                "alpha": 0.92,
            },
            zorder=10,
        )

    # Only the first panel needs latitude labels.
    axes[1].tick_params(labelleft=False)
    axes[2].tick_params(labelleft=False)

    # =========================================================================
    # SHARED COLORBAR
    # =========================================================================

    scalar_mappable = mpl.cm.ScalarMappable(
        norm=norm,
        cmap=CMAP,
    )

    scalar_mappable.set_array([])

    # Separate axes gives exact placement and prevents collision
    # with the significance legend.
    colorbar_ax = fig.add_axes(
        [0.315, 0.145, 0.370, 0.022]
    )

    colorbar = fig.colorbar(
        scalar_mappable,
        cax=colorbar_ax,
        orientation="horizontal",
    )

    colorbar.set_ticks(
        [
            -1.6,
            -1.2,
            -0.8,
            -0.4,
            0.0,
            0.4,
            0.8,
            1.2,
            1.6,
        ]
    )

    colorbar.ax.tick_params(
        labelsize=7,
        length=2.5,
        width=0.5,
        pad=2.0,
    )

    colorbar.outline.set_linewidth(0.5)

    # Deliberately use figure text rather than colorbar.set_label()
    # so the label position is completely independent of the legend.
    fig.text(
        0.500,
        0.105,
        "Trend (°C/decade)",
        ha="center",
        va="center",
        fontsize=8,
    )

    # =========================================================================
    # SIGNIFICANCE LEGEND
    # =========================================================================

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="white",
            markeredgecolor="#202020",
            markeredgewidth=0.8,
            markersize=5.3,
            label="HAC FDR significant (q < 0.05)",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="#D9D9D9",
            markeredgecolor="#777777",
            markeredgewidth=0.5,
            alpha=0.55,
            markersize=4.7,
            label="Other city estimate",
        ),
    ]

    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.030),
        ncol=2,
        frameon=False,
        handletextpad=0.6,
        columnspacing=1.8,
        fontsize=7.5,
    )

    return fig


# =============================================================================
# CAPTION
# =============================================================================

def build_caption(
    summary: pd.DataFrame,
) -> str:
    """Create manuscript-ready Figure-2 caption."""

    rows = {
        row["dimension"]: row
        for _, row in summary.iterrows()
    }

    utci = rows["UTCI"]
    t2m = rows["T2M"]
    night = rows["NIGHT"]

    caption = (
        "Figure 2. Spatial heterogeneity of long-term urban heat trends "
        "across Europe, 1991–2025. City-level June–August trends are shown "
        "for (a) the 95th percentile of the Universal Thermal Climate Index "
        "(UTCI P95), (b) the 95th percentile of 2 m air temperature "
        "(T2M P95), and (c) the 95th percentile of nighttime mean air "
        "temperature. Each panel contains the same 1,100 European urban "
        "centres. Colours show the estimated trend in degrees Celsius per "
        "decade using a common diverging scale, allowing spatial patterns "
        "and metric differences to be compared directly. Cities satisfying "
        "the HAC trend test after false-discovery-rate correction "
        "(q < 0.05) are shown with stronger symbols and dark outlines; "
        "other estimates are shown more lightly. Mean city-level trends "
        f"were {float(utci['mean_slope_c_per_decade']):+.3f} °C/decade "
        f"for UTCI P95, {float(t2m['mean_slope_c_per_decade']):+.3f} "
        "°C/decade for T2M P95, and "
        f"{float(night['mean_slope_c_per_decade']):+.3f} °C/decade "
        "for nighttime heat. FDR-significant trends occurred in "
        f"{int(utci['fdr_significant']):,}, "
        f"{int(t2m['fdr_significant']):,}, and "
        f"{int(night['fdr_significant']):,} cities, respectively. "
        "Country boundaries are included only as geographic context and "
        "are derived from Natural Earth. No scientific quantities were "
        "recalculated during publication rendering."
    )

    return caption


# =============================================================================
# QA
# =============================================================================

def build_qa(
    source: pd.DataFrame,
    summary: pd.DataFrame,
    countries: gpd.GeoDataFrame,
) -> dict:
    """Build publication QA manifest."""

    dimension_qa: dict[str, dict] = {}

    for dimension in DIMENSIONS:

        panel = source[
            source["dimension"] == dimension
        ]

        row = summary.loc[
            summary["dimension"] == dimension
        ].iloc[0]

        dimension_qa[dimension] = {
            "rows": int(len(panel)),
            "unique_cities": int(
                panel["city_id"].nunique()
            ),
            "mean_slope_c_per_decade": float(
                panel["slope_c_per_decade"].mean()
            ),
            "median_slope_c_per_decade": float(
                panel["slope_c_per_decade"].median()
            ),
            "minimum_slope_c_per_decade": float(
                panel["slope_c_per_decade"].min()
            ),
            "maximum_slope_c_per_decade": float(
                panel["slope_c_per_decade"].max()
            ),
            "positive_slopes": int(
                (
                    panel["slope_c_per_decade"] > 0
                ).sum()
            ),
            "hac_fdr_significant": int(
                panel[
                    "hac_fdr_significant_05"
                ]
                .astype(bool)
                .sum()
            ),
            "frozen_summary_fdr_significant": int(
                row["fdr_significant"]
            ),
        }

    qa = {
        "step": "51B",
        "figure": "Figure 2",
        "status": "PASS",
        "scientific_recalculation": False,
        "publication_rendering_only": True,
        "frozen_source": str(FIG02_SOURCE),
        "frozen_summary": str(FIG02_SUMMARY),
        "basemap": str(COUNTRY_SHP),
        "basemap_crs": str(countries.crs),
        "basemap_geometries_loaded": int(
            len(countries)
        ),
        "output_png": str(PNG_OUT),
        "output_pdf": str(PDF_OUT),
        "output_source_table": str(SOURCE_OUT),
        "output_summary_table": str(SUMMARY_OUT),
        "caption": str(CAPTION_OUT),
        "common_colour_scale_c_per_decade": {
            "minimum": -TREND_LIMIT,
            "maximum": TREND_LIMIT,
        },
        "map_extent": {
            "longitude_min": EUROPE_XLIM[0],
            "longitude_max": EUROPE_XLIM[1],
            "latitude_min": EUROPE_YLIM[0],
            "latitude_max": EUROPE_YLIM[1],
        },
        "dimensions": dimension_qa,
    }

    return qa


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 96)
    print("ORBIDENSE / HEAT MODELING")
    print("STEP 51B — PUBLICATION FIGURE 2")
    print("=" * 96)

    print("\nFrozen Figure-2 source:")
    print(FIG02_SOURCE)

    print("\nFrozen metric summary:")
    print(FIG02_SUMMARY)

    print("\nNatural Earth basemap:")
    print(COUNTRY_SHP)

    # -------------------------------------------------------------------------
    # LOAD FROZEN SCIENTIFIC PRODUCTS
    # -------------------------------------------------------------------------

    source, summary = load_frozen_data()

    print("\nFrozen scientific QA: PASS")

    print("\nFrozen source rows:")
    print(f"  Total : {len(source):,}")

    for dimension in DIMENSIONS:

        n = int(
            (
                source["dimension"] == dimension
            ).sum()
        )

        print(
            f"  {dimension:>5} : {n:,}"
        )

    # -------------------------------------------------------------------------
    # BASEMAP
    # -------------------------------------------------------------------------

    countries = load_basemap()

    print("\nBasemap QA: PASS")
    print(f"  CRS        : {countries.crs}")
    print(f"  Geometries : {len(countries):,}")

    # -------------------------------------------------------------------------
    # BUILD FIGURE
    # -------------------------------------------------------------------------

    figure = build_figure(
        source=source,
        summary=summary,
        countries=countries,
    )

    # -------------------------------------------------------------------------
    # SAVE PNG
    # -------------------------------------------------------------------------

    figure.savefig(
        PNG_OUT,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

    # -------------------------------------------------------------------------
    # SAVE VECTOR PDF
    # -------------------------------------------------------------------------

    figure.savefig(
        PDF_OUT,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(figure)

    # -------------------------------------------------------------------------
    # PUBLICATION SOURCE TABLES
    #
    # Copy rather than transform. Publication source products remain directly
    # traceable to the frozen Step-50 scientific products.
    # -------------------------------------------------------------------------

    shutil.copy2(
        FIG02_SOURCE,
        SOURCE_OUT,
    )

    shutil.copy2(
        FIG02_SUMMARY,
        SUMMARY_OUT,
    )

    # -------------------------------------------------------------------------
    # CAPTION
    # -------------------------------------------------------------------------

    caption = build_caption(
        summary
    )

    CAPTION_OUT.write_text(
        caption + "\n",
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # QA MANIFEST
    # -------------------------------------------------------------------------

    qa = build_qa(
        source=source,
        summary=summary,
        countries=countries,
    )

    QA_OUT.write_text(
        json.dumps(
            qa,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # TERMINAL SUMMARY
    # -------------------------------------------------------------------------

    print("\n" + "=" * 96)
    print("STEP 51B — PASS")
    print("=" * 96)

    print("\nPUBLICATION FIGURE 2 CREATED")

    print("\nPNG:")
    print(PNG_OUT)

    print("\nVECTOR PDF:")
    print(PDF_OUT)

    print("\nSOURCE TABLE:")
    print(SOURCE_OUT)

    print("\nMETRIC SUMMARY:")
    print(SUMMARY_OUT)

    print("\nCAPTION:")
    print(CAPTION_OUT)

    print("\nQA:")
    print(QA_OUT)

    print("\n" + "=" * 96)
    print("FROZEN RESULTS USED")
    print("=" * 96)

    ordered_summary = (
        summary
        .set_index("dimension")
        .loc[DIMENSIONS]
        .reset_index()
    )

    for _, row in ordered_summary.iterrows():

        dimension = str(
            row["dimension"]
        )

        print(
            f"{dimension:>5} | "
            f"{int(row['cities']):,} cities | "
            f"mean "
            f"{float(row['mean_slope_c_per_decade']):+.3f} "
            f"°C/decade | "
            f"median "
            f"{float(row['median_slope_c_per_decade']):+.3f} "
            f"°C/decade | "
            f"FDR significant "
            f"{int(row['fdr_significant']):,}/"
            f"{int(row['cities']):,}"
        )

    print("\nNo scientific quantities were recalculated.")
    print(
        "Natural Earth is used only as geographic context."
    )
    print(
        "A common trend scale is used across all three panels."
    )
    print(
        "Significance encoding uses frozen HAC FDR results."
    )
    print(
        "READY FOR VISUAL INSPECTION OF PUBLICATION FIGURE 2"
    )


if __name__ == "__main__":
    main()