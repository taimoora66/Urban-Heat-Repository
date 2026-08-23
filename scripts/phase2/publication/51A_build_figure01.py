"""
ORBIDENSE / HEAT MODELING
STEP 51A — PUBLICATION FIGURE 1
EUROPEAN URBAN HEAT TRENDS, 1991–2025

PURPOSE
-------
Create the publication-quality version of Figure 1 from the frozen
Step-50 scientific products.

IMPORTANT
---------
This script is a PRESENTATION layer only.

It DOES NOT:
    - recalculate trends
    - refit regression models
    - recompute HAC confidence intervals
    - recompute p-values
    - modify Step-50 source tables
    - modify the 1,100-city analytical sample

All scientific values are read directly from the frozen Step-50
Figure-1 source tables.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


# =============================================================================
# SHARED PUBLICATION STYLE
# =============================================================================

from publication_style import (  # noqa: E402
    MARKER_SIZE,
    METRIC_COLORS,
    NEUTRAL_DARK,
    NEUTRAL_MID,
    OBSERVED_LINEWIDTH,
    TREND_LINEWIDTH,
    clean_axis,
    export_figure,
    set_publication_style,
)


# =============================================================================
# INPUT / OUTPUT PATHS
# =============================================================================

STEP50_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "visual_products"
    / "step50"
)

PUBLICATION_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "publication"
)

SOURCE_FILE = (
    STEP50_ROOT
    / "source_tables"
    / "fig01_source.parquet"
)

TREND_FILE = (
    STEP50_ROOT
    / "source_tables"
    / "fig01_trend_statistics.parquet"
)

FIGURE_DIR = PUBLICATION_ROOT / "figures"
SOURCE_DIR = PUBLICATION_ROOT / "source_tables"
CAPTION_DIR = PUBLICATION_ROOT / "captions"
QA_DIR = PUBLICATION_ROOT / "qa"

OUTPUT_BASE = (
    FIGURE_DIR
    / "fig01_europe_longterm_heat_trends"
)

PUBLICATION_SOURCE = (
    SOURCE_DIR
    / "fig01_europe_longterm_heat_trends.parquet"
)

PUBLICATION_TRENDS = (
    SOURCE_DIR
    / "fig01_europe_longterm_heat_trend_statistics.parquet"
)

CAPTION_FILE = (
    CAPTION_DIR
    / "fig01_caption.txt"
)

QA_FILE = (
    QA_DIR
    / "step51A_figure01_qa.json"
)


# =============================================================================
# FIGURE CONFIGURATION
# =============================================================================

METRIC_ORDER = [
    "UTCI",
    "T2M",
    "Night",
]

DISPLAY_TITLES = {
    "UTCI": "UTCI P95",
    "T2M": "2 m air temperature P95",
    "Night": "Nighttime air temperature P95",
}

PANEL_LETTERS = {
    "UTCI": "a",
    "T2M": "b",
    "Night": "c",
}

# Deliberately omit 2020.
# This avoids crowding between 2020 and 2025 in a journal-width figure.
YEAR_TICKS = [
    1991,
    2000,
    2010,
    2025,
]

EXPECTED_YEARS = list(range(1991, 2026))

EXPECTED_CITIES = 1100
EXPECTED_SOURCE_ROWS = 105
EXPECTED_TREND_ROWS = 3


# =============================================================================
# FINAL FIGURE TYPOGRAPHY
# =============================================================================

FIGURE_WIDTH = 7.09
FIGURE_HEIGHT = 3.40

FIGURE_TITLE_SIZE = 11.2
FIGURE_SUBTITLE_SIZE = 7.8

PANEL_LETTER_SIZE = 9.4
PANEL_TITLE_SIZE = 8.7

STAT_SIZE = 6.9
CHANGE_SIZE = 6.8

AXIS_LABEL_SIZE = 7.6
TICK_SIZE = 6.8


# =============================================================================
# ERROR HELPER
# =============================================================================

def fail(message: str) -> None:
    """Stop execution when frozen-data validation fails."""
    raise RuntimeError(message)


# =============================================================================
# FORMAT HELPERS
# =============================================================================

def format_p_value(p_value: float) -> str:
    """Format statistical significance for figure annotation."""

    if p_value < 0.001:
        return "P < 0.001"

    return f"P = {p_value:.3f}"


def trend_dimension(metric: str) -> str:
    """Translate display metric to frozen trend-table dimension."""

    if metric == "Night":
        return "NIGHT"

    return metric


def get_trend_row(
    trends: pd.DataFrame,
    metric: str,
) -> pd.Series:
    """Retrieve exactly one frozen trend-statistics row."""

    dimension = trend_dimension(metric)

    rows = trends.loc[
        trends["dimension"] == dimension
    ]

    if len(rows) != 1:
        fail(
            f"{metric}: expected exactly one trend row "
            f"for dimension {dimension}; found {len(rows)}."
        )

    return rows.iloc[0]


# =============================================================================
# INPUT VALIDATION
# =============================================================================

def validate_inputs(
    source: pd.DataFrame,
    trends: pd.DataFrame,
) -> dict:
    """
    Validate frozen Step-50 Figure-1 inputs.

    Step 51 is a presentation layer and must never silently alter
    the frozen scientific results.
    """

    qa = {
        "step": "51A",
        "figure": "Figure 1",
        "purpose": "publication presentation only",
        "scientific_recalculation": False,
        "status": "PASS",
        "checks": {},
    }

    required_source_columns = {
        "figure_id",
        "year",
        "metric",
        "display_name",
        "annual_source_column",
        "cities",
        "observed_europe_city_mean_c",
        "fitted_step44_c",
        "slope_c_per_decade",
        "hac_ci_low_c_per_decade",
        "hac_ci_high_c_per_decade",
        "hac_p_value",
        "fitted_change_1991_2025_c",
    }

    required_trend_columns = {
        "dimension",
        "n_years",
        "slope_c_per_decade",
        "hac_ci_low_c_per_decade",
        "hac_ci_high_c_per_decade",
        "hac_p_value",
        "fitted_1991_c",
        "fitted_2025_c",
        "fitted_change_1991_2025_c",
    }

    missing_source_columns = sorted(
        required_source_columns - set(source.columns)
    )

    missing_trend_columns = sorted(
        required_trend_columns - set(trends.columns)
    )

    if missing_source_columns:
        fail(
            "Missing required Figure-1 source columns:\n"
            + "\n".join(missing_source_columns)
        )

    if missing_trend_columns:
        fail(
            "Missing required Figure-1 trend columns:\n"
            + "\n".join(missing_trend_columns)
        )

    # -------------------------------------------------------------------------
    # Table size
    # -------------------------------------------------------------------------

    qa["checks"]["source_rows"] = int(len(source))
    qa["checks"]["trend_rows"] = int(len(trends))

    if len(source) != EXPECTED_SOURCE_ROWS:
        fail(
            f"Expected {EXPECTED_SOURCE_ROWS} source rows; "
            f"found {len(source)}."
        )

    if len(trends) != EXPECTED_TREND_ROWS:
        fail(
            f"Expected {EXPECTED_TREND_ROWS} trend rows; "
            f"found {len(trends)}."
        )

    # -------------------------------------------------------------------------
    # Missing values
    # -------------------------------------------------------------------------

    source_missing = int(
        source.isna().sum().sum()
    )

    trends_missing = int(
        trends.isna().sum().sum()
    )

    qa["checks"]["source_missing_values"] = source_missing
    qa["checks"]["trend_missing_values"] = trends_missing

    if source_missing != 0:
        fail(
            f"Frozen Figure-1 source contains "
            f"{source_missing} missing values."
        )

    if trends_missing != 0:
        fail(
            f"Frozen trend table contains "
            f"{trends_missing} missing values."
        )

    # -------------------------------------------------------------------------
    # Metric identities
    # -------------------------------------------------------------------------

    source_metrics = set(
        source["metric"].unique()
    )

    if source_metrics != set(METRIC_ORDER):
        fail(
            "Unexpected Figure-1 metrics: "
            f"{sorted(source_metrics)}"
        )

    trend_dimensions = set(
        trends["dimension"].unique()
    )

    expected_dimensions = {
        "UTCI",
        "T2M",
        "NIGHT",
    }

    if trend_dimensions != expected_dimensions:
        fail(
            "Unexpected frozen trend dimensions: "
            f"{sorted(trend_dimensions)}"
        )

    # -------------------------------------------------------------------------
    # Metric-specific checks
    # -------------------------------------------------------------------------

    for metric in METRIC_ORDER:

        metric_data = (
            source.loc[
                source["metric"] == metric
            ]
            .sort_values("year")
            .copy()
        )

        if len(metric_data) != 35:
            fail(
                f"{metric}: expected 35 annual rows; "
                f"found {len(metric_data)}."
            )

        years = (
            metric_data["year"]
            .astype(int)
            .tolist()
        )

        if years != EXPECTED_YEARS:
            fail(
                f"{metric}: annual sequence is not exactly "
                "1991–2025."
            )

        if not (
            metric_data["cities"] == EXPECTED_CITIES
        ).all():
            fail(
                f"{metric}: city count is not consistently "
                f"{EXPECTED_CITIES:,}."
            )

        trend = get_trend_row(
            trends,
            metric,
        )

        comparisons = {
            "slope_c_per_decade": (
                float(
                    metric_data[
                        "slope_c_per_decade"
                    ].iloc[0]
                ),
                float(
                    trend[
                        "slope_c_per_decade"
                    ]
                ),
            ),
            "hac_ci_low_c_per_decade": (
                float(
                    metric_data[
                        "hac_ci_low_c_per_decade"
                    ].iloc[0]
                ),
                float(
                    trend[
                        "hac_ci_low_c_per_decade"
                    ]
                ),
            ),
            "hac_ci_high_c_per_decade": (
                float(
                    metric_data[
                        "hac_ci_high_c_per_decade"
                    ].iloc[0]
                ),
                float(
                    trend[
                        "hac_ci_high_c_per_decade"
                    ]
                ),
            ),
            "hac_p_value": (
                float(
                    metric_data[
                        "hac_p_value"
                    ].iloc[0]
                ),
                float(
                    trend[
                        "hac_p_value"
                    ]
                ),
            ),
            "fitted_change_1991_2025_c": (
                float(
                    metric_data[
                        "fitted_change_1991_2025_c"
                    ].iloc[0]
                ),
                float(
                    trend[
                        "fitted_change_1991_2025_c"
                    ]
                ),
            ),
        }

        for variable, values in comparisons.items():

            source_value = values[0]
            trend_value = values[1]

            if not np.isclose(
                source_value,
                trend_value,
                rtol=1e-10,
                atol=1e-12,
            ):
                fail(
                    f"{metric}: frozen Step-50 mismatch for "
                    f"{variable}: "
                    f"{source_value} versus {trend_value}."
                )

        qa["checks"][metric] = {
            "years": 35,
            "cities": EXPECTED_CITIES,
            "slope_c_per_decade": float(
                trend["slope_c_per_decade"]
            ),
            "hac_ci_low_c_per_decade": float(
                trend["hac_ci_low_c_per_decade"]
            ),
            "hac_ci_high_c_per_decade": float(
                trend["hac_ci_high_c_per_decade"]
            ),
            "hac_p_value": float(
                trend["hac_p_value"]
            ),
            "fitted_change_1991_2025_c": float(
                trend["fitted_change_1991_2025_c"]
            ),
        }

    return qa


# =============================================================================
# FIGURE BUILDING
# =============================================================================

def build_figure(
    source: pd.DataFrame,
    trends: pd.DataFrame,
):
    """
    Build publication Figure 1.

    No scientific quantity is calculated here.
    """

    set_publication_style()

    # =========================================================================
    # JOURNAL-SCALE CANVAS
    # =========================================================================

    fig, axes = plt.subplots(
        nrows=1,
        ncols=3,
        figsize=(
            FIGURE_WIDTH,
            FIGURE_HEIGHT,
        ),
        constrained_layout=False,
    )

    # More vertical breathing room than the previous version.
    fig.subplots_adjust(
        left=0.075,
        right=0.992,
        bottom=0.175,
        top=0.755,
        wspace=0.30,
    )

    # =========================================================================
    # PANELS
    # =========================================================================

    for ax, metric in zip(
        axes,
        METRIC_ORDER,
    ):

        metric_data = (
            source.loc[
                source["metric"] == metric
            ]
            .sort_values("year")
            .copy()
        )

        trend = get_trend_row(
            trends,
            metric,
        )

        color = METRIC_COLORS[
            metric
        ]

        years = (
            metric_data["year"]
            .to_numpy()
        )

        observed = (
            metric_data[
                "observed_europe_city_mean_c"
            ]
            .to_numpy()
        )

        fitted = (
            metric_data[
                "fitted_step44_c"
            ]
            .to_numpy()
        )

        # =====================================================================
        # DISPLAY LIMITS FIRST
        # =====================================================================

        data_min = float(
            np.nanmin(
                np.concatenate(
                    [
                        observed,
                        fitted,
                    ]
                )
            )
        )

        data_max = float(
            np.nanmax(
                np.concatenate(
                    [
                        observed,
                        fitted,
                    ]
                )
            )
        )

        span = data_max - data_min

        if span <= 0:
            span = 1.0

        # Extra upper headroom deliberately reserved for statistics.
        lower_limit = (
            data_min - 0.10 * span
        )

        upper_limit = (
            data_max + 0.40 * span
        )

        ax.set_ylim(
            lower_limit,
            upper_limit,
        )

        # =====================================================================
        # ANNUAL OBSERVATIONS
        # =====================================================================

        ax.plot(
            years,
            observed,
            color=color,
            linewidth=OBSERVED_LINEWIDTH,
            alpha=0.72,
            marker="o",
            markersize=MARKER_SIZE,
            markerfacecolor="white",
            markeredgecolor=color,
            markeredgewidth=0.70,
            zorder=3,
        )

        # =====================================================================
        # FROZEN STEP-44 TREND
        # =====================================================================

        ax.plot(
            years,
            fitted,
            color=color,
            linewidth=TREND_LINEWIDTH,
            alpha=1.0,
            zorder=4,
        )

        # =====================================================================
        # CLEAN AXIS
        # =====================================================================

        clean_axis(
            ax,
            grid_y=True,
            grid_x=False,
        )

        ax.set_xlim(
            1990.3,
            2025.7,
        )

        ax.set_xticks(
            YEAR_TICKS
        )

        ax.tick_params(
            axis="both",
            labelsize=TICK_SIZE,
        )

        ax.set_xlabel(
            "Year",
            fontsize=AXIS_LABEL_SIZE,
        )

        ax.set_ylabel(
            "European city mean (°C)",
            fontsize=AXIS_LABEL_SIZE,
        )

        # =====================================================================
        # PANEL LETTER
        #
        # Positioned independently from the title.
        # =====================================================================

        ax.text(
            -0.145,
            1.075,
            PANEL_LETTERS[metric],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=PANEL_LETTER_SIZE,
            fontweight="bold",
            color=NEUTRAL_DARK,
            clip_on=False,
        )

        # =====================================================================
        # PANEL TITLE
        # =====================================================================

        ax.text(
            0.0,
            1.075,
            DISPLAY_TITLES[metric],
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=PANEL_TITLE_SIZE,
            fontweight="semibold",
            color=NEUTRAL_DARK,
            clip_on=False,
        )

        # Short metric-color identifier beneath the panel title.
        ax.plot(
            [0.0, 0.055],
            [1.035, 1.035],
            transform=ax.transAxes,
            color=color,
            linewidth=3.0,
            solid_capstyle="round",
            clip_on=False,
        )

        # =====================================================================
        # FROZEN TREND STATISTICS
        # =====================================================================

        slope = float(
            trend["slope_c_per_decade"]
        )

        ci_low = float(
            trend["hac_ci_low_c_per_decade"]
        )

        ci_high = float(
            trend["hac_ci_high_c_per_decade"]
        )

        p_value = float(
            trend["hac_p_value"]
        )

        fitted_change = float(
            trend[
                "fitted_change_1991_2025_c"
            ]
        )

        # Reader-facing unit.
        # Avoid superscript characters and mathtext entirely.
        annotation = (
            f"+{slope:.2f} °C/decade\n"
            f"HAC 95% CI {ci_low:.2f}–{ci_high:.2f}\n"
            f"{format_p_value(p_value)}"
        )

        # Statistics are placed in the reserved upper-left plotting space.
        # No opaque box is used: less visual weight and cleaner hierarchy.
        ax.text(
            0.035,
            0.955,
            annotation,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=STAT_SIZE,
            color=NEUTRAL_DARK,
            linespacing=1.22,
            zorder=10,
        )

        # =====================================================================
        # FITTED TOTAL CHANGE
        # =====================================================================

        ax.text(
            0.965,
            0.045,
            (
                "Fitted change 1991–2025\n"
                f"+{fitted_change:.2f} °C"
            ),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=CHANGE_SIZE,
            color=NEUTRAL_MID,
            linespacing=1.18,
            zorder=8,
        )

    # =========================================================================
    # FIGURE-LEVEL HEADING
    # =========================================================================

    fig.text(
        0.075,
        0.955,
        "European urban heat trends, 1991–2025",
        ha="left",
        va="top",
        fontsize=FIGURE_TITLE_SIZE,
        fontweight="semibold",
        color=NEUTRAL_DARK,
    )

    fig.text(
        0.075,
        0.900,
        (
            "Annual mean across 1,100 European cities · "
            "June–August · 35-year record"
        ),
        ha="left",
        va="top",
        fontsize=FIGURE_SUBTITLE_SIZE,
        color=NEUTRAL_MID,
    )

    return fig


# =============================================================================
# CAPTION
# =============================================================================

def build_caption(
    trends: pd.DataFrame,
) -> str:
    """Build manuscript caption directly from frozen trend statistics."""

    utci = get_trend_row(
        trends,
        "UTCI",
    )

    t2m = get_trend_row(
        trends,
        "T2M",
    )

    night = get_trend_row(
        trends,
        "Night",
    )

    caption = (
        "Figure 1. Long-term evolution of European urban heat metrics "
        "from 1991 to 2025. Annual values represent the mean across "
        "1,100 European cities for (a) UTCI P95, "
        "(b) 2 m air-temperature P95, and "
        "(c) nighttime 2 m air-temperature P95 during June–August. "
        "Thin coloured lines and open circles show annual European "
        "city means, while thick lines show the frozen linear fits "
        "from Step 44. "

        f"The estimated UTCI trend was "
        f"+{utci['slope_c_per_decade']:.2f} °C per decade "
        f"(HAC 95% CI "
        f"{utci['hac_ci_low_c_per_decade']:.2f}–"
        f"{utci['hac_ci_high_c_per_decade']:.2f}); "

        f"the 2 m air-temperature trend was "
        f"+{t2m['slope_c_per_decade']:.2f} °C per decade "
        f"(HAC 95% CI "
        f"{t2m['hac_ci_low_c_per_decade']:.2f}–"
        f"{t2m['hac_ci_high_c_per_decade']:.2f}); "

        f"and the nighttime air-temperature trend was "
        f"+{night['slope_c_per_decade']:.2f} °C per decade "
        f"(HAC 95% CI "
        f"{night['hac_ci_low_c_per_decade']:.2f}–"
        f"{night['hac_ci_high_c_per_decade']:.2f}). "

        "The corresponding fitted changes between 1991 and 2025 were "

        f"+{utci['fitted_change_1991_2025_c']:.2f} °C for UTCI, "

        f"+{t2m['fitted_change_1991_2025_c']:.2f} °C for 2 m air "
        "temperature, and "

        f"+{night['fitted_change_1991_2025_c']:.2f} °C for nighttime "
        "air temperature. "

        "Confidence intervals are based on "
        "heteroskedasticity- and autocorrelation-consistent "
        "standard errors."
    )

    return caption


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 96)
    print("ORBIDENSE / HEAT MODELING")
    print("STEP 51A — PUBLICATION FIGURE 1")
    print("=" * 96)

    # =========================================================================
    # CREATE OUTPUT DIRECTORIES
    # =========================================================================

    for directory in [
        FIGURE_DIR,
        SOURCE_DIR,
        CAPTION_DIR,
        QA_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =========================================================================
    # VERIFY INPUT FILES
    # =========================================================================

    if not SOURCE_FILE.exists():
        fail(
            "Frozen Figure-1 source file does not exist:\n"
            f"{SOURCE_FILE}"
        )

    if not TREND_FILE.exists():
        fail(
            "Frozen Figure-1 trend-statistics file does not exist:\n"
            f"{TREND_FILE}"
        )

    # =========================================================================
    # LOAD FROZEN SCIENCE
    # =========================================================================

    source = pd.read_parquet(
        SOURCE_FILE
    )

    trends = pd.read_parquet(
        TREND_FILE
    )

    print("\nFrozen source:")
    print(SOURCE_FILE)
    print(f"Rows: {len(source):,}")

    print("\nFrozen trend statistics:")
    print(TREND_FILE)
    print(f"Rows: {len(trends):,}")

    # =========================================================================
    # SCIENTIFIC / STRUCTURAL QA
    # =========================================================================

    qa = validate_inputs(
        source,
        trends,
    )

    print("\nFrozen scientific QA: PASS")

    # =========================================================================
    # COPY EXACT FROZEN TABLES INTO PUBLICATION PACKAGE
    # =========================================================================

    source.to_parquet(
        PUBLICATION_SOURCE,
        index=False,
    )

    trends.to_parquet(
        PUBLICATION_TRENDS,
        index=False,
    )

    # =========================================================================
    # BUILD FIGURE
    # =========================================================================

    fig = build_figure(
        source,
        trends,
    )

    # =========================================================================
    # EXPORT
    # =========================================================================

    png_path, pdf_path = export_figure(
        fig,
        OUTPUT_BASE,
        png_dpi=600,
    )

    plt.close(fig)

    # =========================================================================
    # CAPTION
    # =========================================================================

    caption = build_caption(
        trends
    )

    CAPTION_FILE.write_text(
        caption,
        encoding="utf-8",
    )

    # =========================================================================
    # QA MANIFEST
    # =========================================================================

    qa["outputs"] = {
        "png": str(png_path),
        "pdf": str(pdf_path),
        "source_table": str(PUBLICATION_SOURCE),
        "trend_statistics": str(PUBLICATION_TRENDS),
        "caption": str(CAPTION_FILE),
    }

    qa["presentation"] = {
        "figure_width_inches": FIGURE_WIDTH,
        "figure_height_inches": FIGURE_HEIGHT,
        "png_dpi": 600,
        "panels": 3,
        "metric_order": METRIC_ORDER,
        "year_ticks": YEAR_TICKS,
        "scientific_recalculation": False,
        "trend_unit_rendering": "°C/decade",
        "unicode_superscript_minus_used": False,
        "mathtext_required_for_trend_unit": False,
        "panel_titles_separated_from_panel_letters": True,
        "statistics_box_removed": True,
        "extra_upper_annotation_space": True,
        "publication_layout_version": "51A-v2",
    }

    QA_FILE.write_text(
        json.dumps(
            qa,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # =========================================================================
    # CONSOLE REPORT
    # =========================================================================

    print("\n" + "=" * 96)
    print("STEP 51A — PASS")
    print("=" * 96)

    print("\nPUBLICATION FIGURE 1 CREATED")

    print("\nPNG:")
    print(png_path)

    print("\nVECTOR PDF:")
    print(pdf_path)

    print("\nSOURCE TABLE:")
    print(PUBLICATION_SOURCE)

    print("\nTREND STATISTICS:")
    print(PUBLICATION_TRENDS)

    print("\nCAPTION:")
    print(CAPTION_FILE)

    print("\nQA:")
    print(QA_FILE)

    print("\nFROZEN RESULTS USED:")

    for metric in METRIC_ORDER:

        trend = get_trend_row(
            trends,
            metric,
        )

        print(
            f"{metric:>6} | "
            f"+{trend['slope_c_per_decade']:.3f} °C/decade | "
            f"HAC 95% CI "
            f"{trend['hac_ci_low_c_per_decade']:.3f}–"
            f"{trend['hac_ci_high_c_per_decade']:.3f} | "
            f"1991–2025 fitted change "
            f"+{trend['fitted_change_1991_2025_c']:.3f} °C"
        )

    print("\nNo scientific quantities were recalculated.")
    print("Publication typography/layout updated only.")
    print("READY FOR VISUAL INSPECTION OF PUBLICATION FIGURE 1")


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()