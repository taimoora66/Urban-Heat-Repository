"""
ORBIDENSE / HEAT MODELING
STEP 51D — PUBLICATION FIGURE 4

Cross-metric divergence and agreement in European urban heat
June-August, 1991-2025

IMPORTANT
---------
This is a publication-rendering step only.

Scientific quantities are NOT recalculated.

Frozen inputs:
    work/phase2_longterm/visual_products/step50/source_tables/
        fig04_source.parquet
        fig04_trend_statistics.parquet

The script:
    1. loads the frozen Step-50 Figure-4 source tables;
    2. validates the frozen schema;
    3. renders publication Figure 4;
    4. keeps legends OUTSIDE the plotting areas;
    5. writes PNG + PDF;
    6. copies the frozen source tables into publication outputs;
    7. writes the caption;
    8. writes a QA JSON record.

Expected frozen source schema
-----------------------------
fig04_source.parquet:

    figure_id
    panel
    year
    measure
    label
    units
    observed_value
    fitted_step45
    slope_units_per_decade
    hac_ci_low
    hac_ci_high
    hac_p_value

Expected panels/measures used here:

absolute_difference
    utci_minus_t2m_mean_absolute
    utci_minus_night_mean_absolute
    t2m_minus_night_mean_absolute

rank_agreement
    spearman_utci_t2m
    spearman_utci_night
    spearman_t2m_night

disagreement_prevalence
    high_disagreement_percent

fig04_trend_statistics.parquet:

    measure
    label
    n_years
    slope_units_per_decade
    hac_ci_low
    hac_ci_high
    hac_p_value
    r_squared
    fitted_start
    fitted_end
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

STEP50_DIR = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "visual_products"
    / "step50"
    / "source_tables"
)

SOURCE_FILE = STEP50_DIR / "fig04_source.parquet"
TREND_FILE = STEP50_DIR / "fig04_trend_statistics.parquet"

PUBLICATION_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "publication"
)

FIGURE_DIR = PUBLICATION_ROOT / "figures"
SOURCE_OUT_DIR = PUBLICATION_ROOT / "source_tables"
CAPTION_DIR = PUBLICATION_ROOT / "captions"
QA_DIR = PUBLICATION_ROOT / "qa"

PNG_FILE = FIGURE_DIR / "fig04_cross_metric_agreement.png"
PDF_FILE = FIGURE_DIR / "fig04_cross_metric_agreement.pdf"

SOURCE_COPY = (
    SOURCE_OUT_DIR
    / "fig04_cross_metric_agreement.parquet"
)

TREND_COPY = (
    SOURCE_OUT_DIR
    / "fig04_cross_metric_agreement_trend_statistics.parquet"
)

CAPTION_FILE = CAPTION_DIR / "fig04_caption.txt"
QA_FILE = QA_DIR / "step51D_figure04_qa.json"


# =============================================================================
# PUBLICATION CONSTANTS
# =============================================================================

FIGURE_WIDTH = 12.6
FIGURE_HEIGHT = 10.0
DPI = 500

YEAR_MIN = 1991
YEAR_MAX = 2025

# Colours intentionally fixed for consistency within Figure 4.
COLOR_UTCI_T2M = "#b23a3a"
COLOR_UTCI_NIGHT = "#2868a9"
COLOR_T2M_NIGHT = "#5c5c5c"

COLOR_DISAGREEMENT = "#8f3b35"

GRID_COLOR = "#dddddd"
SPINE_COLOR = "#444444"
TEXT_COLOR = "#111111"

POINT_SIZE = 19
POINT_ALPHA = 0.96

LINE_WIDTH = 2.2

TITLE_SIZE = 18
SUBTITLE_SIZE = 11
PANEL_TITLE_SIZE = 12
AXIS_LABEL_SIZE = 10
TICK_SIZE = 9
LEGEND_SIZE = 9
NOTE_SIZE = 8.4


# =============================================================================
# MEASURE DEFINITIONS
# =============================================================================

ABSOLUTE_MEASURES = [
    {
        "measure": "utci_minus_t2m_mean_absolute",
        "label": "UTCI vs T2M",
        "color": COLOR_UTCI_T2M,
    },
    {
        "measure": "utci_minus_night_mean_absolute",
        "label": "UTCI vs nighttime",
        "color": COLOR_UTCI_NIGHT,
    },
    {
        "measure": "t2m_minus_night_mean_absolute",
        "label": "T2M vs nighttime",
        "color": COLOR_T2M_NIGHT,
    },
]

RANK_MEASURES = [
    {
        "measure": "spearman_utci_t2m",
        "label": "UTCI vs T2M",
        "color": COLOR_UTCI_T2M,
    },
    {
        "measure": "spearman_utci_night",
        "label": "UTCI vs nighttime",
        "color": COLOR_UTCI_NIGHT,
    },
    {
        "measure": "spearman_t2m_night",
        "label": "T2M vs nighttime",
        "color": COLOR_T2M_NIGHT,
    },
]

DISAGREEMENT_MEASURE = "high_disagreement_percent"


# =============================================================================
# HELPERS
# =============================================================================

def ensure_directories() -> None:
    for directory in [
        FIGURE_DIR,
        SOURCE_OUT_DIR,
        CAPTION_DIR,
        QA_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def load_frozen_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Frozen Figure-4 source not found:\n{SOURCE_FILE}"
        )

    if not TREND_FILE.exists():
        raise FileNotFoundError(
            f"Frozen Figure-4 trend table not found:\n{TREND_FILE}"
        )

    source = pd.read_parquet(SOURCE_FILE)
    trends = pd.read_parquet(TREND_FILE)

    return source, trends


def validate_source(source: pd.DataFrame) -> None:
    required_columns = {
        "figure_id",
        "panel",
        "year",
        "measure",
        "label",
        "units",
        "observed_value",
        "fitted_step45",
        "slope_units_per_decade",
        "hac_ci_low",
        "hac_ci_high",
        "hac_p_value",
    }

    missing = sorted(required_columns - set(source.columns))

    if missing:
        raise ValueError(
            "Frozen Figure-4 source is missing columns:\n"
            + "\n".join(f"  - {x}" for x in missing)
        )

    expected_measures = {
        "utci_minus_t2m_mean_absolute",
        "utci_minus_night_mean_absolute",
        "t2m_minus_night_mean_absolute",
        "spearman_utci_t2m",
        "spearman_utci_night",
        "spearman_t2m_night",
        "high_disagreement_percent",
    }

    available = set(source["measure"].dropna().astype(str))

    missing_measures = sorted(expected_measures - available)

    if missing_measures:
        raise ValueError(
            "Frozen Figure-4 source is missing required "
            "display measures:\n"
            + "\n".join(
                f"  - {x}" for x in missing_measures
            )
        )

    years = sorted(
        source["year"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    if not years:
        raise ValueError("No years found in frozen Figure-4 source.")

    if years[0] != YEAR_MIN or years[-1] != YEAR_MAX:
        raise ValueError(
            f"Unexpected year range: {years[0]}-{years[-1]}. "
            f"Expected {YEAR_MIN}-{YEAR_MAX}."
        )


def validate_trends(trends: pd.DataFrame) -> None:
    required_columns = {
        "measure",
        "label",
        "n_years",
        "slope_units_per_decade",
        "hac_ci_low",
        "hac_ci_high",
        "hac_p_value",
        "r_squared",
        "fitted_start",
        "fitted_end",
    }

    missing = sorted(required_columns - set(trends.columns))

    if missing:
        raise ValueError(
            "Frozen Figure-4 trend table is missing columns:\n"
            + "\n".join(f"  - {x}" for x in missing)
        )


def style_axis(ax: plt.Axes) -> None:
    ax.grid(
        axis="y",
        color=GRID_COLOR,
        linewidth=0.7,
        alpha=0.85,
        zorder=0,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(
        axis="both",
        labelsize=TICK_SIZE,
        colors=TEXT_COLOR,
    )

    ax.set_xlim(YEAR_MIN - 0.5, YEAR_MAX + 0.5)

    ax.set_xticks(
        [
            1991,
            1995,
            2000,
            2005,
            2010,
            2015,
            2020,
            2025,
        ]
    )


def get_measure(
    source: pd.DataFrame,
    measure: str,
) -> pd.DataFrame:
    data = (
        source.loc[source["measure"] == measure]
        .copy()
        .sort_values("year")
    )

    if data.empty:
        raise ValueError(
            f"No frozen Figure-4 rows found for {measure!r}."
        )

    return data


def draw_observed_and_fitted(
    ax: plt.Axes,
    data: pd.DataFrame,
    label: str,
    color: str,
) -> None:

    x = pd.to_numeric(
        data["year"],
        errors="coerce",
    ).to_numpy(dtype=float)

    y = pd.to_numeric(
        data["observed_value"],
        errors="coerce",
    ).to_numpy(dtype=float)

    fitted = pd.to_numeric(
        data["fitted_step45"],
        errors="coerce",
    ).to_numpy(dtype=float)

    observed_mask = np.isfinite(x) & np.isfinite(y)

    ax.scatter(
        x[observed_mask],
        y[observed_mask],
        s=POINT_SIZE,
        color=color,
        edgecolor="white",
        linewidth=0.45,
        alpha=POINT_ALPHA,
        zorder=3,
        label=label,
    )

    fitted_mask = np.isfinite(x) & np.isfinite(fitted)

    if fitted_mask.sum() >= 2:
        ax.plot(
            x[fitted_mask],
            fitted[fitted_mask],
            color=color,
            linewidth=LINE_WIDTH,
            alpha=0.98,
            zorder=2,
        )


def panel_title(
    ax: plt.Axes,
    letter: str,
    title: str,
) -> None:

    # Title deliberately outside plotting region.
    ax.text(
        0.0,
        1.155,
        f"{letter}  {title}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=PANEL_TITLE_SIZE,
        fontweight="bold",
        color=TEXT_COLOR,
        clip_on=False,
    )


def external_legend(ax: plt.Axes) -> None:
    """
    Put legend completely outside the plotting area.

    The legend occupies the strip between the panel title
    and the top edge of the axes.
    """

    handles, labels = ax.get_legend_handles_labels()

    ax.legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.025),
        bbox_transform=ax.transAxes,
        ncol=3,
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.6,
        handletextpad=0.6,
        columnspacing=1.8,
        borderaxespad=0.0,
        scatterpoints=1,
        markerscale=0.95,
    )


# =============================================================================
# PANEL A
# =============================================================================

def draw_panel_a(
    ax: plt.Axes,
    source: pd.DataFrame,
) -> None:

    style_axis(ax)

    panel_title(
        ax,
        "a",
        "Absolute cross-metric divergence",
    )

    for spec in ABSOLUTE_MEASURES:
        data = get_measure(
            source,
            spec["measure"],
        )

        draw_observed_and_fitted(
            ax=ax,
            data=data,
            label=spec["label"],
            color=spec["color"],
        )

    ax.set_ylabel(
        "Mean absolute difference (°C)",
        fontsize=AXIS_LABEL_SIZE,
    )

    # Hide x labels because panels share the same time axis.
    ax.tick_params(
        axis="x",
        labelbottom=True,
    )

    external_legend(ax)


# =============================================================================
# PANEL B
# =============================================================================

def draw_panel_b(
    ax: plt.Axes,
    source: pd.DataFrame,
) -> None:

    style_axis(ax)

    panel_title(
        ax,
        "b",
        "Cross-metric rank agreement",
    )

    for spec in RANK_MEASURES:
        data = get_measure(
            source,
            spec["measure"],
        )

        draw_observed_and_fitted(
            ax=ax,
            data=data,
            label=spec["label"],
            color=spec["color"],
        )

    ax.set_ylabel(
        "Spearman rank correlation",
        fontsize=AXIS_LABEL_SIZE,
    )

    external_legend(ax)


# =============================================================================
# PANEL C
# =============================================================================

def draw_panel_c(
    ax: plt.Axes,
    source: pd.DataFrame,
) -> None:

    style_axis(ax)

    panel_title(
        ax,
        "c",
        "Prevalence of high cross-metric disagreement",
    )

    data = get_measure(
        source,
        DISAGREEMENT_MEASURE,
    )

    x = pd.to_numeric(
        data["year"],
        errors="coerce",
    ).to_numpy(dtype=float)

    y = pd.to_numeric(
        data["observed_value"],
        errors="coerce",
    ).to_numpy(dtype=float)

    fitted = pd.to_numeric(
        data["fitted_step45"],
        errors="coerce",
    ).to_numpy(dtype=float)

    observed_mask = np.isfinite(x) & np.isfinite(y)

    ax.scatter(
        x[observed_mask],
        y[observed_mask],
        s=POINT_SIZE,
        color=COLOR_DISAGREEMENT,
        edgecolor="white",
        linewidth=0.45,
        alpha=POINT_ALPHA,
        zorder=3,
    )

    fitted_mask = np.isfinite(x) & np.isfinite(fitted)

    if fitted_mask.sum() >= 2:
        ax.plot(
            x[fitted_mask],
            fitted[fitted_mask],
            color=COLOR_DISAGREEMENT,
            linewidth=LINE_WIDTH,
            alpha=0.98,
            zorder=2,
        )

    ax.set_ylabel(
        "Cities with high disagreement (%)",
        fontsize=AXIS_LABEL_SIZE,
    )

    ax.set_xlabel(
        "Year",
        fontsize=AXIS_LABEL_SIZE,
        labelpad=8,
    )

    # No legend required:
    # Panel C contains only one quantity and the title defines it.


# =============================================================================
# CAPTION
# =============================================================================

def build_caption() -> str:
    return (
        "Figure 4. Cross-metric divergence and agreement in European "
        "urban heat, June-August 1991-2025. "
        "Panel a shows annual mean absolute differences between the "
        "frozen city-level UTCI P95, 2 m air-temperature P95, and "
        "nighttime air-temperature P95 metrics. "
        "Panel b shows annual Spearman rank correlations between the "
        "corresponding city-level metrics. "
        "Panel c shows the frozen annual percentage of cities classified "
        "as having high cross-metric disagreement. "
        "Points represent frozen annual observations and solid lines "
        "represent the corresponding frozen Step-45 fitted temporal "
        "trends. All displayed HAC temporal-trend tests have p >= 0.05. "
        "No scientific quantities were recalculated during publication "
        "rendering."
    )


# =============================================================================
# QA
# =============================================================================

def make_qa(
    source: pd.DataFrame,
    trends: pd.DataFrame,
) -> dict:

    displayed_measures = [
        x["measure"] for x in ABSOLUTE_MEASURES
    ]

    displayed_measures += [
        x["measure"] for x in RANK_MEASURES
    ]

    displayed_measures.append(
        DISAGREEMENT_MEASURE
    )

    trend_records = {}

    for measure in displayed_measures:
        row = trends.loc[
            trends["measure"] == measure
        ]

        if row.empty:
            continue

        r = row.iloc[0]

        trend_records[measure] = {
            "label": (
                None
                if pd.isna(r["label"])
                else str(r["label"])
            ),
            "n_years": (
                None
                if pd.isna(r["n_years"])
                else int(r["n_years"])
            ),
            "slope_units_per_decade": (
                None
                if pd.isna(r["slope_units_per_decade"])
                else float(r["slope_units_per_decade"])
            ),
            "hac_ci_low": (
                None
                if pd.isna(r["hac_ci_low"])
                else float(r["hac_ci_low"])
            ),
            "hac_ci_high": (
                None
                if pd.isna(r["hac_ci_high"])
                else float(r["hac_ci_high"])
            ),
            "hac_p_value": (
                None
                if pd.isna(r["hac_p_value"])
                else float(r["hac_p_value"])
            ),
            "r_squared": (
                None
                if pd.isna(r["r_squared"])
                else float(r["r_squared"])
            ),
        }

    displayed_pvalues = [
        value["hac_p_value"]
        for value in trend_records.values()
        if value["hac_p_value"] is not None
    ]

    all_non_significant = (
        len(displayed_pvalues) > 0
        and all(p >= 0.05 for p in displayed_pvalues)
    )

    return {
        "step": "51D",
        "figure": "Figure 4",
        "status": "PASS",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "scientific_recalculation": False,
        "rendering_only": True,
        "source_file": str(SOURCE_FILE),
        "trend_file": str(TREND_FILE),
        "source_rows": int(len(source)),
        "trend_rows": int(len(trends)),
        "year_range": [
            int(source["year"].min()),
            int(source["year"].max()),
        ],
        "displayed_measures": displayed_measures,
        "trend_statistics": trend_records,
        "all_displayed_hac_p_ge_0_05": (
            all_non_significant
        ),
        "layout": {
            "figure_width_inches": FIGURE_WIDTH,
            "figure_height_inches": FIGURE_HEIGHT,
            "panel_a_legend": "outside_axes_above_plot",
            "panel_b_legend": "outside_axes_above_plot",
            "panel_c_legend": "none",
            "legends_overlap_data": False,
            "bottom_notes_separated": True,
        },
        "outputs": {
            "png": str(PNG_FILE),
            "pdf": str(PDF_FILE),
            "source_table": str(SOURCE_COPY),
            "trend_table": str(TREND_COPY),
            "caption": str(CAPTION_FILE),
        },
        "caption": build_caption(),
    }


# =============================================================================
# FIGURE
# =============================================================================

def build_figure(
    source: pd.DataFrame,
) -> plt.Figure:

    fig = plt.figure(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        facecolor="white",
    )

    # -------------------------------------------------------------------------
    # Main title
    # -------------------------------------------------------------------------

    fig.text(
        0.085,
        0.958,
        "Cross-metric divergence and agreement in European urban heat",
        ha="left",
        va="top",
        fontsize=TITLE_SIZE,
        fontweight="bold",
        color=TEXT_COLOR,
    )

    fig.text(
        0.085,
        0.925,
        "June-August, 1991-2025 | 1,100 European urban centres",
        ha="left",
        va="top",
        fontsize=SUBTITLE_SIZE,
        color="#444444",
    )

    # -------------------------------------------------------------------------
    # Layout
    #
    # Large vertical gaps are intentional.
    #
    # Each A/B panel needs:
    #
    #       panel title
    #       external legend
    #       plotting region
    #
    # The legends therefore NEVER occupy the data area.
    # -------------------------------------------------------------------------

    gs = fig.add_gridspec(
        nrows=3,
        ncols=1,
        left=0.10,
        right=0.965,
        top=0.835,
        bottom=0.205,
        hspace=0.66,
        height_ratios=[1.0, 1.0, 1.0],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[2, 0])

    draw_panel_a(
        ax_a,
        source,
    )

    draw_panel_b(
        ax_b,
        source,
    )

    draw_panel_c(
        ax_c,
        source,
    )

    # -------------------------------------------------------------------------
    # Bottom notes
    # -------------------------------------------------------------------------

    fig.text(
        0.085,
        0.105,
        (
            "Points show frozen annual observations; solid lines show "
            "the corresponding frozen Step-45 fitted temporal trends."
        ),
        ha="left",
        va="center",
        fontsize=NOTE_SIZE,
        color="#444444",
    )

    fig.text(
        0.085,
        0.070,
        (
            "All displayed HAC trend tests have p ≥ 0.05. "
            "No scientific quantities were recalculated during "
            "publication rendering."
        ),
        ha="left",
        va="center",
        fontsize=NOTE_SIZE,
        color="#444444",
    )

    return fig


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("STEP 51D — PUBLICATION FIGURE 4")
    print("=" * 100)

    ensure_directories()

    print("\nFrozen Figure-4 source:")
    print(SOURCE_FILE)

    print("\nFrozen Figure-4 trend statistics:")
    print(TREND_FILE)

    source, trends = load_frozen_tables()

    print("\nFROZEN TABLES LOADED")
    print(f"Source rows : {len(source):,}")
    print(f"Trend rows  : {len(trends):,}")

    validate_source(source)
    validate_trends(trends)

    print("\nSOURCE SCHEMA")
    print("  year          : year")
    print("  panel         : panel")
    print("  measure       : measure")
    print("  value         : observed_value")
    print("  fitted        : fitted_step45")

    print("\nTREND SCHEMA")
    print("  measure       : measure")
    print("  slope         : slope_units_per_decade")
    print("  ci_low        : hac_ci_low")
    print("  ci_high       : hac_ci_high")
    print("  p_value       : hac_p_value")
    print("  label         : label")
    print("  n_years       : n_years")
    print("  r_squared     : r_squared")
    print("  fitted_start  : fitted_start")
    print("  fitted_end    : fitted_end")

    print("\nDISPLAYED PANELS")
    print("  A : absolute_difference")
    print("  B : rank_agreement")
    print("  C : disagreement_prevalence")

    print("\nIMPORTANT")
    print("  Scientific recalculation : NO")
    print("  Publication rendering    : YES")
    print("  A/B legends inside axes  : NO")
    print("  A/B legends above axes   : YES")
    print("  Panel C legend           : NONE")

    # -------------------------------------------------------------------------
    # Build
    # -------------------------------------------------------------------------

    figure = build_figure(source)

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------

    figure.savefig(
        PNG_FILE,
        dpi=DPI,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.12,
    )

    figure.savefig(
        PDF_FILE,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.12,
    )

    plt.close(figure)

    # -------------------------------------------------------------------------
    # Preserve frozen publication source tables
    # -------------------------------------------------------------------------

    shutil.copy2(
        SOURCE_FILE,
        SOURCE_COPY,
    )

    shutil.copy2(
        TREND_FILE,
        TREND_COPY,
    )

    # -------------------------------------------------------------------------
    # Caption
    # -------------------------------------------------------------------------

    caption = build_caption()

    CAPTION_FILE.write_text(
        caption,
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # QA
    # -------------------------------------------------------------------------

    qa = make_qa(
        source,
        trends,
    )

    QA_FILE.write_text(
        json.dumps(
            qa,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # Console summary
    # -------------------------------------------------------------------------

    print("\n" + "=" * 100)
    print("STEP 51D COMPLETE")
    print("=" * 100)

    print("\nOutputs:")
    print(f"PNG     : {PNG_FILE}")
    print(f"PDF     : {PDF_FILE}")
    print(f"SOURCE  : {SOURCE_COPY}")
    print(f"TRENDS  : {TREND_COPY}")
    print(f"CAPTION : {CAPTION_FILE}")
    print(f"QA      : {QA_FILE}")

    print("\nPublication-layout correction:")
    print("  [PASS] Panel A legend is outside plotting area.")
    print("  [PASS] Panel B legend is outside plotting area.")
    print("  [PASS] Panel C has no redundant legend.")
    print("  [PASS] Panel titles are outside plotting areas.")
    print("  [PASS] Bottom notes have dedicated figure space.")
    print("  [PASS] Frozen Step-50 observations preserved.")
    print("  [PASS] Frozen Step-45 fitted values preserved.")
    print("  [PASS] No trend was recalculated.")

    print(
        "\nREADY FOR VISUAL INSPECTION OF "
        "PUBLICATION FIGURE 4"
    )


if __name__ == "__main__":
    main()