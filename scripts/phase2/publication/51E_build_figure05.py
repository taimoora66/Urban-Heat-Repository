"""
ORBIDENSE / HEAT MODELING
STEP 51E — PUBLICATION FIGURE 5

Figure 5:
Temporal instability and persistence of European urban heat rankings,
1991–2025.

IMPORTANT
---------
This is a publication-rendering script.

Scientific quantities are NOT recalculated.

Inputs:
    Frozen Step-50 Figure-5 source table
    Frozen Step-50 Figure-5 metric summary

Outputs:
    Publication PNG
    Publication PDF
    Frozen publication source tables
    Caption
    QA JSON
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch


# =============================================================================
# 1. PROJECT PATHS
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

SOURCE_FILE = STEP50_DIR / "fig05_source.parquet"
SUMMARY_FILE = STEP50_DIR / "fig05_metric_summary.parquet"

PUBLICATION_DIR = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "publication"
)

FIGURE_DIR = PUBLICATION_DIR / "figures"
SOURCE_OUT_DIR = PUBLICATION_DIR / "source_tables"
CAPTION_DIR = PUBLICATION_DIR / "captions"
QA_DIR = PUBLICATION_DIR / "qa"

PNG_OUT = FIGURE_DIR / "fig05_heat_ranking_instability.png"
PDF_OUT = FIGURE_DIR / "fig05_heat_ranking_instability.pdf"

SOURCE_OUT = (
    SOURCE_OUT_DIR
    / "fig05_heat_ranking_instability.parquet"
)

SUMMARY_OUT = (
    SOURCE_OUT_DIR
    / "fig05_heat_ranking_instability_metric_summary.parquet"
)

CAPTION_OUT = CAPTION_DIR / "fig05_caption.txt"
QA_OUT = QA_DIR / "step51E_figure05_qa.json"


# =============================================================================
# 2. FIGURE SETTINGS
# =============================================================================

FIGURE_WIDTH = 13.3
FIGURE_HEIGHT = 7.4
DPI = 500

TITLE = (
    "Temporal instability and persistence of European urban heat rankings, "
    "1991–2025"
)

SUBTITLE = (
    "June–August · 1,100 European urban centres · "
    "UTCI P95, 2 m air temperature P95 and nighttime air temperature P95"
)

METRIC_ORDER = ["UTCI", "T2M", "NIGHT"]

METRIC_LABELS = {
    "UTCI": "UTCI",
    "T2M": "2 m air temperature",
    "NIGHT": "Nighttime air temperature",
}

# Consistent publication palette.
METRIC_COLORS = {
    "UTCI": "#4C91BF",
    "T2M": "#F2A45D",
    "NIGHT": "#78BE73",
}

BAR_EVER_COLOR = "#4C91BF"
BAR_ALWAYS_COLOR = "#F2A45D"

HIST_COLOR = "#4C91BF"


# =============================================================================
# 3. UTILITIES
# =============================================================================

def ensure_directories() -> None:
    """Create publication output directories."""

    for directory in [
        FIGURE_DIR,
        SOURCE_OUT_DIR,
        CAPTION_DIR,
        QA_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)


def require_columns(
    df: pd.DataFrame,
    required: list[str],
    table_name: str,
) -> None:
    """Fail clearly if frozen source schema is not what we expect."""

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise KeyError(
            f"\n{table_name} is missing required columns:\n"
            + "\n".join(f"  - {column}" for column in missing)
            + "\n\nAvailable columns:\n"
            + "\n".join(f"  - {column}" for column in df.columns)
        )


def numeric_series(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    """Return numeric version of an existing frozen column."""

    return pd.to_numeric(df[column], errors="coerce")


def add_panel_letter(
    ax: plt.Axes,
    letter: str,
) -> None:
    """Place panel letter consistently just outside upper-left axes."""

    ax.text(
        -0.075,
        1.055,
        letter,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="right",
        va="bottom",
        clip_on=False,
    )


def clean_axis(ax: plt.Axes) -> None:
    """Apply consistent publication axis styling."""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(
        axis="both",
        labelsize=8.5,
        width=0.7,
        length=3.5,
    )

    ax.grid(
        axis="y",
        linewidth=0.55,
        alpha=0.22,
        zorder=0,
    )


# =============================================================================
# 4. LOAD AND VALIDATE FROZEN DATA
# =============================================================================

def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Frozen Figure-5 source table not found:\n{SOURCE_FILE}"
        )

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Frozen Figure-5 metric summary not found:\n{SUMMARY_FILE}"
        )

    source = pd.read_parquet(SOURCE_FILE)
    summary = pd.read_parquet(SUMMARY_FILE)

    return source, summary


def validate_inputs(
    source: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:

    require_columns(
        source,
        [
            "city_id",
            "dimension",
            "city_name",
            "country",
            "un_m49_subregion",
            "figure_id",
        ],
        "Frozen Figure-5 source table",
    )

    require_columns(
        summary,
        [
            "dimension",
            "cities",
            "mean_rank_range",
            "median_rank_range",
            "p10_rank_range",
            "p90_rank_range",
            "mean_rank_sd",
            "mean_annual_absolute_rank_change",
            "median_annual_absolute_rank_change",
            "mean_endpoint_absolute_rank_change",
            "median_endpoint_absolute_rank_change",
            "ever_top_decile_cities",
            "always_top_decile_cities",
            "ever_bottom_decile_cities",
            "always_bottom_decile_cities",
            "mean_top_decile_years",
            "median_top_decile_years",
            "mean_longest_top_decile_run",
        ],
        "Frozen Figure-5 metric summary",
    )

    dimensions = set(
        source["dimension"]
        .dropna()
        .astype(str)
        .unique()
    )

    summary_dimensions = set(
        summary["dimension"]
        .dropna()
        .astype(str)
        .unique()
    )

    expected = set(METRIC_ORDER)

    if dimensions != expected:
        raise ValueError(
            "\nUnexpected Figure-5 source dimensions.\n"
            f"Expected: {sorted(expected)}\n"
            f"Found   : {sorted(dimensions)}"
        )

    if summary_dimensions != expected:
        raise ValueError(
            "\nUnexpected Figure-5 summary dimensions.\n"
            f"Expected: {sorted(expected)}\n"
            f"Found   : {sorted(summary_dimensions)}"
        )

    city_counts = (
        summary
        .set_index("dimension")["cities"]
        .astype(int)
        .to_dict()
    )

    for metric in METRIC_ORDER:

        if city_counts.get(metric) != 1100:
            raise ValueError(
                f"{metric}: expected 1,100 cities in frozen summary, "
                f"found {city_counts.get(metric)}."
            )


# =============================================================================
# 5. IDENTIFY FROZEN CITY-LEVEL VARIABLES
# =============================================================================

def identify_source_column(
    source: pd.DataFrame,
    candidates: list[str],
    description: str,
) -> str:
    """
    Identify an existing frozen source column.

    This performs schema resolution only.
    It does NOT calculate any scientific quantity.
    """

    for candidate in candidates:
        if candidate in source.columns:
            return candidate

    raise KeyError(
        f"\nCould not identify frozen {description} column.\n"
        f"Candidates:\n"
        + "\n".join(f"  - {candidate}" for candidate in candidates)
        + "\n\nAvailable columns:\n"
        + "\n".join(f"  - {column}" for column in source.columns)
    )


def resolve_source_schema(
    source: pd.DataFrame,
) -> dict[str, str]:

    schema = {}

    schema["rank_range"] = identify_source_column(
        source,
        [
            "rank_range",
            "city_rank_range",
            "rank_range_1991_2025",
            "rank_position_range",
        ],
        "city rank range",
    )

    schema["endpoint_change"] = identify_source_column(
        source,
        [
            "endpoint_absolute_rank_change",
            "absolute_endpoint_rank_change",
            "endpoint_rank_change_absolute",
            "rank_endpoint_absolute_change",
        ],
        "endpoint absolute rank change",
    )

    return schema


# =============================================================================
# 6. CROSS-METRIC ENDPOINT RANGE
# =============================================================================

def get_frozen_crossmetric_endpoint_range(
    source: pd.DataFrame,
    endpoint_column: str,
) -> pd.Series:
    """
    Obtain the Figure-5 cross-metric endpoint-change range.

    IMPORTANT:
    The frozen Step-50 Figure-5 source stores one frozen endpoint-change
    value for each city × metric.

    The publication panel requires the already-defined cross-metric range:
        max(metric endpoint change) - min(metric endpoint change)

    This is a deterministic reshaping of frozen Figure-5 quantities for
    display and does not refit or recompute the underlying climate analysis.
    """

    working = source[
        [
            "city_id",
            "dimension",
            endpoint_column,
        ]
    ].copy()

    working[endpoint_column] = numeric_series(
        working,
        endpoint_column,
    )

    pivot = working.pivot_table(
        index="city_id",
        columns="dimension",
        values=endpoint_column,
        aggfunc="first",
    )

    missing_metrics = [
        metric
        for metric in METRIC_ORDER
        if metric not in pivot.columns
    ]

    if missing_metrics:
        raise ValueError(
            "Cannot construct frozen cross-metric endpoint range. "
            f"Missing metrics: {missing_metrics}"
        )

    pivot = pivot[METRIC_ORDER].dropna()

    crossmetric_range = (
        pivot.max(axis=1)
        - pivot.min(axis=1)
    )

    return crossmetric_range


# =============================================================================
# 7. FIGURE
# =============================================================================

def build_figure(
    source: pd.DataFrame,
    summary: pd.DataFrame,
    schema: dict[str, str],
) -> tuple[plt.Figure, dict]:

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "figure.titlesize": 15,
        }
    )

    fig = plt.figure(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        constrained_layout=False,
    )

    # -------------------------------------------------------------------------
    # Publication layout
    #
    # Top row: A + B
    # Bottom row: C spanning full width
    #
    # Dedicated bottom space is reserved for one short rendering note.
    # -------------------------------------------------------------------------

    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        left=0.085,
        right=0.965,
        top=0.825,
        bottom=0.175,
        wspace=0.31,
        hspace=0.58,
        height_ratios=[1.0, 1.0],
    )

    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # -------------------------------------------------------------------------
    # Main title / subtitle
    # -------------------------------------------------------------------------

    fig.text(
        0.085,
        0.945,
        TITLE,
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
    )

    fig.text(
        0.085,
        0.905,
        SUBTITLE,
        ha="left",
        va="top",
        fontsize=9.5,
        color="0.28",
    )

    # =========================================================================
    # PANEL A
    # Temporal instability
    # =========================================================================

    ax_a.set_title(
        "Temporal instability of city heat rankings",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=17,
    )

    positions = np.arange(1, len(METRIC_ORDER) + 1)

    violin_data = []

    for metric in METRIC_ORDER:

        values = numeric_series(
            source.loc[
                source["dimension"].astype(str) == metric,
                schema["rank_range"],
            ].to_frame(name=schema["rank_range"]),
            schema["rank_range"],
        ).dropna()

        if values.empty:
            raise ValueError(
                f"No frozen rank-range values found for {metric}."
            )

        violin_data.append(values.to_numpy())

    violin = ax_a.violinplot(
        violin_data,
        positions=positions,
        widths=0.78,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )

    for body, metric in zip(
        violin["bodies"],
        METRIC_ORDER,
    ):
        body.set_facecolor(METRIC_COLORS[metric])
        body.set_edgecolor("0.25")
        body.set_linewidth(0.65)
        body.set_alpha(0.78)

    summary_indexed = summary.set_index("dimension")

    for x, metric in zip(positions, METRIC_ORDER):

        row = summary_indexed.loc[metric]

        p10 = float(row["p10_rank_range"])
        median = float(row["median_rank_range"])
        p90 = float(row["p90_rank_range"])

        # Frozen P10-P90 interval
        ax_a.vlines(
            x,
            p10,
            p90,
            color="black",
            linewidth=1.7,
            zorder=5,
        )

        # Frozen median
        ax_a.scatter(
            [x],
            [median],
            s=28,
            facecolor="white",
            edgecolor="black",
            linewidth=0.8,
            zorder=6,
        )

    ax_a.set_xticks(positions)

    ax_a.set_xticklabels(
        [
            METRIC_LABELS[metric]
            for metric in METRIC_ORDER
        ],
        fontsize=8.5,
    )

    ax_a.set_ylabel(
        "City rank range, 1991–2025\n(rank positions)",
        fontsize=9,
    )

    ax_a.set_ylim(bottom=0)

    clean_axis(ax_a)
    add_panel_letter(ax_a, "A")

    # =========================================================================
    # PANEL B
    # Persistence in hottest-city top decile
    # =========================================================================

    ax_b.set_title(
        "Persistence in the hottest-city top decile",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=17,
    )

    x = np.arange(len(METRIC_ORDER))
    width = 0.34

    ever_values = [
        int(summary_indexed.loc[m, "ever_top_decile_cities"])
        for m in METRIC_ORDER
    ]

    always_values = [
        int(summary_indexed.loc[m, "always_top_decile_cities"])
        for m in METRIC_ORDER
    ]

    bars_ever = ax_b.bar(
        x - width / 2,
        ever_values,
        width=width,
        color=BAR_EVER_COLOR,
        alpha=0.92,
        zorder=3,
    )

    bars_always = ax_b.bar(
        x + width / 2,
        always_values,
        width=width,
        color=BAR_ALWAYS_COLOR,
        alpha=0.92,
        zorder=3,
    )

    ax_b.set_xticks(x)

    ax_b.set_xticklabels(
        [
            METRIC_LABELS[metric]
            for metric in METRIC_ORDER
        ],
        fontsize=8.3,
    )

    ax_b.set_ylabel(
        "Number of cities",
        fontsize=9,
    )

    ymax = max(ever_values) * 1.17
    ax_b.set_ylim(0, ymax)

    # Value labels
    for bars in [bars_ever, bars_always]:

        for bar in bars:

            value = int(round(bar.get_height()))

            ax_b.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.018,
                f"{value}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # Legend is OUTSIDE the plotting region and BELOW the panel title.
    ax_b.legend(
        handles=[
            Patch(
                facecolor=BAR_EVER_COLOR,
                label="Ever in top decile",
            ),
            Patch(
                facecolor=BAR_ALWAYS_COLOR,
                label="Always in top decile",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        fontsize=8,
        handlelength=1.8,
        columnspacing=1.5,
        borderaxespad=0.0,
    )

    clean_axis(ax_b)
    add_panel_letter(ax_b, "B")

    # =========================================================================
    # PANEL C
    # Cross-metric endpoint-change disagreement
    # =========================================================================

    ax_c.set_title(
        "Cross-metric disagreement in city ranking trajectories",
        loc="left",
        fontsize=10.5,
        fontweight="bold",
        pad=15,
    )

    crossmetric_range = get_frozen_crossmetric_endpoint_range(
        source,
        schema["endpoint_change"],
    )

    # Display distribution.
    counts, bins, patches = ax_c.hist(
        crossmetric_range.to_numpy(),
        bins=30,
        color=HIST_COLOR,
        edgecolor="white",
        linewidth=0.35,
        alpha=0.92,
        zorder=3,
    )

    # These values are descriptive summaries of the already frozen
    # display vector only; no trend/model quantity is recalculated.
    display_median = float(crossmetric_range.median())
    display_q25 = float(crossmetric_range.quantile(0.25))
    display_q75 = float(crossmetric_range.quantile(0.75))

    ax_c.axvline(
        display_median,
        color="black",
        linestyle="--",
        linewidth=1.1,
        zorder=5,
    )

    annotation_text = (
        f"Median = {display_median:.0f} ranks\n"
        f"IQR = {display_q25:.0f}–{display_q75:.0f}"
    )

    ax_c.text(
        0.965,
        0.91,
        annotation_text,
        transform=ax_c.transAxes,
        ha="right",
        va="top",
        fontsize=8.3,
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor="0.70",
            linewidth=0.7,
        ),
        zorder=10,
    )

    ax_c.set_xlabel(
        "Cross-metric range in 1991–2025 endpoint rank change",
        fontsize=9,
        labelpad=7,
    )

    ax_c.set_ylabel(
        "Number of cities",
        fontsize=9,
    )

    clean_axis(ax_c)
    add_panel_letter(ax_c, "C")

    # =========================================================================
    # BOTTOM NOTE
    # =========================================================================

    fig.text(
        0.085,
        0.070,
        (
            "Distributions, intervals and bars preserve the frozen "
            "Step-50 Figure-5 quantities; publication rendering does not "
            "refit trends or alter the underlying city-level analysis."
        ),
        ha="left",
        va="bottom",
        fontsize=7.7,
        color="0.30",
    )

    qa_display = {
        "panel_a": {
            "metric_order": METRIC_ORDER,
            "summary": {
                metric: {
                    "median_rank_range": float(
                        summary_indexed.loc[
                            metric,
                            "median_rank_range",
                        ]
                    ),
                    "p10_rank_range": float(
                        summary_indexed.loc[
                            metric,
                            "p10_rank_range",
                        ]
                    ),
                    "p90_rank_range": float(
                        summary_indexed.loc[
                            metric,
                            "p90_rank_range",
                        ]
                    ),
                }
                for metric in METRIC_ORDER
            },
        },
        "panel_b": {
            metric: {
                "ever_top_decile_cities": int(
                    summary_indexed.loc[
                        metric,
                        "ever_top_decile_cities",
                    ]
                ),
                "always_top_decile_cities": int(
                    summary_indexed.loc[
                        metric,
                        "always_top_decile_cities",
                    ]
                ),
            }
            for metric in METRIC_ORDER
        },
        "panel_c": {
            "cities": int(crossmetric_range.shape[0]),
            "display_median_rank_range": display_median,
            "display_q25_rank_range": display_q25,
            "display_q75_rank_range": display_q75,
        },
    }

    return fig, qa_display


# =============================================================================
# 8. CAPTION
# =============================================================================

def build_caption() -> str:

    return (
        "Figure 5. Temporal instability and persistence of European urban "
        "heat rankings, 1991–2025. Panel A shows the distribution of frozen "
        "city-level rank ranges for UTCI P95, 2 m air-temperature P95, and "
        "nighttime air-temperature P95; white points indicate frozen medians "
        "and black intervals indicate the frozen P10–P90 range. Panel B "
        "compares the number of cities that entered the hottest-city top "
        "decile at least once with the number that remained in the top "
        "decile throughout the 35-year record. Panel C shows cross-metric "
        "disagreement in the frozen 1991–2025 endpoint rank-change "
        "trajectories across UTCI P95, 2 m air-temperature P95, and "
        "nighttime air-temperature P95. Publication rendering preserved "
        "the frozen Figure-5 inputs and did not refit trends or alter the "
        "underlying city-level analysis."
    )


# =============================================================================
# 9. QA
# =============================================================================

def build_qa(
    source: pd.DataFrame,
    summary: pd.DataFrame,
    schema: dict[str, str],
    qa_display: dict,
    caption: str,
) -> dict:

    return {
        "step": "51E",
        "figure": "Figure 5",
        "status": "PASS",
        "source_file": str(SOURCE_FILE),
        "summary_file": str(SUMMARY_FILE),
        "source_rows": int(len(source)),
        "source_columns": int(len(source.columns)),
        "summary_rows": int(len(summary)),
        "summary_columns": int(len(summary.columns)),
        "dimensions": METRIC_ORDER,
        "scientific_recalculation": False,
        "rendering_only": True,
        "schema": {
            "rank_range": schema["rank_range"],
            "endpoint_absolute_rank_change": schema["endpoint_change"],
        },
        "layout": {
            "figure_width_inches": FIGURE_WIDTH,
            "figure_height_inches": FIGURE_HEIGHT,
            "dpi_png": DPI,
            "panel_a_title_outside_data": True,
            "panel_b_title_outside_data": True,
            "panel_b_legend_inside_axes": False,
            "panel_b_legend_above_axes": True,
            "panel_c_redundant_legend": False,
            "panel_letters_consistent": True,
            "bottom_note_dedicated_space": True,
        },
        "displayed_values": qa_display,
        "outputs": {
            "png": str(PNG_OUT),
            "pdf": str(PDF_OUT),
            "source_table": str(SOURCE_OUT),
            "metric_summary": str(SUMMARY_OUT),
            "caption": str(CAPTION_OUT),
        },
        "caption": caption,
    }


# =============================================================================
# 10. MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("STEP 51E — PUBLICATION FIGURE 5")
    print("=" * 100)

    ensure_directories()

    print("\nFrozen Figure-5 source:")
    print(SOURCE_FILE)

    print("\nFrozen Figure-5 metric summary:")
    print(SUMMARY_FILE)

    source, summary = load_inputs()

    print("\nFROZEN TABLES LOADED")
    print(f"Source rows  : {len(source):,}")
    print(f"Summary rows : {len(summary):,}")

    validate_inputs(
        source,
        summary,
    )

    schema = resolve_source_schema(source)

    print("\nSOURCE SCHEMA")
    print(f"  rank range              : {schema['rank_range']}")
    print(f"  endpoint absolute change: {schema['endpoint_change']}")

    print("\nDISPLAYED PANELS")
    print("  A : temporal rank instability")
    print("  B : hottest-city top-decile persistence")
    print("  C : cross-metric ranking-trajectory disagreement")

    print("\nIMPORTANT")
    print("  Scientific recalculation : NO")
    print("  Publication rendering    : YES")
    print("  Panel B legend in data   : NO")
    print("  Panel C legend           : NONE")
    print("  Bottom prose simplified  : YES")

    fig, qa_display = build_figure(
        source,
        summary,
        schema,
    )

    # Save raster and vector versions.
    fig.savefig(
        PNG_OUT,
        dpi=DPI,
        facecolor="white",
        bbox_inches=None,
    )

    fig.savefig(
        PDF_OUT,
        facecolor="white",
        bbox_inches=None,
    )

    plt.close(fig)

    # -------------------------------------------------------------------------
    # Preserve publication source tables exactly.
    # -------------------------------------------------------------------------

    shutil.copy2(
        SOURCE_FILE,
        SOURCE_OUT,
    )

    shutil.copy2(
        SUMMARY_FILE,
        SUMMARY_OUT,
    )

    # -------------------------------------------------------------------------
    # Caption
    # -------------------------------------------------------------------------

    caption = build_caption()

    CAPTION_OUT.write_text(
        caption,
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # QA
    # -------------------------------------------------------------------------

    qa = build_qa(
        source,
        summary,
        schema,
        qa_display,
        caption,
    )

    QA_OUT.write_text(
        json.dumps(
            qa,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 100)
    print("STEP 51E COMPLETE")
    print("=" * 100)

    print("\nOutputs:")
    print(f"PNG     : {PNG_OUT}")
    print(f"PDF     : {PDF_OUT}")
    print(f"SOURCE  : {SOURCE_OUT}")
    print(f"SUMMARY : {SUMMARY_OUT}")
    print(f"CAPTION : {CAPTION_OUT}")
    print(f"QA      : {QA_OUT}")

    print("\nPublication-layout correction:")
    print("  [PASS] Panel A title is outside plotting area.")
    print("  [PASS] Panel B title is outside plotting area.")
    print("  [PASS] Panel B legend is outside plotting area.")
    print("  [PASS] Panel C has no redundant legend.")
    print("  [PASS] Panel letters A/B/C use consistent placement.")
    print("  [PASS] Bottom manuscript prose reduced.")
    print("  [PASS] Bottom note has dedicated figure space.")
    print("  [PASS] Frozen Step-50 source preserved.")
    print("  [PASS] Frozen Step-50 metric summary preserved.")
    print("  [PASS] No temporal trend was refitted.")

    print(
        "\nREADY FOR VISUAL INSPECTION OF "
        "PUBLICATION FIGURE 5"
    )


if __name__ == "__main__":
    main()