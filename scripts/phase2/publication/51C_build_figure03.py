"""
ORBIDENSE / HEAT MODELING
STEP 51C — PUBLICATION FIGURE 3

Regional heterogeneity in European urban heat trends, 1991–2025.

PURPOSE
-------
Create the publication-quality regional heterogeneity figure from the
frozen Step 50 Figure 3 source table.

SCIENTIFIC INTEGRITY
--------------------
This script DOES NOT:
    - recompute city trends
    - recompute regional means
    - recompute bootstrap intervals
    - recompute HAC significance
    - recompute FDR correction
    - alter the frozen regional classification

It only reads frozen results and renders them.

EXPECTED FROZEN COLUMNS
-----------------------
un_m49_subregion
dimension
cities
mean_slope_c_per_decade
mean_bootstrap_ci_low
mean_bootstrap_ci_high
fdr_significant_percent

OUTPUTS
-------
PNG
PDF
Parquet source copy
Caption TXT
QA JSON
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

STEP50_SOURCE_DIR = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "visual_products"
    / "step50"
    / "source_tables"
)

PUBLICATION_DIR = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "publication"
)

FIGURE_DIR = PUBLICATION_DIR / "figures"
SOURCE_TABLE_DIR = PUBLICATION_DIR / "source_tables"
CAPTION_DIR = PUBLICATION_DIR / "captions"
QA_DIR = PUBLICATION_DIR / "qa"

for directory in [
    FIGURE_DIR,
    SOURCE_TABLE_DIR,
    CAPTION_DIR,
    QA_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# =============================================================================
# INPUT / OUTPUT FILES
# =============================================================================

SOURCE_FILE = STEP50_SOURCE_DIR / "fig03_source.parquet"

OUTPUT_PNG = FIGURE_DIR / "fig03_regional_heat_trend_heterogeneity.png"
OUTPUT_PDF = FIGURE_DIR / "fig03_regional_heat_trend_heterogeneity.pdf"

OUTPUT_SOURCE = (
    SOURCE_TABLE_DIR
    / "fig03_regional_heat_trend_heterogeneity.parquet"
)

OUTPUT_CAPTION = CAPTION_DIR / "fig03_caption.txt"

OUTPUT_QA = QA_DIR / "step51C_figure03_qa.json"


# =============================================================================
# PUBLICATION CONSTANTS
# =============================================================================

FIGURE_WIDTH_IN = 12.6
FIGURE_HEIGHT_IN = 7.4

DPI = 500

TITLE = "Regional heterogeneity in European urban heat trends"

SUBTITLE = (
    "June–August, 1991–2025 · regional mean trends with bootstrap intervals"
)

X_LABEL = "Regional mean trend (°C/decade)"

REGION_ORDER = [
    "Northern Europe",
    "Western Europe",
    "Eastern Europe",
    "Southern Europe",
    "Study exception",
]

DIMENSION_ORDER = [
    "UTCI",
    "T2M",
    "NIGHT",
]

DIMENSION_LABELS = {
    "UTCI": "UTCI P95",
    "T2M": "2 m air temperature P95",
    "NIGHT": "Nighttime air temperature P95",
}

# Keep these aligned with the visual language already established
# in Figures 1 and 2.
DIMENSION_COLORS = {
    "UTCI": "#C94B4B",
    "T2M": "#D47800",
    "NIGHT": "#377EB8",
}

# Small vertical offsets so the three metric estimates within each
# regional group remain visually distinct.
DIMENSION_OFFSETS = {
    "UTCI": -0.22,
    "T2M": 0.00,
    "NIGHT": 0.22,
}

REGION_Y = {
    "Northern Europe": 4.0,
    "Western Europe": 3.0,
    "Eastern Europe": 2.0,
    "Southern Europe": 1.0,
    "Study exception": 0.0,
}


# =============================================================================
# TYPOGRAPHY
# =============================================================================

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 11,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    }
)


# =============================================================================
# HELPERS
# =============================================================================

def normalise_region_name(value: object) -> str:
    """
    Normalise only known textual variants.

    This does NOT change the scientific regional classification.
    It only makes frozen labels consistent for plotting.
    """

    text = str(value).strip()

    aliases = {
        "Northern Europe": "Northern Europe",
        "Western Europe": "Western Europe",
        "Eastern Europe": "Eastern Europe",
        "Southern Europe": "Southern Europe",
        "Study exception": "Study exception",
        "STUDY_EXCEPTION": "Study exception",
        "Study Exception": "Study exception",
        "study exception": "Study exception",
    }

    return aliases.get(text, text)


def validate_source(df: pd.DataFrame) -> None:
    """Validate the frozen Figure 3 source table."""

    required = [
        "un_m49_subregion",
        "dimension",
        "cities",
        "mean_slope_c_per_decade",
        "mean_bootstrap_ci_low",
        "mean_bootstrap_ci_high",
        "fdr_significant_percent",
    ]

    missing = [column for column in required if column not in df.columns]

    if missing:
        raise KeyError(
            "\nFrozen Figure 3 source table is missing required columns:\n"
            + "\n".join(f"  - {column}" for column in missing)
            + "\n\nAvailable columns:\n"
            + "\n".join(f"  - {column}" for column in df.columns)
        )

    dimensions = set(df["dimension"].dropna().astype(str))

    missing_dimensions = [
        dimension
        for dimension in DIMENSION_ORDER
        if dimension not in dimensions
    ]

    if missing_dimensions:
        raise ValueError(
            "Frozen Figure 3 source is missing expected dimensions: "
            + ", ".join(missing_dimensions)
        )

    numeric_columns = [
        "cities",
        "mean_slope_c_per_decade",
        "mean_bootstrap_ci_low",
        "mean_bootstrap_ci_high",
        "fdr_significant_percent",
    ]

    for column in numeric_columns:
        if df[column].isna().any():
            raise ValueError(
                f"Frozen Figure 3 column contains missing values: {column}"
            )

    bad_intervals = df[
        (df["mean_bootstrap_ci_low"] > df["mean_slope_c_per_decade"])
        | (
            df["mean_bootstrap_ci_high"]
            < df["mean_slope_c_per_decade"]
        )
    ]

    if not bad_intervals.empty:
        raise ValueError(
            "At least one frozen bootstrap interval does not contain "
            "its frozen regional mean."
        )


def region_city_count(region_df: pd.DataFrame) -> int:
    """
    Obtain the frozen regional city count.

    All three metric rows should refer to the same regional city count.
    """

    values = (
        region_df["cities"]
        .dropna()
        .astype(int)
        .unique()
    )

    if len(values) == 0:
        raise ValueError("No city count found for regional group.")

    if len(values) > 1:
        raise ValueError(
            "Different frozen city counts were found across metrics "
            f"for region {region_df['un_m49_subregion'].iloc[0]}: "
            f"{values.tolist()}"
        )

    return int(values[0])


def get_row(
    df: pd.DataFrame,
    region: str,
    dimension: str,
) -> pd.Series:
    """Return exactly one frozen regional-metric record."""

    subset = df[
        (df["un_m49_subregion"] == region)
        & (df["dimension"] == dimension)
    ]

    if len(subset) != 1:
        raise ValueError(
            f"Expected exactly one row for "
            f"{region} / {dimension}; found {len(subset)}."
        )

    return subset.iloc[0]


def format_percent(value: float) -> str:
    """
    Format the frozen FDR percentage.

    Display formatting only — no scientific recalculation.
    """

    return f"{float(value):.0f}%"


# =============================================================================
# LOAD FROZEN DATA
# =============================================================================

def load_frozen_source() -> pd.DataFrame:

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            "Frozen Figure 3 source file was not found:\n"
            f"{SOURCE_FILE}"
        )

    df = pd.read_parquet(SOURCE_FILE).copy()

    validate_source(df)

    df["un_m49_subregion"] = (
        df["un_m49_subregion"]
        .map(normalise_region_name)
    )

    unknown_regions = sorted(
        set(df["un_m49_subregion"].dropna())
        - set(REGION_ORDER)
    )

    if unknown_regions:
        raise ValueError(
            "Unexpected frozen regional labels found:\n"
            + "\n".join(f"  - {x}" for x in unknown_regions)
        )

    return df


# =============================================================================
# FIGURE
# =============================================================================

def build_figure(df: pd.DataFrame) -> plt.Figure:

    fig = plt.figure(
        figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN),
        facecolor="white",
    )

    # -------------------------------------------------------------------------
    # Layout
    #
    # The bottom margin is deliberately generous.
    # This prevents:
    #   x-axis label
    #   methodological key
    #   Study-exception note
    # from colliding.
    # -------------------------------------------------------------------------

    ax = fig.add_axes(
        [
            0.175,   # left
            0.275,   # bottom
            0.660,   # width
            0.520,   # height
        ]
    )

    # -------------------------------------------------------------------------
    # Main title
    # -------------------------------------------------------------------------

    fig.text(
        0.055,
        0.945,
        TITLE,
        ha="left",
        va="top",
        fontsize=18,
        fontweight="bold",
        color="#171717",
    )

    fig.text(
        0.055,
        0.902,
        SUBTITLE,
        ha="left",
        va="top",
        fontsize=11.5,
        color="#444444",
    )

    # -------------------------------------------------------------------------
    # Plot regional metric estimates
    # -------------------------------------------------------------------------

    for region in REGION_ORDER:

        region_df = df[
            df["un_m49_subregion"] == region
        ]

        if region_df.empty:
            continue

        base_y = REGION_Y[region]

        for dimension in DIMENSION_ORDER:

            row = get_row(
                df=df,
                region=region,
                dimension=dimension,
            )

            mean = float(row["mean_slope_c_per_decade"])
            ci_low = float(row["mean_bootstrap_ci_low"])
            ci_high = float(row["mean_bootstrap_ci_high"])

            lower_error = mean - ci_low
            upper_error = ci_high - mean

            y = base_y + DIMENSION_OFFSETS[dimension]

            ax.errorbar(
                mean,
                y,
                xerr=np.array(
                    [[lower_error], [upper_error]]
                ),
                fmt="o",
                markersize=6.7,
                markerfacecolor=DIMENSION_COLORS[dimension],
                markeredgecolor="white",
                markeredgewidth=0.8,
                ecolor=DIMENSION_COLORS[dimension],
                elinewidth=1.7,
                capsize=4,
                capthick=1.4,
                zorder=5,
            )

    # -------------------------------------------------------------------------
    # Zero reference
    # -------------------------------------------------------------------------

    ax.axvline(
        0,
        color="#BEBEBE",
        linewidth=1.15,
        linestyle=(0, (3, 3)),
        zorder=1,
    )

    # -------------------------------------------------------------------------
    # Region separators
    # -------------------------------------------------------------------------

    for separator_y in [3.5, 2.5, 1.5]:
        ax.axhline(
            separator_y,
            color="#E4E4E4",
            linewidth=0.8,
            zorder=0,
        )

    # Stronger separation before Study exception.
    ax.axhline(
        0.5,
        color="#AFAFAF",
        linewidth=1.15,
        linestyle=(0, (4, 3)),
        zorder=0,
    )

    # -------------------------------------------------------------------------
    # Y labels with frozen city counts
    # -------------------------------------------------------------------------

    y_positions = []
    y_labels = []

    for region in REGION_ORDER:

        region_df = df[
            df["un_m49_subregion"] == region
        ]

        if region_df.empty:
            continue

        n_cities = region_city_count(region_df)

        y_positions.append(REGION_Y[region])

        y_labels.append(
            f"{region}\n(n = {n_cities:,})"
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels)

    ax.tick_params(
        axis="y",
        length=0,
        pad=12,
    )

    # -------------------------------------------------------------------------
    # X axis
    # -------------------------------------------------------------------------

    all_lows = df["mean_bootstrap_ci_low"].astype(float)
    all_highs = df["mean_bootstrap_ci_high"].astype(float)

    x_min_data = float(all_lows.min())
    x_max_data = float(all_highs.max())

    # Display limits only.
    # No scientific quantity is changed.
    x_min = min(-0.05, x_min_data - 0.05)
    x_max = max(1.30, x_max_data + 0.05)

    ax.set_xlim(x_min, x_max)

    ax.set_xlabel(
        X_LABEL,
        labelpad=12,
        fontsize=11,
    )

    ax.tick_params(
        axis="x",
        direction="out",
        length=4,
        color="#555555",
    )

    # -------------------------------------------------------------------------
    # Grid
    # -------------------------------------------------------------------------

    ax.grid(
        axis="x",
        color="#DEDEDE",
        linewidth=0.8,
        zorder=0,
    )

    ax.set_axisbelow(True)

    # -------------------------------------------------------------------------
    # Spines
    # -------------------------------------------------------------------------

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

    ax.spines["bottom"].set_color("#444444")
    ax.spines["bottom"].set_linewidth(0.9)

    # -------------------------------------------------------------------------
    # Legend
    # -------------------------------------------------------------------------

    legend_handles = []

    for dimension in DIMENSION_ORDER:

        handle = Line2D(
            [0],
            [0],
            marker="o",
            linestyle="-",
            linewidth=1.6,
            markersize=7,
            color=DIMENSION_COLORS[dimension],
            markerfacecolor=DIMENSION_COLORS[dimension],
            markeredgecolor="white",
            markeredgewidth=0.8,
            label=DIMENSION_LABELS[dimension],
        )

        legend_handles.append(handle)

    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.00, 1.025),
        frameon=False,
        ncol=3,
        columnspacing=2.2,
        handlelength=1.3,
        borderaxespad=0,
        fontsize=10,
    )

    # -------------------------------------------------------------------------
    # HAC FDR significance column
    # -------------------------------------------------------------------------

    column_x = 0.865

    fig.text(
        column_x,
        0.812,
        "HAC FDR\nsignificant",
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#252525",
        linespacing=1.0,
    )

    # Convert axes data-y coordinates to figure coordinates so the
    # percentages line up precisely with the metric estimates.

    for region in REGION_ORDER:

        region_df = df[
            df["un_m49_subregion"] == region
        ]

        if region_df.empty:
            continue

        base_y = REGION_Y[region]

        for dimension in DIMENSION_ORDER:

            row = get_row(
                df=df,
                region=region,
                dimension=dimension,
            )

            y_data = (
                base_y
                + DIMENSION_OFFSETS[dimension]
            )

            display_xy = ax.transData.transform(
                (0, y_data)
            )

            figure_xy = fig.transFigure.inverted().transform(
                display_xy
            )

            figure_y = figure_xy[1]

            fig.text(
                column_x,
                figure_y,
                format_percent(
                    float(row["fdr_significant_percent"])
                ),
                ha="center",
                va="center",
                fontsize=9.5,
                color=DIMENSION_COLORS[dimension],
            )

    # -------------------------------------------------------------------------
    # Bottom information area
    #
    # These are intentionally positioned below the axes and on two
    # separate lines.
    # -------------------------------------------------------------------------

    fig.text(
        0.055,
        0.115,
        (
            "Point = regional mean  |  "
            "Whisker = frozen bootstrap interval  |  "
            "Right column = share of city trends significant after "
            "HAC-FDR correction (q < 0.05)"
        ),
        ha="left",
        va="center",
        fontsize=8.6,
        color="#555555",
    )

    fig.text(
        0.055,
        0.058,
        (
            "Study exception: retained from the frozen analysis "
            "(n = 6) and displayed separately rather than treated "
            "as an equivalent UN M49 European subregion."
        ),
        ha="left",
        va="center",
        fontsize=8.4,
        color="#666666",
    )

    return fig


# =============================================================================
# CAPTION
# =============================================================================

def build_caption(df: pd.DataFrame) -> str:

    regional_parts = []

    for region in REGION_ORDER:

        region_df = df[
            df["un_m49_subregion"] == region
        ]

        if region_df.empty:
            continue

        n = region_city_count(region_df)

        regional_parts.append(
            f"{region} (n = {n:,})"
        )

    regional_text = "; ".join(regional_parts)

    caption = (
        "Figure 3. Regional heterogeneity in European urban heat trends, "
        "1991–2025. Points show frozen regional mean June–August trends "
        "in UTCI P95, 2 m air-temperature P95, and nighttime "
        "air-temperature P95; horizontal whiskers show the corresponding "
        "frozen bootstrap intervals. The right-hand column reports the "
        "frozen percentage of city-level trends significant after "
        "HAC-based false-discovery-rate correction (q < 0.05). "
        f"Regional groups shown are {regional_text}. "
        "The Study exception category is retained exactly as represented "
        "in the frozen analysis and is displayed separately from the "
        "four UN M49 European subregions. No scientific quantities were "
        "recalculated during publication rendering."
    )

    return caption


# =============================================================================
# QA
# =============================================================================

def build_qa(
    df: pd.DataFrame,
    caption: str,
) -> dict:

    region_summary = {}

    for region in REGION_ORDER:

        region_df = df[
            df["un_m49_subregion"] == region
        ]

        if region_df.empty:
            continue

        region_summary[region] = {
            "cities": region_city_count(region_df),
            "metrics": {},
        }

        for dimension in DIMENSION_ORDER:

            row = get_row(
                df=df,
                region=region,
                dimension=dimension,
            )

            region_summary[region]["metrics"][dimension] = {
                "mean_slope_c_per_decade": float(
                    row["mean_slope_c_per_decade"]
                ),
                "mean_bootstrap_ci_low": float(
                    row["mean_bootstrap_ci_low"]
                ),
                "mean_bootstrap_ci_high": float(
                    row["mean_bootstrap_ci_high"]
                ),
                "fdr_significant_percent": float(
                    row["fdr_significant_percent"]
                ),
            }

    qa = {
        "step": "51C",
        "figure": "Figure 3",
        "status": "PASS",
        "source_file": str(SOURCE_FILE),
        "source_rows": int(len(df)),
        "source_columns": int(len(df.columns)),
        "dimensions": DIMENSION_ORDER,
        "region_order": REGION_ORDER,
        "scientific_recalculation": False,
        "rendering_only": True,
        "bootstrap_interval_columns": [
            "mean_bootstrap_ci_low",
            "mean_bootstrap_ci_high",
        ],
        "trend_column": "mean_slope_c_per_decade",
        "fdr_column": "fdr_significant_percent",
        "layout": {
            "figure_width_inches": FIGURE_WIDTH_IN,
            "figure_height_inches": FIGURE_HEIGHT_IN,
            "axes_bottom": 0.275,
            "method_note_y": 0.115,
            "study_exception_note_y": 0.058,
            "bottom_annotations_separated": True,
        },
        "region_summary": region_summary,
        "outputs": {
            "png": str(OUTPUT_PNG),
            "pdf": str(OUTPUT_PDF),
            "source_table": str(OUTPUT_SOURCE),
            "caption": str(OUTPUT_CAPTION),
        },
        "caption": caption,
    }

    return qa


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 96)
    print("ORBIDENSE / HEAT MODELING")
    print("STEP 51C — PUBLICATION FIGURE 3")
    print("=" * 96)

    print("\nFrozen source:")
    print(SOURCE_FILE)

    df = load_frozen_source()

    print(f"\nRows: {len(df):,}")
    print(f"Columns: {len(df.columns):,}")

    print("\nFrozen schema validated: PASS")

    print("\nRegional groups:")

    for region in REGION_ORDER:

        region_df = df[
            df["un_m49_subregion"] == region
        ]

        if region_df.empty:
            continue

        print(
            f"  {region:<20} "
            f"n = {region_city_count(region_df):,}"
        )

    # -------------------------------------------------------------------------
    # Figure
    # -------------------------------------------------------------------------

    fig = build_figure(df)

    fig.savefig(
        OUTPUT_PNG,
        dpi=DPI,
        facecolor="white",
        bbox_inches=None,
    )

    fig.savefig(
        OUTPUT_PDF,
        facecolor="white",
        bbox_inches=None,
    )

    plt.close(fig)

    # -------------------------------------------------------------------------
    # Frozen source copy
    # -------------------------------------------------------------------------

    shutil.copy2(
        SOURCE_FILE,
        OUTPUT_SOURCE,
    )

    # -------------------------------------------------------------------------
    # Caption
    # -------------------------------------------------------------------------

    caption = build_caption(df)

    OUTPUT_CAPTION.write_text(
        caption,
        encoding="utf-8",
    )

    # -------------------------------------------------------------------------
    # QA
    # -------------------------------------------------------------------------

    qa = build_qa(
        df=df,
        caption=caption,
    )

    OUTPUT_QA.write_text(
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

    print("\n" + "=" * 96)
    print("STEP 51C — PASS")
    print("=" * 96)

    print("\nPUBLICATION FIGURE 3 CREATED")

    print("\nPNG:")
    print(OUTPUT_PNG)

    print("\nVECTOR PDF:")
    print(OUTPUT_PDF)

    print("\nSOURCE TABLE:")
    print(OUTPUT_SOURCE)

    print("\nCAPTION:")
    print(OUTPUT_CAPTION)

    print("\nQA:")
    print(OUTPUT_QA)

    print("\nFROZEN REGIONAL RESULTS USED:")

    for region in REGION_ORDER:

        region_df = df[
            df["un_m49_subregion"] == region
        ]

        if region_df.empty:
            continue

        print(
            f"\n{region} "
            f"(n = {region_city_count(region_df):,})"
        )

        for dimension in DIMENSION_ORDER:

            row = get_row(
                df=df,
                region=region,
                dimension=dimension,
            )

            print(
                f"  {dimension:>5} | "
                f"{float(row['mean_slope_c_per_decade']):+.3f} "
                f"°C/decade | "
                f"bootstrap "
                f"{float(row['mean_bootstrap_ci_low']):+.3f}–"
                f"{float(row['mean_bootstrap_ci_high']):+.3f} | "
                f"HAC FDR significant "
                f"{float(row['fdr_significant_percent']):.1f}%"
            )

    print("\nNo scientific quantities were recalculated.")
    print("Frozen Step 50 regional statistics were used directly.")
    print("Publication typography/layout updated only.")
    print(
        "Study exception remains separate from the four "
        "UN M49 European subregions."
    )
    print(
        "Bottom methodological and exception annotations "
        "occupy separate figure rows."
    )

    print(
        "\nREADY FOR VISUAL INSPECTION OF PUBLICATION FIGURE 3"
    )


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    main()