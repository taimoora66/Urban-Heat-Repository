"""
ORBIDENSE / HEAT MODELING
Shared publication plotting style

Purpose
-------
Provide a consistent, restrained journal-style visual language for the
Phase-2 scientific manuscript figures.

IMPORTANT
---------
This module controls presentation only.
It must never modify, recompute, smooth, filter, or otherwise alter
the frozen scientific results produced in Steps 44-50.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


# =============================================================================
# TYPOGRAPHY
# =============================================================================

FONT_FAMILY = "Arial"

TITLE_SIZE = 11.0
PANEL_TITLE_SIZE = 9.5
AXIS_LABEL_SIZE = 8.5
TICK_SIZE = 7.5
ANNOTATION_SIZE = 7.5
PANEL_LETTER_SIZE = 10.0
LEGEND_SIZE = 7.5


# =============================================================================
# LINE / MARKER SIZES
# =============================================================================

OBSERVED_LINEWIDTH = 1.15
TREND_LINEWIDTH = 2.10
REFERENCE_LINEWIDTH = 0.75
GRID_LINEWIDTH = 0.45

MARKER_SIZE = 3.2


# =============================================================================
# PUBLICATION COLOURS
#
# These are intentionally restrained rather than dashboard colours.
# The three metrics remain visually distinguishable in colour while
# retaining reasonable grayscale separation through line hierarchy.
# =============================================================================

METRIC_COLORS = {
    "UTCI": "#B33A3A",
    "T2M": "#C27A18",
    "Night": "#3678A8",
}

NEUTRAL_DARK = "#252525"
NEUTRAL_MID = "#666666"
NEUTRAL_LIGHT = "#D9D9D9"
GRID_COLOR = "#E6E6E6"
BACKGROUND = "#FFFFFF"


# =============================================================================
# GLOBAL STYLE
# =============================================================================

def set_publication_style() -> None:
    """Apply the shared journal-style Matplotlib configuration."""

    mpl.rcParams.update(
        {
            # Fonts
            "font.family": "sans-serif",
            "font.sans-serif": [
                FONT_FAMILY,
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "font.size": AXIS_LABEL_SIZE,

            # Axes
            "axes.titlesize": PANEL_TITLE_SIZE,
            "axes.titleweight": "semibold",
            "axes.labelsize": AXIS_LABEL_SIZE,
            "axes.labelcolor": NEUTRAL_DARK,
            "axes.edgecolor": NEUTRAL_DARK,
            "axes.linewidth": 0.75,
            "axes.facecolor": BACKGROUND,

            # Ticks
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "xtick.color": NEUTRAL_DARK,
            "ytick.color": NEUTRAL_DARK,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,

            # Grid
            "axes.grid": False,
            "grid.color": GRID_COLOR,
            "grid.linewidth": GRID_LINEWIDTH,
            "grid.alpha": 1.0,

            # Lines
            "lines.linewidth": OBSERVED_LINEWIDTH,

            # Legend
            "legend.fontsize": LEGEND_SIZE,
            "legend.frameon": False,

            # Figure
            "figure.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,

            # PDF/SVG typography
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


# =============================================================================
# AXIS HELPERS
# =============================================================================

def clean_axis(
    ax: plt.Axes,
    *,
    grid_y: bool = True,
    grid_x: bool = False,
) -> None:
    """Remove unnecessary framing and apply subtle reference grids."""

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_color(NEUTRAL_DARK)
    ax.spines["bottom"].set_color(NEUTRAL_DARK)

    if grid_y:
        ax.yaxis.grid(
            True,
            color=GRID_COLOR,
            linewidth=GRID_LINEWIDTH,
            zorder=0,
        )

    if grid_x:
        ax.xaxis.grid(
            True,
            color=GRID_COLOR,
            linewidth=GRID_LINEWIDTH,
            zorder=0,
        )

    ax.tick_params(axis="both", which="both", top=False, right=False)


def add_panel_letter(
    ax: plt.Axes,
    letter: str,
    *,
    x: float = -0.12,
    y: float = 1.06,
) -> None:
    """Add a conventional manuscript panel label."""

    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=PANEL_LETTER_SIZE,
        fontweight="bold",
        color=NEUTRAL_DARK,
        clip_on=False,
    )


def add_metric_title(
    ax: plt.Axes,
    title: str,
    *,
    color: str,
) -> None:
    """Add restrained left-aligned panel title."""

    ax.set_title(
        title,
        loc="left",
        fontsize=PANEL_TITLE_SIZE,
        fontweight="semibold",
        color=NEUTRAL_DARK,
        pad=8,
    )

    # Short colour cue rather than colouring the entire title.
    ax.plot(
        [0.0, 0.055],
        [1.015, 1.015],
        transform=ax.transAxes,
        color=color,
        linewidth=3.0,
        solid_capstyle="round",
        clip_on=False,
    )


# =============================================================================
# EXPORT
# =============================================================================

def export_figure(
    fig: plt.Figure,
    output_base: Path,
    *,
    png_dpi: int = 600,
) -> tuple[Path, Path]:
    """
    Export manuscript figure as high-resolution PNG and vector PDF.

    Parameters
    ----------
    fig
        Matplotlib figure.
    output_base
        Output path without extension.
    png_dpi
        PNG resolution.

    Returns
    -------
    png_path, pdf_path
    """

    output_base = Path(output_base)
    output_base.parent.mkdir(parents=True, exist_ok=True)

    png_path = output_base.with_suffix(".png")
    pdf_path = output_base.with_suffix(".pdf")

    fig.savefig(
        png_path,
        dpi=png_dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
        facecolor="white",
    )

    return png_path, pdf_path