from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# ORBIDENSE
# PHASE 3
# FIGURE 5 — SENSITIVITY ROBUSTNESS
#
# FINAL TYPOGRAPHY / LAYOUT VERSION
#
# Scientific content is unchanged.
#
# Panels
# ------
# A. Sensitivity prevalence across thresholds
# B. Four-way classification composition
# C. Overlap and conditional dependence across thresholds
#
# Layout rules
# ------------
# - Titles never share space with legends.
# - Legends never overlay observations.
# - Panel C has its own title/legend band.
# - Top-panel x labels are separated clearly from Panel C.
# - 20-pp summary is outside the data field.
# =============================================================================


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE3 = (
    ROOT
    / "work"
    / "phase3_europe_release2"
)

INPUT = (
    PHASE3
    / "analysis"
    / "multi_axis_sensitivity_robustness"
    / "multi_axis_threshold_sensitivity.parquet"
)

OUTDIR = (
    PHASE3
    / "figures"
    / "publication"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTBASE = (
    OUTDIR
    / "Figure_5_sensitivity_robustness"
)


# =============================================================================
# LOAD
# =============================================================================

if not INPUT.exists():

    raise FileNotFoundError(
        f"Missing input:\n{INPUT}"
    )


df = (
    pd.read_parquet(INPUT)
    .sort_values("threshold_pp")
    .reset_index(drop=True)
)


# =============================================================================
# REQUIRED VARIABLES
# =============================================================================

required = [
    "threshold_pp",
    "metric_sensitive_share",
    "robust_context_sensitive_share",
    "both_sensitive_share",
    "metric_only_share",
    "context_only_share",
    "neither_share",
    "jaccard",
    "p_context_given_metric",
    "p_metric_given_context",
]


missing = [
    column
    for column in required
    if column not in df.columns
]


if missing:

    raise RuntimeError(
        "Missing required columns:\n"
        +
        "\n".join(missing)
    )


# =============================================================================
# QA
# =============================================================================

if df[required].isna().any().any():

    raise RuntimeError(
        "Missing values detected."
    )


if df["threshold_pp"].duplicated().any():

    raise RuntimeError(
        "Duplicate thresholds detected."
    )


classification_sum = (
    df["metric_only_share"]
    +
    df["context_only_share"]
    +
    df["both_sensitive_share"]
    +
    df["neither_share"]
)


if not np.allclose(
    classification_sum,
    1.0,
    atol=1e-8,
):

    raise RuntimeError(
        "Classification shares do not sum to 1."
    )


if not np.allclose(
    df["metric_sensitive_share"],
    df["metric_only_share"]
    +
    df["both_sensitive_share"],
    atol=1e-8,
):

    raise RuntimeError(
        "Metric prevalence identity failed."
    )


if not np.allclose(
    df["robust_context_sensitive_share"],
    df["context_only_share"]
    +
    df["both_sensitive_share"],
    atol=1e-8,
):

    raise RuntimeError(
        "Context prevalence identity failed."
    )


# =============================================================================
# DATA SERIES
# =============================================================================

x = (
    df["threshold_pp"]
    .to_numpy(dtype=float)
)


metric = (
    100
    *
    df["metric_sensitive_share"]
    .to_numpy(dtype=float)
)


context = (
    100
    *
    df["robust_context_sensitive_share"]
    .to_numpy(dtype=float)
)


both = (
    100
    *
    df["both_sensitive_share"]
    .to_numpy(dtype=float)
)


metric_only = (
    100
    *
    df["metric_only_share"]
    .to_numpy(dtype=float)
)


context_only = (
    100
    *
    df["context_only_share"]
    .to_numpy(dtype=float)
)


neither = (
    100
    *
    df["neither_share"]
    .to_numpy(dtype=float)
)


jaccard = (
    100
    *
    df["jaccard"]
    .to_numpy(dtype=float)
)


p_context_metric = (
    100
    *
    df["p_context_given_metric"]
    .to_numpy(dtype=float)
)


p_metric_context = (
    100
    *
    df["p_metric_given_context"]
    .to_numpy(dtype=float)
)


# =============================================================================
# PRIMARY THRESHOLD
# =============================================================================

row20 = (
    df.loc[
        np.isclose(
            df["threshold_pp"],
            20.0,
        )
    ]
)


if len(row20) != 1:

    raise RuntimeError(
        "Expected exactly one 20-pp threshold row."
    )


r20 = row20.iloc[0]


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
            8,

        "ytick.labelsize":
            8,

        "legend.fontsize":
            7.4,

        "axes.linewidth":
            0.8,

        "figure.facecolor":
            "white",

        "savefig.facecolor":
            "white",
    }
)


# =============================================================================
# FIGURE STRUCTURE
#
# Row 0: A + B
# Row 1: deliberate vertical whitespace
# Row 2: dedicated title/legend band for C
# Row 3: C data axes
#
# This solves the remaining text hierarchy problems.
# =============================================================================

figure = plt.figure(
    figsize=(
        13.5,
        9.2,
    ),
    facecolor="white",
)


grid = figure.add_gridspec(
    nrows=4,
    ncols=2,
    height_ratios=[
        1.00,
        0.16,
        0.15,
        1.12,
    ],
    width_ratios=[
        1.0,
        1.0,
    ],
    left=0.075,
    right=0.90,
    bottom=0.12,
    top=0.95,
    wspace=0.30,
    hspace=0.05,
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


axis_c_header = figure.add_subplot(
    grid[
        2,
        :
    ]
)


axis_c = figure.add_subplot(
    grid[
        3,
        :
    ]
)


# =============================================================================
# COMMON AXIS FORMATTER
# =============================================================================

def clean_axis(axis):

    axis.spines[
        "top"
    ].set_visible(False)

    axis.spines[
        "right"
    ].set_visible(False)

    axis.grid(
        axis="y",
        linestyle=":",
        linewidth=0.6,
        alpha=0.28,
    )

    axis.set_axisbelow(True)


# =============================================================================
# PANEL A
# =============================================================================

line_metric, = axis_a.plot(
    x,
    metric,
    marker="o",
    markersize=4.8,
    linewidth=1.7,
    label="Metric-sensitive",
)


line_context, = axis_a.plot(
    x,
    context,
    marker="s",
    markersize=4.8,
    linewidth=1.7,
    label="Robust context-sensitive",
)


line_both, = axis_a.plot(
    x,
    both,
    marker="^",
    markersize=4.8,
    linewidth=1.7,
    label="Both",
)


axis_a.axvline(
    20,
    linestyle="--",
    linewidth=0.9,
    alpha=0.60,
)


axis_a.set_xlim(
    x.min() - 1,
    x.max() + 1,
)


axis_a.set_ylim(
    0,
    100,
)


axis_a.set_xticks(x)


axis_a.set_xlabel(
    "Sensitivity threshold (percentage points)",
    labelpad=5,
)


axis_a.set_ylabel(
    "City-years classified sensitive (%)"
)


axis_a.set_title(
    "A  Sensitivity prevalence across thresholds",
    loc="left",
    fontweight="bold",
    pad=8,
)


axis_a.legend(
    handles=[
        line_metric,
        line_context,
        line_both,
    ],
    frameon=False,
    loc="upper right",
    handlelength=1.8,
    handletextpad=0.5,
)


clean_axis(axis_a)


# =============================================================================
# PANEL B
# =============================================================================

bar_width = 3.2


bar_neither = axis_b.bar(
    x,
    neither,
    width=bar_width,
    label="Neither",
)


bar_metric = axis_b.bar(
    x,
    metric_only,
    width=bar_width,
    bottom=neither,
    label="Metric only",
)


bar_context = axis_b.bar(
    x,
    context_only,
    width=bar_width,
    bottom=(
        neither
        +
        metric_only
    ),
    label="Context only",
)


bar_both = axis_b.bar(
    x,
    both,
    width=bar_width,
    bottom=(
        neither
        +
        metric_only
        +
        context_only
    ),
    label="Both",
)


axis_b.axvline(
    20,
    linestyle="--",
    linewidth=0.9,
    alpha=0.60,
)


axis_b.set_xlim(
    x.min() - 2.5,
    x.max() + 2.5,
)


axis_b.set_ylim(
    0,
    100,
)


axis_b.set_xticks(x)


axis_b.set_xlabel(
    "Sensitivity threshold (percentage points)",
    labelpad=5,
)


axis_b.set_ylabel(
    "Share of city-years (%)"
)


axis_b.set_title(
    "B  Classification composition",
    loc="left",
    fontweight="bold",
    pad=8,
)


# Compact legend placed in unused top strip.
legend_b = axis_b.legend(
    handles=[
        bar_neither,
        bar_metric,
        bar_context,
        bar_both,
    ],
    labels=[
        "Neither",
        "Metric only",
        "Context only",
        "Both",
    ],
    loc="upper center",
    bbox_to_anchor=(
        0.50,
        0.995,
    ),
    ncol=4,
    frameon=True,
    fontsize=7.0,
    handlelength=1.15,
    handletextpad=0.30,
    columnspacing=0.75,
    borderpad=0.20,
)


legend_b.get_frame().set_facecolor(
    "white"
)


legend_b.get_frame().set_edgecolor(
    "none"
)


legend_b.get_frame().set_alpha(
    0.96
)


clean_axis(axis_b)


# =============================================================================
# PANEL C HEADER
#
# Dedicated title and legend area.
# No scientific data are drawn in this axes.
# =============================================================================

axis_c_header.axis(
    "off"
)


axis_c_header.text(
    0.00,
    0.80,
    "C  Overlap between metric and geographic-context sensitivity across thresholds",
    transform=axis_c_header.transAxes,
    ha="left",
    va="center",
    fontsize=11,
    fontweight="bold",
)


# Dummy handles are deliberately created here,
# separate from the data panel.
header_handles = [
    plt.Line2D(
        [],
        [],
        marker="o",
        linestyle="-",
        linewidth=1.7,
        markersize=4.8,
    ),

    plt.Line2D(
        [],
        [],
        marker="s",
        linestyle="-",
        linewidth=1.7,
        markersize=4.8,
    ),

    plt.Line2D(
        [],
        [],
        marker="^",
        linestyle="-",
        linewidth=1.7,
        markersize=4.8,
    ),
]


axis_c_header.legend(
    handles=header_handles,
    labels=[
        "Jaccard overlap",
        "P(context-sensitive | metric-sensitive)",
        "P(metric-sensitive | context-sensitive)",
    ],
    loc="lower left",
    bbox_to_anchor=(
        0.00,
        -0.02,
    ),
    ncol=3,
    frameon=False,
    fontsize=7.4,
    handlelength=1.8,
    handletextpad=0.45,
    columnspacing=1.4,
    borderaxespad=0.0,
)


# =============================================================================
# PANEL C DATA
# =============================================================================

axis_c.plot(
    x,
    jaccard,
    marker="o",
    markersize=5,
    linewidth=1.8,
)


axis_c.plot(
    x,
    p_context_metric,
    marker="s",
    markersize=5,
    linewidth=1.8,
)


axis_c.plot(
    x,
    p_metric_context,
    marker="^",
    markersize=5,
    linewidth=1.8,
)


axis_c.axvline(
    20,
    linestyle="--",
    linewidth=0.9,
    alpha=0.60,
)


axis_c.set_xlim(
    x.min() - 1,
    x.max() + 1,
)


axis_c.set_ylim(
    0,
    100,
)


axis_c.set_xticks(x)


axis_c.set_xlabel(
    "Sensitivity threshold (percentage points)",
    labelpad=5,
)


axis_c.set_ylabel(
    "Overlap / conditional probability (%)"
)


clean_axis(axis_c)


# =============================================================================
# PRIMARY 20-PP SUMMARY
#
# Remains outside Panel C.
# =============================================================================

summary_text = (
    "Primary threshold: 20 pp\n"
    f"Metric-sensitive      "
    f"{100 * r20['metric_sensitive_share']:.1f}%\n"
    f"Context-sensitive     "
    f"{100 * r20['robust_context_sensitive_share']:.1f}%\n"
    f"Both                  "
    f"{100 * r20['both_sensitive_share']:.1f}%\n"
    f"Jaccard               "
    f"{r20['jaccard']:.3f}"
)


position_c = axis_c.get_position()


figure.text(
    0.972,
    (
        position_c.y0
        +
        0.50
        *
        position_c.height
    ),
    summary_text,
    ha="right",
    va="center",
    fontsize=7.8,
    linespacing=1.35,
    bbox={
        "boxstyle":
            "round,pad=0.45",

        "facecolor":
            "white",

        "edgecolor":
            "0.70",

        "linewidth":
            0.7,
    },
)


# =============================================================================
# FOOTNOTE
# =============================================================================

figure.text(
    0.075,
    0.047,
    (
        "Sensitivity threshold denotes the minimum percentile-range difference "
        "required for classification. Geographic-context sensitivity uses the "
        "robust context definition. Dashed vertical lines indicate the primary "
        "20-percentage-point threshold."
    ),
    ha="left",
    va="bottom",
    fontsize=7.4,
)


# =============================================================================
# EXPORT
# =============================================================================

png_path = (
    OUTBASE.with_suffix(
        ".png"
    )
)

pdf_path = (
    OUTBASE.with_suffix(
        ".pdf"
    )
)

svg_path = (
    OUTBASE.with_suffix(
        ".svg"
    )
)


figure.savefig(
    png_path,
    dpi=600,
    facecolor="white",
)


figure.savefig(
    pdf_path,
    facecolor="white",
)


figure.savefig(
    svg_path,
    facecolor="white",
)


plt.close(figure)


# =============================================================================
# QA OUTPUT
# =============================================================================

qa = (
    df[
        [
            "threshold_pp",
            "metric_sensitive_share",
            "robust_context_sensitive_share",
            "both_sensitive_share",
            "metric_only_share",
            "context_only_share",
            "neither_share",
            "jaccard",
            "p_context_given_metric",
            "p_metric_given_context",
        ]
    ]
    .copy()
)


qa_path = (
    OUTDIR
    / "Figure_5_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTDIR
    / "Figure_5_QA.csv",
    index=False,
)


# =============================================================================
# CAPTION
# =============================================================================

caption = (
    "Robustness of metric and geographic-context sensitivity to alternative "
    "classification thresholds. Panel A shows the prevalence of metric "
    "sensitivity, robust geographic-context sensitivity and joint sensitivity "
    "across thresholds from 10 to 30 percentage points. Panel B partitions "
    "city-years into four mutually exclusive classes: neither sensitivity, "
    "metric sensitivity only, context sensitivity only and both sensitivities. "
    "Panel C shows Jaccard overlap and conditional probabilities linking the "
    "two sensitivity classifications. Dashed vertical lines indicate the "
    "primary 20-percentage-point threshold."
)


caption_path = (
    OUTDIR
    / "Figure_5_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# REPORT
# =============================================================================

print(
    "=" * 96
)

print(
    "FIGURE 5 COMPLETE"
)

print(
    "=" * 96
)


print(
    "Thresholds:",
    x.tolist(),
)


print()


print(
    "PRIMARY 20-PP RESULT"
)


print(
    f"Metric-sensitive: "
    f"{100 * r20['metric_sensitive_share']:.4f}%"
)


print(
    f"Robust context-sensitive: "
    f"{100 * r20['robust_context_sensitive_share']:.4f}%"
)


print(
    f"Both: "
    f"{100 * r20['both_sensitive_share']:.4f}%"
)


print(
    f"Metric only: "
    f"{100 * r20['metric_only_share']:.4f}%"
)


print(
    f"Context only: "
    f"{100 * r20['context_only_share']:.4f}%"
)


print(
    f"Neither: "
    f"{100 * r20['neither_share']:.4f}%"
)


print(
    f"Jaccard: "
    f"{r20['jaccard']:.6f}"
)


print(
    f"P(context | metric): "
    f"{100 * r20['p_context_given_metric']:.4f}%"
)


print(
    f"P(metric | context): "
    f"{100 * r20['p_metric_given_context']:.4f}%"
)


print()


print(
    "Saved:"
)


print(
    png_path
)


print(
    pdf_path
)


print(
    svg_path
)


print(
    qa_path
)


print(
    caption_path
)


print(
    "=" * 96
)