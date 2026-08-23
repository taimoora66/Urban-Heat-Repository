from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

ANALYSIS = (
    ROOT
    / "work"
    / "phase3_europe_release2"
    / "analysis"
    / "multi_axis_sensitivity"
)

CITY_YEAR_FILE = (
    ANALYSIS
    / "city_year_multi_axis_sensitivity.parquet"
)

OVERLAP_FILE = (
    ANALYSIS
    / "multi_axis_overlap_summary.parquet"
)

ASSOCIATION_FILE = (
    ANALYSIS
    / "multi_axis_association_summary.parquet"
)

OUTDIR = (
    ROOT
    / "work"
    / "phase3_europe_release2"
    / "figures"
    / "publication"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD
# ============================================================

df = pd.read_parquet(CITY_YEAR_FILE)

overlap = pd.read_parquet(OVERLAP_FILE)

association = pd.read_parquet(ASSOCIATION_FILE)


row20 = overlap.loc[
    overlap["threshold_pp"] == 20
].iloc[0]

europe = association.loc[
    association["geography_name"] == "Europe"
].iloc[0]


# ============================================================
# STRICT VALIDATION
# ============================================================

required = [
    "metric_sensitivity_range_pp",
    "context_sensitivity_max_range_pp",
    "metric_sensitivity_ge_20pp",
    "context_sensitivity_ge_20pp",
    "both_sensitivities_ge_20pp",
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )


n = len(df)

metric_n = int(
    df["metric_sensitivity_ge_20pp"].sum()
)

context_n = int(
    df["context_sensitivity_ge_20pp"].sum()
)

both_n = int(
    df["both_sensitivities_ge_20pp"].sum()
)

metric_only_n = int(
    (
        df["metric_sensitivity_ge_20pp"]
        &
        ~df["context_sensitivity_ge_20pp"]
    ).sum()
)

context_only_n = int(
    (
        ~df["metric_sensitivity_ge_20pp"]
        &
        df["context_sensitivity_ge_20pp"]
    ).sum()
)

neither_n = int(
    (
        ~df["metric_sensitivity_ge_20pp"]
        &
        ~df["context_sensitivity_ge_20pp"]
    ).sum()
)


assert n == int(row20["n_city_years"])

assert metric_n == int(
    row20["metric_sensitive_city_years"]
)

assert context_n == int(
    row20["context_sensitive_city_years"]
)

assert both_n == int(
    row20["both_sensitive_city_years"]
)

assert metric_only_n == int(
    row20["metric_only_city_years"]
)

assert context_only_n == int(
    row20["context_only_city_years"]
)

assert neither_n == int(
    row20["neither_city_years"]
)


rho = df[
    [
        "metric_sensitivity_range_pp",
        "context_sensitivity_max_range_pp",
    ]
].corr(
    method="spearman"
).iloc[0, 1]


assert np.isclose(
    rho,
    europe["spearman_metric_vs_context"],
    atol=1e-10,
)


# ============================================================
# FIGURE STYLE
# ============================================================

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 600,
    }
)


fig = plt.figure(
    figsize=(10.8, 7.1)
)

gs = fig.add_gridspec(
    2,
    2,
    height_ratios=[0.88, 1.35],
    width_ratios=[0.9, 1.1],
    hspace=0.48,
    wspace=0.38,
)


# ============================================================
# PANEL A
# PREVALENCE
# ============================================================

axA = fig.add_subplot(gs[0, 0])


shares = np.array(
    [
        metric_n / n,
        context_n / n,
    ]
)

labels = [
    "Metric-sensitive",
    "Context-sensitive",
]


bars = axA.bar(
    labels,
    shares,
    width=0.58,
)


axA.axhline(
    0.20,
    linewidth=0.8,
    linestyle="--",
    alpha=0.55,
)


axA.set_ylim(
    0,
    0.82,
)

axA.yaxis.set_major_formatter(
    PercentFormatter(1)
)

axA.set_ylabel(
    "Share of city-years"
)

axA.set_title(
    "Sensitivity prevalence",
    loc="left",
    fontweight="bold",
)


for bar, share in zip(
    bars,
    shares,
):

    axA.text(
        bar.get_x()
        + bar.get_width() / 2,
        share + 0.025,
        f"{share * 100:.1f}%",
        ha="center",
        va="bottom",
        fontweight="bold",
        fontsize=10,
    )


axA.text(
    -0.17,
    1.08,
    "A",
    transform=axA.transAxes,
    fontsize=14,
    fontweight="bold",
)


# ============================================================
# PANEL B
# JOINT CLASSIFICATION
# ============================================================

axB = fig.add_subplot(gs[0, 1])


joint_counts = np.array(
    [
        neither_n,
        metric_only_n,
        context_only_n,
        both_n,
    ],
    dtype=float,
)

joint_shares = (
    joint_counts
    / joint_counts.sum()
)


joint_labels = [
    "Neither",
    "Metric only",
    "Context only",
    "Both",
]


bars = axB.bar(
    joint_labels,
    joint_shares,
    width=0.68,
)


axB.set_ylim(
    0,
    max(joint_shares) * 1.23,
)

axB.yaxis.set_major_formatter(
    PercentFormatter(1)
)

axB.set_ylabel(
    "Share of city-years"
)

axB.set_title(
    "Joint sensitivity structure",
    loc="left",
    fontweight="bold",
)


for bar, share, count in zip(
    bars,
    joint_shares,
    joint_counts.astype(int),
):

    axB.text(
        bar.get_x()
        + bar.get_width() / 2,
        share + 0.012,
        (
            f"{share * 100:.1f}%\n"
            f"n={count:,}"
        ),
        ha="center",
        va="bottom",
        fontsize=8.5,
    )


axB.tick_params(
    axis="x",
    rotation=18,
)


axB.text(
    -0.13,
    1.08,
    "B",
    transform=axB.transAxes,
    fontsize=14,
    fontweight="bold",
)


# ============================================================
# PANEL C
# CONTINUOUS ASSOCIATION
# ============================================================

axC = fig.add_subplot(
    gs[1, :]
)


x = df[
    "metric_sensitivity_range_pp"
].to_numpy()

y = df[
    "context_sensitivity_max_range_pp"
].to_numpy()


# Hexbin is preferable to raw scatter for 38,500 observations.
hb = axC.hexbin(
    x,
    y,
    gridsize=48,
    mincnt=1,
    bins="log",
    linewidths=0,
)


cbar = fig.colorbar(
    hb,
    ax=axC,
    pad=0.012,
    fraction=0.026,
)

cbar.set_label(
    "City-year density (log scale)"
)


axC.axvline(
    20,
    linewidth=0.9,
    linestyle="--",
    alpha=0.65,
)

axC.axhline(
    20,
    linewidth=0.9,
    linestyle="--",
    alpha=0.65,
)


axC.set_xlabel(
    "Metric sensitivity range (percentage points)"
)

axC.set_ylabel(
    "Context sensitivity range (percentage points)"
)

axC.set_title(
    "Metric and geographic-context sensitivity are weakly associated",
    loc="left",
    fontweight="bold",
)


axC.text(
    0.985,
    0.96,
    (
        f"Spearman ρ = {rho:.3f}\n"
        f"N = {n:,} city-years"
    ),
    transform=axC.transAxes,
    ha="right",
    va="top",
    fontsize=9.5,
    bbox={
        "boxstyle": "round,pad=0.35",
        "facecolor": "white",
        "edgecolor": "0.75",
        "alpha": 0.95,
    },
)


axC.text(
    -0.055,
    1.05,
    "C",
    transform=axC.transAxes,
    fontsize=14,
    fontweight="bold",
)


# ============================================================
# FIGURE TITLE / FOOTNOTE
# ============================================================

fig.suptitle(
    "Metric choice and geographic context capture distinct dimensions of heat-ranking sensitivity",
    x=0.07,
    y=0.985,
    ha="left",
    fontsize=14,
    fontweight="bold",
)


fig.text(
    0.07,
    0.012,
    (
        "Sensitivity is defined using a ≥20 percentage-point range. "
        "Metric sensitivity measures disagreement across UTCI, T2M, and NIGHT rankings; "
        "context sensitivity measures ranking shifts across geographic reference contexts. "
        "Dashed lines in panel C mark the 20-pp threshold."
    ),
    ha="left",
    va="bottom",
    fontsize=8,
    wrap=True,
)


fig.subplots_adjust(
    top=0.90,
    bottom=0.11,
    left=0.08,
    right=0.94,
)


# ============================================================
# EXPORT
# ============================================================

png = (
    OUTDIR
    / "Figure_4_metric_context_sensitivity.png"
)

pdf = (
    OUTDIR
    / "Figure_4_metric_context_sensitivity.pdf"
)

svg = (
    OUTDIR
    / "Figure_4_metric_context_sensitivity.svg"
)


fig.savefig(
    png,
    bbox_inches="tight",
)

fig.savefig(
    pdf,
    bbox_inches="tight",
)

fig.savefig(
    svg,
    bbox_inches="tight",
)


print("=" * 90)
print("FIGURE 4 COMPLETE")
print("=" * 90)

print(
    f"N city-years: {n:,}"
)

print(
    f"Metric-sensitive: "
    f"{metric_n:,} "
    f"({metric_n / n:.4%})"
)

print(
    f"Context-sensitive: "
    f"{context_n:,} "
    f"({context_n / n:.4%})"
)

print(
    f"Both: "
    f"{both_n:,} "
    f"({both_n / n:.4%})"
)

print(
    f"Metric only: "
    f"{metric_only_n:,}"
)

print(
    f"Context only: "
    f"{context_only_n:,}"
)

print(
    f"Neither: "
    f"{neither_n:,}"
)

print(
    f"Spearman rho: {rho:.6f}"
)

print("\nSaved:")
print(png.relative_to(ROOT))
print(pdf.relative_to(ROOT))
print(svg.relative_to(ROOT))

plt.close(fig)