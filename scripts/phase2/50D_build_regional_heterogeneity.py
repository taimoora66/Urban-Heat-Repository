"""
ORBIDENSE / HEAT Modeling
STEP 50D — Regional Heterogeneity of European Urban Heat Trends

Purpose
-------
Visualise frozen Step 47 subregional trend results for:
    - UTCI P95
    - T2M P95
    - Nighttime T2M P95

Main scientific quantities:
    1. Mean city trend by UN M49 European subregion
    2. Frozen bootstrap 95% CI around the regional mean
    3. Within-region P10–P90 spread
    4. Percentage of cities warming
    5. Percentage of cities with FDR-significant trends

IMPORTANT
---------
No city trend or regional statistic is re-estimated here.
All scientific values come directly from the frozen Step 47 table.
"""

from pathlib import Path
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = ROOT / "work" / "phase2_longterm"

INPUT_PATH = (
    PHASE2
    / "analysis"
    / "regional"
    / "phase2_subregion_metric_trend_summary.parquet"
)

STEP50 = PHASE2 / "visual_products" / "step50"

FIGURE_DIR = STEP50 / "figures"
SOURCE_DIR = STEP50 / "source_tables"
QA_DIR = STEP50 / "qa"

for directory in [
    FIGURE_DIR,
    SOURCE_DIR,
    QA_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


PNG_PATH = (
    FIGURE_DIR /
    "fig03_regional_heterogeneity.png"
)

PDF_PATH = (
    FIGURE_DIR /
    "fig03_regional_heterogeneity.pdf"
)

SOURCE_PATH = (
    SOURCE_DIR /
    "fig03_source.parquet"
)

SOURCE_CSV_PATH = (
    SOURCE_DIR /
    "fig03_source.csv"
)

QA_PATH = (
    QA_DIR /
    "step50D_figure03_qa.json"
)


# ============================================================
# CONFIG
# ============================================================

REGION_ORDER = [
    "Northern Europe",
    "Western Europe",
    "Eastern Europe",
    "Southern Europe",
    "Study exceptions",
]

METRIC_ORDER = [
    "UTCI",
    "T2M",
    "NIGHT",
]

METRIC_LABELS = {
    "UTCI": "UTCI P95",
    "T2M": "T2M P95",
    "NIGHT": "Nighttime T2M P95",
}

MARKERS = {
    "UTCI": "o",
    "T2M": "s",
    "NIGHT": "^",
}


# ============================================================
# LOAD
# ============================================================

print("=" * 86)
print("ORBIDENSE / HEAT MODELING")
print("STEP 50D — REGIONAL HETEROGENEITY FIGURE")
print("=" * 86)
print()

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

df = pd.read_parquet(INPUT_PATH)

print("Frozen Step 47 source:")
print(INPUT_PATH)
print()
print(f"Rows: {len(df):,}")
print()


# ============================================================
# HARD QA
# ============================================================

problems = []

required_columns = [
    "un_m49_subregion",
    "dimension",
    "cities",
    "mean_slope_c_per_decade",
    "mean_bootstrap_ci_low",
    "mean_bootstrap_ci_high",
    "median_slope_c_per_decade",
    "median_bootstrap_ci_low",
    "median_bootstrap_ci_high",
    "std_slope_c_per_decade",
    "iqr_slope_c_per_decade",
    "p10_slope_c_per_decade",
    "p90_slope_c_per_decade",
    "minimum_slope_c_per_decade",
    "maximum_slope_c_per_decade",
    "population_weighted_mean_slope_c_per_decade",
    "warming_cities",
    "warming_percent",
    "fdr_significant_cities",
    "fdr_significant_percent",
    "positive_fdr_significant_cities",
    "negative_fdr_significant_cities",
    "robust_direction_agreement_percent",
]

for col in required_columns:
    if col not in df.columns:
        problems.append(
            f"Missing required column: {col}"
        )


if len(df) != 15:
    problems.append(
        f"Regional table contains {len(df)} rows; expected 15."
    )


df["dimension"] = (
    df["dimension"]
    .astype(str)
    .str.upper()
)

observed_regions = sorted(
    df["un_m49_subregion"]
    .astype(str)
    .unique()
    .tolist()
)

observed_dimensions = sorted(
    df["dimension"]
    .unique()
    .tolist()
)

print("Regions:")
for region in observed_regions:
    print(" -", region)

print()
print("Dimensions:")
for dimension in observed_dimensions:
    print(" -", dimension)

print()


# We expect five frozen analysis groups.
if len(observed_regions) != 5:
    problems.append(
        f"Found {len(observed_regions)} regions; expected 5."
    )

for metric in METRIC_ORDER:

    n = int(
        (df["dimension"] == metric).sum()
    )

    if n != 5:
        problems.append(
            f"{metric}: {n} regional rows; expected 5."
        )


# Check CI ordering.
bad_ci = df[
    (
        df["mean_bootstrap_ci_low"]
        > df["mean_slope_c_per_decade"]
    )
    |
    (
        df["mean_bootstrap_ci_high"]
        < df["mean_slope_c_per_decade"]
    )
]

if len(bad_ci) > 0:
    problems.append(
        f"{len(bad_ci)} rows have mean outside bootstrap CI."
    )


# Percentages should be valid.
for col in [
    "warming_percent",
    "fdr_significant_percent",
    "robust_direction_agreement_percent",
]:

    if (
        (df[col] < 0)
        | (df[col] > 100)
    ).any():

        problems.append(
            f"{col} contains values outside 0–100."
        )


if problems:

    print("=" * 86)
    print("STEP 50D — FAIL")
    print("=" * 86)

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


# ============================================================
# RESOLVE REGION ORDER SAFELY
# ============================================================

# Do not silently invent names.
# Use preferred order where names match, then append any
# real frozen categories not already listed.

region_order = [
    r for r in REGION_ORDER
    if r in observed_regions
]

for region in observed_regions:

    if region not in region_order:
        region_order.append(region)


print("Plot order:")
for region in region_order:
    print(" -", region)

print()


# ============================================================
# SOURCE TABLE
# ============================================================

source = df.copy()

source["figure_id"] = "fig03"

source["region_plot_order"] = (
    source["un_m49_subregion"]
    .map({
        region: i
        for i, region in enumerate(region_order)
    })
)

source["metric_plot_order"] = (
    source["dimension"]
    .map({
        metric: i
        for i, metric in enumerate(METRIC_ORDER)
    })
)

source = source.sort_values(
    [
        "region_plot_order",
        "metric_plot_order",
    ]
).reset_index(drop=True)


source.to_parquet(
    SOURCE_PATH,
    index=False,
)

source.to_csv(
    SOURCE_CSV_PATH,
    index=False,
)


# ============================================================
# PRINT SCIENTIFIC TABLE
# ============================================================

display_cols = [
    "un_m49_subregion",
    "dimension",
    "cities",
    "mean_slope_c_per_decade",
    "mean_bootstrap_ci_low",
    "mean_bootstrap_ci_high",
    "warming_percent",
    "fdr_significant_percent",
]

print("Frozen regional results:")
print(
    source[display_cols]
    .to_string(index=False)
)
print()


# ============================================================
# FIGURE
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 15,
})


fig = plt.figure(
    figsize=(14, 10)
)

gs = fig.add_gridspec(
    nrows=2,
    ncols=2,
    height_ratios=[1.25, 1],
    hspace=0.36,
    wspace=0.25,
)

ax_main = fig.add_subplot(
    gs[0, :]
)

ax_warming = fig.add_subplot(
    gs[1, 0]
)

ax_fdr = fig.add_subplot(
    gs[1, 1]
)


# ============================================================
# PANEL A — REGIONAL TREND + BOOTSTRAP CI
# ============================================================

base_y = np.arange(
    len(region_order)
)

offsets = {
    "UTCI": -0.20,
    "T2M": 0.00,
    "NIGHT": 0.20,
}


for metric in METRIC_ORDER:

    metric_data = (
        source[
            source["dimension"] == metric
        ]
        .set_index("un_m49_subregion")
        .reindex(region_order)
    )

    y = (
        base_y
        + offsets[metric]
    )

    means = (
        metric_data[
            "mean_slope_c_per_decade"
        ]
        .to_numpy(dtype=float)
    )

    ci_low = (
        metric_data[
            "mean_bootstrap_ci_low"
        ]
        .to_numpy(dtype=float)
    )

    ci_high = (
        metric_data[
            "mean_bootstrap_ci_high"
        ]
        .to_numpy(dtype=float)
    )

    xerr = np.vstack([
        means - ci_low,
        ci_high - means,
    ])

    ax_main.errorbar(
        means,
        y,
        xerr=xerr,
        fmt=MARKERS[metric],
        markersize=6,
        capsize=3,
        linewidth=1.2,
        label=METRIC_LABELS[metric],
    )


ax_main.axvline(
    0,
    linestyle="--",
    linewidth=0.9,
    alpha=0.65,
)

ax_main.set_yticks(
    base_y
)

ax_main.set_yticklabels(
    region_order
)

ax_main.invert_yaxis()

ax_main.set_xlabel(
    "Mean city trend (°C per decade)"
)

ax_main.set_title(
    "(a) Regional mean city trends and bootstrap 95% confidence intervals",
    loc="left",
    fontweight="bold",
)

ax_main.grid(
    axis="x",
    alpha=0.20,
)

ax_main.spines["top"].set_visible(False)
ax_main.spines["right"].set_visible(False)

ax_main.legend(
    frameon=False,
    ncol=3,
    loc="lower right",
)


# Add city sample sizes.
for i, region in enumerate(region_order):

    region_rows = source[
        source["un_m49_subregion"] == region
    ]

    city_values = (
        region_rows["cities"]
        .dropna()
        .astype(int)
        .unique()
    )

    if len(city_values) == 1:

        ax_main.text(
            0.995,
            i,
            f"n={city_values[0]:,}",
            transform=ax_main.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8,
        )


# ============================================================
# PANEL B — WARMING PREVALENCE
# ============================================================

x = np.arange(
    len(region_order)
)

width = 0.23

metric_offsets = {
    "UTCI": -width,
    "T2M": 0,
    "NIGHT": width,
}


for metric in METRIC_ORDER:

    metric_data = (
        source[
            source["dimension"] == metric
        ]
        .set_index("un_m49_subregion")
        .reindex(region_order)
    )

    values = (
        metric_data[
            "warming_percent"
        ]
        .to_numpy(dtype=float)
    )

    ax_warming.bar(
        x + metric_offsets[metric],
        values,
        width=width,
        label=METRIC_LABELS[metric],
        alpha=0.82,
    )


ax_warming.set_ylim(
    0,
    105,
)

ax_warming.set_ylabel(
    "Cities with positive trend (%)"
)

ax_warming.set_xticks(x)

ax_warming.set_xticklabels(
    region_order,
    rotation=25,
    ha="right",
)

ax_warming.set_title(
    "(b) Prevalence of warming",
    loc="left",
    fontweight="bold",
)

ax_warming.grid(
    axis="y",
    alpha=0.20,
)

ax_warming.spines["top"].set_visible(False)
ax_warming.spines["right"].set_visible(False)


# ============================================================
# PANEL C — FDR SIGNIFICANCE
# ============================================================

for metric in METRIC_ORDER:

    metric_data = (
        source[
            source["dimension"] == metric
        ]
        .set_index("un_m49_subregion")
        .reindex(region_order)
    )

    values = (
        metric_data[
            "fdr_significant_percent"
        ]
        .to_numpy(dtype=float)
    )

    ax_fdr.bar(
        x + metric_offsets[metric],
        values,
        width=width,
        label=METRIC_LABELS[metric],
        alpha=0.82,
    )


ax_fdr.set_ylim(
    0,
    105,
)

ax_fdr.set_ylabel(
    "FDR-significant cities (%)"
)

ax_fdr.set_xticks(x)

ax_fdr.set_xticklabels(
    region_order,
    rotation=25,
    ha="right",
)

ax_fdr.set_title(
    "(c) Statistical prevalence after FDR correction",
    loc="left",
    fontweight="bold",
)

ax_fdr.grid(
    axis="y",
    alpha=0.20,
)

ax_fdr.spines["top"].set_visible(False)
ax_fdr.spines["right"].set_visible(False)


# ============================================================
# GLOBAL TITLE / NOTE
# ============================================================

fig.suptitle(
    "Regional heterogeneity of European urban heat trends, 1991–2025",
    fontweight="bold",
    y=0.985,
)


fig.text(
    0.5,
    0.012,
    (
        "Panel (a) uses the frozen Step 47 mean city trend and its bootstrap "
        "95% confidence interval. Panels (b–c) report the percentage of "
        "cities with positive trends and HAC trends significant after "
        "Benjamini–Hochberg FDR correction. Study-exception cities, where "
        "present, are retained as their own analysis category and should "
        "not be interpreted as a fifth comparable UN European macroregion."
    ),
    ha="center",
    va="bottom",
    fontsize=8.5,
    wrap=True,
)


plt.subplots_adjust(
    left=0.12,
    right=0.97,
    top=0.92,
    bottom=0.15,
)


fig.savefig(
    PNG_PATH,
    dpi=350,
    bbox_inches="tight",
)

fig.savefig(
    PDF_PATH,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# QA
# ============================================================

qa_problems = []


if len(source) != 15:
    qa_problems.append(
        f"Figure source contains {len(source)} rows; expected 15."
    )


for metric in METRIC_ORDER:

    subset = source[
        source["dimension"] == metric
    ]

    if len(subset) != 5:
        qa_problems.append(
            f"{metric}: {len(subset)} rows; expected 5."
        )


if source[
    [
        "mean_slope_c_per_decade",
        "mean_bootstrap_ci_low",
        "mean_bootstrap_ci_high",
        "warming_percent",
        "fdr_significant_percent",
    ]
].isna().any().any():

    qa_problems.append(
        "Missing values exist in plotted scientific quantities."
    )


for path in [
    PNG_PATH,
    PDF_PATH,
    SOURCE_PATH,
    SOURCE_CSV_PATH,
]:

    if not path.exists():

        qa_problems.append(
            f"Missing expected output: {path}"
        )

    elif path.stat().st_size == 0:

        qa_problems.append(
            f"Empty output: {path}"
        )


qa = {
    "step": "50D",
    "figure": "fig03",

    "created_utc":
        datetime.now(timezone.utc).isoformat(),

    "source_rows":
        int(len(source)),

    "regions":
        region_order,

    "dimensions":
        METRIC_ORDER,

    "regional_results": [],

    "hard_problem_count":
        len(qa_problems),

    "hard_problems":
        qa_problems,
}


for _, row in source.iterrows():

    qa["regional_results"].append({
        "region":
            str(row["un_m49_subregion"]),

        "dimension":
            str(row["dimension"]),

        "cities":
            int(row["cities"]),

        "mean_slope_c_per_decade":
            float(row["mean_slope_c_per_decade"]),

        "bootstrap_ci_low":
            float(row["mean_bootstrap_ci_low"]),

        "bootstrap_ci_high":
            float(row["mean_bootstrap_ci_high"]),

        "warming_percent":
            float(row["warming_percent"]),

        "fdr_significant_percent":
            float(row["fdr_significant_percent"]),
    })


with QA_PATH.open(
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        qa,
        f,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# STATUS
# ============================================================

print("=" * 86)

if qa_problems:

    print("STEP 50D — FAIL")
    print("=" * 86)

    for problem in qa_problems:
        print(" -", problem)

    raise SystemExit(1)


print("STEP 50D — PASS")
print("=" * 86)
print()

print("FIGURE 3 CREATED")
print()

print("PNG:")
print(PNG_PATH)

print()
print("PDF:")
print(PDF_PATH)

print()
print("MACHINE-READABLE SOURCE:")
print(SOURCE_PATH)

print()
print("QA:")
print(QA_PATH)

print()
print(
    "READY FOR STEP 50E — "
    "METRIC DISAGREEMENT THROUGH TIME"
)