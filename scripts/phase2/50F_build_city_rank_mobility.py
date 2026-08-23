"""
ORBIDENSE / HEAT MODELING
STEP 50F — CITY RANK MOBILITY
Publication-quality visual version

Scientific authority
--------------------
Frozen Step 46 analytical outputs.

This script:
- DOES NOT recompute annual city rankings
- DOES NOT change Step 46 results
- DOES NOT hard-code expected scientific results
- validates frozen analytical data
- produces a clean publication-quality Figure 5
- writes machine-readable source tables
- writes a manuscript-ready caption
- writes QA metadata
"""

from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = ROOT / "work" / "phase2_longterm"

RANK_DIR = PHASE2 / "analysis" / "rank_mobility"

MOBILITY_PATH = (
    RANK_DIR
    / "phase2_city_metric_rank_mobility.parquet"
)

CROSSMETRIC_PATH = (
    RANK_DIR
    / "phase2_city_crossmetric_rank_mobility.parquet"
)

STEP50 = (
    PHASE2
    / "visual_products"
    / "step50"
)

FIGURE_DIR = STEP50 / "figures"
SOURCE_DIR = STEP50 / "source_tables"
QA_DIR = STEP50 / "qa"
CAPTION_DIR = STEP50 / "captions"

for directory in [
    FIGURE_DIR,
    SOURCE_DIR,
    QA_DIR,
    CAPTION_DIR,
]:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )


PNG_PATH = (
    FIGURE_DIR
    / "fig05_city_rank_mobility.png"
)

PDF_PATH = (
    FIGURE_DIR
    / "fig05_city_rank_mobility.pdf"
)

SOURCE_PATH = (
    SOURCE_DIR
    / "fig05_source.parquet"
)

SOURCE_CSV_PATH = (
    SOURCE_DIR
    / "fig05_source.csv"
)

CROSSMETRIC_SOURCE_PATH = (
    SOURCE_DIR
    / "fig05_crossmetric_source.parquet"
)

SUMMARY_PATH = (
    SOURCE_DIR
    / "fig05_metric_summary.parquet"
)

SUMMARY_CSV_PATH = (
    SOURCE_DIR
    / "fig05_metric_summary.csv"
)

CAPTION_PATH = (
    CAPTION_DIR
    / "fig05_caption.txt"
)

QA_PATH = (
    QA_DIR
    / "step50F_figure05_qa.json"
)


# ============================================================
# 2. CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_METRIC_ROWS = 3300
EXPECTED_CROSSMETRIC_ROWS = 1100

METRIC_ORDER = [
    "UTCI",
    "T2M",
    "NIGHT",
]

METRIC_SHORT_LABELS = {
    "UTCI": "UTCI",
    "T2M": "T2M",
    "NIGHT": "Night",
}


# ============================================================
# 3. PUBLICATION VISUAL STANDARD
# ============================================================

plt.rcParams.update({

    # Typography
    "font.family": "sans-serif",
    "font.sans-serif": [
        "Arial",
        "DejaVu Sans",
    ],

    "font.size": 10.5,

    "axes.titlesize": 11.5,
    "axes.titleweight": "semibold",

    "axes.labelsize": 10.5,
    "axes.labelweight": "normal",

    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,

    "legend.fontsize": 9,

    "figure.titlesize": 15,
    "figure.titleweight": "semibold",

    # Lines
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,

    # Vector export
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    # Save
    "savefig.bbox": "tight",
})


# ============================================================
# 4. HELPERS
# ============================================================

def clean_axis(ax):
    """
    Apply common publication styling.
    """

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(
        axis="both",
        which="major",
        length=3.5,
        width=0.8,
    )

    ax.set_axisbelow(True)


def add_panel_title(
    ax,
    letter,
    title,
):
    """
    Consistent panel title.
    """

    ax.set_title(
        f"({letter})  {title}",
        loc="left",
        pad=10,
        fontweight="semibold",
    )


def metric_boxplot(
    ax,
    dataframe,
    column,
):
    """
    Draw a consistent boxplot for the three metrics.
    """

    values = [

        dataframe.loc[
            dataframe["dimension"] == metric,
            column,
        ]
        .dropna()
        .to_numpy(dtype=float)

        for metric in METRIC_ORDER
    ]

    bp = ax.boxplot(
        values,
        tick_labels=[
            METRIC_SHORT_LABELS[m]
            for m in METRIC_ORDER
        ],
        widths=0.52,
        showfliers=False,
        patch_artist=True,
        medianprops={
            "linewidth": 1.4,
        },
        boxprops={
            "linewidth": 0.9,
        },
        whiskerprops={
            "linewidth": 0.9,
        },
        capprops={
            "linewidth": 0.9,
        },
    )

    # Keep fills subtle and neutral.
    for box in bp["boxes"]:
        box.set_alpha(0.18)

    return bp


# ============================================================
# 5. START
# ============================================================

print("=" * 92)
print("ORBIDENSE / HEAT MODELING")
print("STEP 50F — CITY RANK MOBILITY")
print("PUBLICATION-QUALITY VISUAL VERSION")
print("=" * 92)
print()


# ============================================================
# 6. LOAD FROZEN STEP 46 INPUTS
# ============================================================

if not MOBILITY_PATH.exists():

    raise FileNotFoundError(
        f"Missing frozen Step 46 source:\n"
        f"{MOBILITY_PATH}"
    )


if not CROSSMETRIC_PATH.exists():

    raise FileNotFoundError(
        f"Missing frozen Step 46 source:\n"
        f"{CROSSMETRIC_PATH}"
    )


mobility = pd.read_parquet(
    MOBILITY_PATH
)

crossmetric = pd.read_parquet(
    CROSSMETRIC_PATH
)


mobility["dimension"] = (
    mobility["dimension"]
    .astype(str)
    .str.strip()
    .str.upper()
)


print("Frozen Step 46 metric-level source:")
print(MOBILITY_PATH)
print(f"Rows: {len(mobility):,}")
print()

print("Frozen Step 46 cross-metric source:")
print(CROSSMETRIC_PATH)
print(f"Rows: {len(crossmetric):,}")
print()


# ============================================================
# 7. REQUIRED COLUMNS
# ============================================================

required_metric_columns = [

    "city_id",
    "dimension",

    "rank_1991",
    "rank_2025",

    "endpoint_rank_change",
    "endpoint_absolute_rank_change",

    "mean_rank",
    "median_rank",

    "rank_sd",

    "minimum_rank",
    "maximum_rank",
    "rank_range",

    "mean_annual_absolute_rank_change",
    "median_annual_absolute_rank_change",
    "maximum_annual_absolute_rank_change",

    "top_decile_years",
    "top_decile_percent",

    "bottom_decile_years",
    "bottom_decile_percent",

    "longest_top_decile_run",
    "longest_bottom_decile_run",

    "top_decile_entries",
    "top_decile_exits",

    "bottom_decile_entries",
    "bottom_decile_exits",

    "ever_top_decile",
    "always_top_decile",

    "ever_bottom_decile",
    "always_bottom_decile",

    "mean_percentile",
    "percentile_sd",
    "percentile_range",

    "city_name",
    "country",
    "un_m49_subregion",

    "population_2025",

    "scope_latitude",
    "scope_longitude",
]


required_crossmetric_columns = [

    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "population_2025",

    "night_endpoint_rank_change",
    "t2m_endpoint_rank_change",
    "utci_endpoint_rank_change",

    "night_endpoint_absolute_rank_change",
    "t2m_endpoint_absolute_rank_change",
    "utci_endpoint_absolute_rank_change",

    "night_mean_rank",
    "t2m_mean_rank",
    "utci_mean_rank",

    "night_rank_sd",
    "t2m_rank_sd",
    "utci_rank_sd",

    "night_rank_range",
    "t2m_rank_range",
    "utci_rank_range",

    "night_mean_annual_absolute_rank_change",
    "t2m_mean_annual_absolute_rank_change",
    "utci_mean_annual_absolute_rank_change",

    "night_top_decile_years",
    "t2m_top_decile_years",
    "utci_top_decile_years",

    "night_longest_top_decile_run",
    "t2m_longest_top_decile_run",
    "utci_longest_top_decile_run",

    "night_mean_percentile",
    "t2m_mean_percentile",
    "utci_mean_percentile",

    "night_percentile_sd",
    "t2m_percentile_sd",
    "utci_percentile_sd",

    "night_percentile_range",
    "t2m_percentile_range",
    "utci_percentile_range",

    "endpoint_change_range_across_metrics",
    "rank_sd_range_across_metrics",
    "mean_rank_range_across_metrics",
    "top_decile_year_range_across_metrics",
]


# ============================================================
# 8. SCIENTIFIC INPUT QA
# ============================================================

problems = []


# ------------------------------------------------------------
# Missing columns
# ------------------------------------------------------------

for column in required_metric_columns:

    if column not in mobility.columns:

        problems.append(
            f"Missing metric-level column: {column}"
        )


for column in required_crossmetric_columns:

    if column not in crossmetric.columns:

        problems.append(
            f"Missing cross-metric column: {column}"
        )


if problems:

    print("Required-column QA failed.")

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


# ------------------------------------------------------------
# Row counts
# ------------------------------------------------------------

if len(mobility) != EXPECTED_METRIC_ROWS:

    problems.append(
        f"Metric-level rows = {len(mobility):,}; "
        f"expected {EXPECTED_METRIC_ROWS:,}."
    )


if len(crossmetric) != EXPECTED_CROSSMETRIC_ROWS:

    problems.append(
        f"Cross-metric rows = {len(crossmetric):,}; "
        f"expected {EXPECTED_CROSSMETRIC_ROWS:,}."
    )


# ------------------------------------------------------------
# Dimensions
# ------------------------------------------------------------

observed_dimensions = set(
    mobility["dimension"]
    .dropna()
    .unique()
)


if observed_dimensions != set(METRIC_ORDER):

    problems.append(
        "Unexpected heat dimensions: "
        f"{sorted(observed_dimensions)}"
    )


# ------------------------------------------------------------
# City counts
# ------------------------------------------------------------

for metric in METRIC_ORDER:

    subset = mobility.loc[
        mobility["dimension"] == metric
    ]

    n_rows = len(subset)

    n_cities = (
        subset["city_id"]
        .nunique()
    )

    if n_rows != EXPECTED_CITIES:

        problems.append(
            f"{metric}: {n_rows:,} rows; "
            f"expected {EXPECTED_CITIES:,}."
        )

    if n_cities != EXPECTED_CITIES:

        problems.append(
            f"{metric}: {n_cities:,} unique cities; "
            f"expected {EXPECTED_CITIES:,}."
        )

    if (
        subset["city_id"]
        .duplicated()
        .any()
    ):

        problems.append(
            f"{metric}: duplicate city IDs detected."
        )


# ------------------------------------------------------------
# City universe
# ------------------------------------------------------------

metric_city_ids = set(
    mobility["city_id"]
    .astype(str)
)

crossmetric_city_ids = set(
    crossmetric["city_id"]
    .astype(str)
)


if metric_city_ids != crossmetric_city_ids:

    problems.append(
        "City universe differs between "
        "metric and cross-metric frozen tables."
    )


# ------------------------------------------------------------
# Rank range identity
# ------------------------------------------------------------

rank_range_expected = (
    mobility["maximum_rank"]
    - mobility["minimum_rank"]
)


rank_range_difference = np.abs(
    mobility["rank_range"]
    - rank_range_expected
)


if (
    rank_range_difference > 1e-8
).any():

    problems.append(
        "rank_range != maximum_rank - minimum_rank."
    )


# ------------------------------------------------------------
# Endpoint absolute change identity
# ------------------------------------------------------------

endpoint_abs_expected = np.abs(
    mobility["endpoint_rank_change"]
)


endpoint_abs_difference = np.abs(
    mobility["endpoint_absolute_rank_change"]
    - endpoint_abs_expected
)


if (
    endpoint_abs_difference > 1e-8
).any():

    problems.append(
        "endpoint_absolute_rank_change != "
        "abs(endpoint_rank_change)."
    )


# ------------------------------------------------------------
# Valid rank universe
# ------------------------------------------------------------

for column in [

    "rank_1991",
    "rank_2025",
    "minimum_rank",
    "maximum_rank",

]:

    invalid = (
        (mobility[column] < 1)
        |
        (
            mobility[column]
            > EXPECTED_CITIES
        )
    )

    if invalid.any():

        problems.append(
            f"{column} contains values outside "
            f"1–{EXPECTED_CITIES}."
        )


# ------------------------------------------------------------
# Year-count validity
# ------------------------------------------------------------

for column in [

    "top_decile_years",
    "bottom_decile_years",
    "longest_top_decile_run",
    "longest_bottom_decile_run",

]:

    invalid = (
        (mobility[column] < 0)
        |
        (
            mobility[column]
            > EXPECTED_YEARS
        )
    )

    if invalid.any():

        problems.append(
            f"{column} contains values outside "
            f"0–{EXPECTED_YEARS}."
        )


# ------------------------------------------------------------
# Percentage validity
# ------------------------------------------------------------

for column in [

    "top_decile_percent",
    "bottom_decile_percent",
    "mean_percentile",

]:

    invalid = (
        (mobility[column] < 0)
        |
        (mobility[column] > 100)
    )

    if invalid.any():

        problems.append(
            f"{column} contains values outside 0–100."
        )


# ------------------------------------------------------------
# Nonnegative mobility
# ------------------------------------------------------------

for column in [

    "endpoint_absolute_rank_change",
    "rank_sd",
    "rank_range",

    "mean_annual_absolute_rank_change",
    "median_annual_absolute_rank_change",
    "maximum_annual_absolute_rank_change",

    "percentile_sd",
    "percentile_range",

]:

    if (
        mobility[column] < 0
    ).any():

        problems.append(
            f"{column} contains negative values."
        )


# ------------------------------------------------------------
# Boolean consistency
# ------------------------------------------------------------

invalid_always_top = (
    mobility["always_top_decile"]
    &
    ~mobility["ever_top_decile"]
)


if invalid_always_top.any():

    problems.append(
        "always_top_decile inconsistent with ever_top_decile."
    )


invalid_always_bottom = (
    mobility["always_bottom_decile"]
    &
    ~mobility["ever_bottom_decile"]
)


if invalid_always_bottom.any():

    problems.append(
        "always_bottom_decile inconsistent "
        "with ever_bottom_decile."
    )


# ============================================================
# 9. STOP ON SCIENTIFIC QA FAILURE
# ============================================================

if problems:

    print("=" * 92)
    print("STEP 50F — INPUT QA FAIL")
    print("=" * 92)

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


print("Frozen Step 46 scientific QA: PASS")
print()


# ============================================================
# 10. PREPARE FIGURE SOURCE
# ============================================================

source = mobility.copy()

source["figure_id"] = "fig05"

source["metric_plot_order"] = (
    source["dimension"]
    .map({
        metric: index
        for index, metric
        in enumerate(METRIC_ORDER)
    })
)


source = (
    source
    .sort_values(
        [
            "metric_plot_order",
            "city_id",
        ]
    )
    .reset_index(drop=True)
)


crossmetric_source = crossmetric.copy()

crossmetric_source[
    "figure_id"
] = "fig05"


# ============================================================
# 11. METRIC SUMMARY
# ============================================================

summary_rows = []


for metric in METRIC_ORDER:

    data = source.loc[
        source["dimension"] == metric
    ]


    summary_rows.append({

        "dimension":
            metric,

        "cities":
            int(
                data["city_id"]
                .nunique()
            ),

        "mean_rank_range":
            float(
                data["rank_range"]
                .mean()
            ),

        "median_rank_range":
            float(
                data["rank_range"]
                .median()
            ),

        "p10_rank_range":
            float(
                data["rank_range"]
                .quantile(0.10)
            ),

        "p90_rank_range":
            float(
                data["rank_range"]
                .quantile(0.90)
            ),

        "mean_rank_sd":
            float(
                data["rank_sd"]
                .mean()
            ),

        "mean_annual_absolute_rank_change":
            float(
                data[
                    "mean_annual_absolute_rank_change"
                ].mean()
            ),

        "median_annual_absolute_rank_change":
            float(
                data[
                    "mean_annual_absolute_rank_change"
                ].median()
            ),

        "mean_endpoint_absolute_rank_change":
            float(
                data[
                    "endpoint_absolute_rank_change"
                ].mean()
            ),

        "median_endpoint_absolute_rank_change":
            float(
                data[
                    "endpoint_absolute_rank_change"
                ].median()
            ),

        "ever_top_decile_cities":
            int(
                data[
                    "ever_top_decile"
                ].sum()
            ),

        "always_top_decile_cities":
            int(
                data[
                    "always_top_decile"
                ].sum()
            ),

        "ever_bottom_decile_cities":
            int(
                data[
                    "ever_bottom_decile"
                ].sum()
            ),

        "always_bottom_decile_cities":
            int(
                data[
                    "always_bottom_decile"
                ].sum()
            ),

        "mean_top_decile_years":
            float(
                data[
                    "top_decile_years"
                ].mean()
            ),

        "median_top_decile_years":
            float(
                data[
                    "top_decile_years"
                ].median()
            ),

        "mean_longest_top_decile_run":
            float(
                data[
                    "longest_top_decile_run"
                ].mean()
            ),
    })


summary = pd.DataFrame(
    summary_rows
)


# ============================================================
# 12. SAVE MACHINE-READABLE SOURCES
# ============================================================

source.to_parquet(
    SOURCE_PATH,
    index=False,
)

source.to_csv(
    SOURCE_CSV_PATH,
    index=False,
)

crossmetric_source.to_parquet(
    CROSSMETRIC_SOURCE_PATH,
    index=False,
)

summary.to_parquet(
    SUMMARY_PATH,
    index=False,
)

summary.to_csv(
    SUMMARY_CSV_PATH,
    index=False,
)


# ============================================================
# 13. PRINT SCIENTIFIC SUMMARY
# ============================================================

print("=" * 92)
print("FROZEN STEP 46 RESULTS USED IN FIGURE 5")
print("=" * 92)
print()


display_columns = [

    "dimension",
    "cities",

    "mean_rank_range",
    "median_rank_range",

    "mean_annual_absolute_rank_change",

    "mean_endpoint_absolute_rank_change",

    "ever_top_decile_cities",
    "always_top_decile_cities",
]


print(
    summary[
        display_columns
    ].to_string(
        index=False
    )
)

print()


# ============================================================
# 14. FIGURE
# ============================================================
#
# Important:
# Do NOT put long methodological prose inside the figure.
# Figure = visual result.
# Caption = definitions/method.
# ============================================================

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12.2, 8.6),
)


fig.subplots_adjust(
    left=0.085,
    right=0.975,
    bottom=0.095,
    top=0.875,
    wspace=0.30,
    hspace=0.42,
)


# ============================================================
# 15. FIGURE TITLE
# ============================================================

fig.suptitle(
    "European city heat rankings are dynamic and metric-dependent",
    x=0.085,
    y=0.965,
    ha="left",
)


fig.text(
    0.085,
    0.925,
    "1,100 European cities  ·  1991–2025",
    fontsize=10.5,
    ha="left",
    va="center",
)


# ============================================================
# PANEL A — TOTAL RANK MOBILITY
# ============================================================

ax = axes[0, 0]

metric_boxplot(
    ax,
    source,
    "rank_range",
)

add_panel_title(
    ax,
    "a",
    "Total rank mobility",
)

ax.set_ylabel(
    "Rank range (places)"
)

ax.set_xlabel("")

ax.yaxis.grid(
    True,
    linewidth=0.6,
    alpha=0.18,
)

clean_axis(ax)


# Compact summary above plot.
mean_text_a = (
    f"Mean:  "
    f"UTCI {summary.loc[summary['dimension']=='UTCI', 'mean_rank_range'].iloc[0]:.0f}"
    f"   ·   "
    f"T2M {summary.loc[summary['dimension']=='T2M', 'mean_rank_range'].iloc[0]:.0f}"
    f"   ·   "
    f"Night {summary.loc[summary['dimension']=='NIGHT', 'mean_rank_range'].iloc[0]:.0f}"
)


ax.text(
    0.5,
    1.015,
    mean_text_a,
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=8.7,
)


# ============================================================
# PANEL B — ANNUAL RANK MOBILITY
# ============================================================

ax = axes[0, 1]

metric_boxplot(
    ax,
    source,
    "mean_annual_absolute_rank_change",
)

add_panel_title(
    ax,
    "b",
    "Year-to-year rank mobility",
)

ax.set_ylabel(
    "Mean annual rank change (places)"
)

ax.set_xlabel("")

ax.yaxis.grid(
    True,
    linewidth=0.6,
    alpha=0.18,
)

clean_axis(ax)


mean_text_b = (
    f"Mean:  "
    f"UTCI "
    f"{summary.loc[summary['dimension']=='UTCI', 'mean_annual_absolute_rank_change'].iloc[0]:.0f}"
    f"   ·   "
    f"T2M "
    f"{summary.loc[summary['dimension']=='T2M', 'mean_annual_absolute_rank_change'].iloc[0]:.0f}"
    f"   ·   "
    f"Night "
    f"{summary.loc[summary['dimension']=='NIGHT', 'mean_annual_absolute_rank_change'].iloc[0]:.0f}"
)


ax.text(
    0.5,
    1.015,
    mean_text_b,
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=8.7,
)


# ============================================================
# PANEL C — TOP-DECILE PERSISTENCE
# ============================================================

ax = axes[1, 0]

metric_boxplot(
    ax,
    source,
    "top_decile_years",
)

add_panel_title(
    ax,
    "c",
    "Top-decile persistence",
)

ax.set_ylabel(
    "Years in European top decile"
)

ax.set_xlabel("")

ax.set_ylim(
    -1,
    36,
)

ax.yaxis.grid(
    True,
    linewidth=0.6,
    alpha=0.18,
)

clean_axis(ax)


# Compact, non-overlapping information strip.
top_stats = []


for metric in METRIC_ORDER:

    row = summary.loc[
        summary["dimension"] == metric
    ].iloc[0]

    top_stats.append(
        (
            f"{METRIC_SHORT_LABELS[metric]}: "
            f"{int(row['ever_top_decile_cities'])} ever"
            f" / "
            f"{int(row['always_top_decile_cities'])} persistent"
        )
    )


ax.text(
    0.5,
    1.015,
    "   ·   ".join(top_stats),
    transform=ax.transAxes,
    ha="center",
    va="bottom",
    fontsize=8.1,
)


# ============================================================
# PANEL D — CROSS-METRIC TRAJECTORY DISAGREEMENT
# ============================================================

ax = axes[1, 1]


x = (
    crossmetric_source[
        "mean_rank_range_across_metrics"
    ]
    .astype(float)
    .to_numpy()
)

y = (
    crossmetric_source[
        "endpoint_change_range_across_metrics"
    ]
    .astype(float)
    .to_numpy()
)


population = (
    crossmetric_source[
        "population_2025"
    ]
    .astype(float)
)


population_median = (
    population
    .dropna()
    .median()
)


if not np.isfinite(
    population_median
):

    population_median = 1.0


population = (
    population
    .fillna(
        population_median
    )
    .clip(lower=1)
    .to_numpy()
)


max_population = np.nanmax(
    population
)


if (
    not np.isfinite(max_population)
    or max_population <= 0
):

    max_population = 1.0


point_sizes = (
    9
    +
    23
    * (
        np.sqrt(population)
        /
        np.sqrt(max_population)
    )
)


ax.scatter(
    x,
    y,
    s=point_sizes,
    alpha=0.32,
    linewidths=0,
)


median_x = float(
    np.nanmedian(x)
)

median_y = float(
    np.nanmedian(y)
)


ax.axvline(
    median_x,
    linestyle="--",
    linewidth=0.8,
    alpha=0.45,
)

ax.axhline(
    median_y,
    linestyle="--",
    linewidth=0.8,
    alpha=0.45,
)


add_panel_title(
    ax,
    "d",
    "Cross-metric trajectory disagreement",
)


ax.set_xlabel(
    "Range of mean rank across metrics (places)"
)

ax.set_ylabel(
    "Range of endpoint rank change\n"
    "across metrics (places)"
)


ax.grid(
    True,
    linewidth=0.6,
    alpha=0.14,
)


clean_axis(ax)


# Keep annotation in empty upper-right region,
# rather than directly on the data cloud.
ax.text(
    0.97,
    0.96,
    (
        f"Median mean-rank range: {median_x:.0f}\n"
        f"Median endpoint-change range: {median_y:.0f}"
    ),
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=8.7,
    linespacing=1.4,
)


# ============================================================
# 16. SMALL FIGURE FOOTER
# ============================================================

fig.text(
    0.085,
    0.035,
    (
        "Rank range = maximum minus minimum annual city rank. "
        "Full definitions and methods are provided in the figure caption."
    ),
    fontsize=8.5,
    ha="left",
    va="center",
)


# ============================================================
# 17. SAVE FIGURE
# ============================================================

fig.savefig(
    PNG_PATH,
    dpi=320,
    facecolor="white",
)

fig.savefig(
    PDF_PATH,
    facecolor="white",
)

plt.close(fig)


# ============================================================
# 18. MANUSCRIPT-READY CAPTION
# ============================================================

caption = f"""
Figure 5. European city heat rankings are dynamic and metric-dependent.

Rank mobility among {EXPECTED_CITIES:,} harmonised European urban centres
during 1991–2025, based on frozen Step 46 analytical outputs.

(a) Total rank mobility, measured as each city's range between its maximum
and minimum annual European rank during the 35-year study period.

(b) Typical year-to-year mobility, measured as each city's mean annual
absolute change in European rank.

(c) Persistence in the European top decile, measured as the number of years
each city occupied the highest-ranked 10% of the {EXPECTED_CITIES:,}-city
European distribution.

(d) Cross-metric disagreement in apparent city trajectories. The horizontal
axis shows the range of each city's mean rank across UTCI, T2M and nighttime
T2M, while the vertical axis shows the range of its 1991–2025 endpoint rank
change across those three heat dimensions. Point size is scaled by 2025
population for visual orientation only.

The three heat dimensions are UTCI, daytime 2-m air temperature (T2M), and
nighttime 2-m air temperature. All city-level rank quantities were calculated
previously in Step 46 and are treated here as frozen analytical outputs.
Figure 5 does not recompute annual rankings, percentile positions, or
top-decile membership.

Descriptive mean rank ranges are:
UTCI = {summary.loc[summary['dimension']=='UTCI', 'mean_rank_range'].iloc[0]:.2f} places;
T2M = {summary.loc[summary['dimension']=='T2M', 'mean_rank_range'].iloc[0]:.2f} places;
Night = {summary.loc[summary['dimension']=='NIGHT', 'mean_rank_range'].iloc[0]:.2f} places.

Mean annual absolute rank changes are:
UTCI = {summary.loc[summary['dimension']=='UTCI', 'mean_annual_absolute_rank_change'].iloc[0]:.2f} places;
T2M = {summary.loc[summary['dimension']=='T2M', 'mean_annual_absolute_rank_change'].iloc[0]:.2f} places;
Night = {summary.loc[summary['dimension']=='NIGHT', 'mean_annual_absolute_rank_change'].iloc[0]:.2f} places.
""".strip()


CAPTION_PATH.write_text(
    caption,
    encoding="utf-8",
)


# ============================================================
# 19. OUTPUT QA
# ============================================================

qa_problems = []


expected_outputs = [

    PNG_PATH,
    PDF_PATH,

    SOURCE_PATH,
    SOURCE_CSV_PATH,

    CROSSMETRIC_SOURCE_PATH,

    SUMMARY_PATH,
    SUMMARY_CSV_PATH,

    CAPTION_PATH,
]


for path in expected_outputs:

    if not path.exists():

        qa_problems.append(
            f"Missing output: {path}"
        )

    elif path.stat().st_size == 0:

        qa_problems.append(
            f"Empty output: {path}"
        )


# Source integrity after writing.
written_source = pd.read_parquet(
    SOURCE_PATH
)


if len(written_source) != EXPECTED_METRIC_ROWS:

    qa_problems.append(
        "Written Figure 5 source has incorrect row count."
    )


if (
    written_source["city_id"]
    .nunique()
    != EXPECTED_CITIES
):

    qa_problems.append(
        "Written Figure 5 source has incorrect city count."
    )


# ============================================================
# 20. QA JSON
# ============================================================

qa_record = {

    "step":
        "50F",

    "figure":
        "fig05_city_rank_mobility",

    "status":
        (
            "PASS"
            if not qa_problems
            else "FAIL"
        ),

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "scientific_authority":
        "Frozen Step 46 rank-mobility outputs",

    "visual_standard":
        "Step 50 publication-quality standard v1",

    "study_period":
        "1991-2025",

    "expected_years":
        EXPECTED_YEARS,

    "cities":
        EXPECTED_CITIES,

    "metric_rows":
        int(
            len(source)
        ),

    "crossmetric_rows":
        int(
            len(crossmetric_source)
        ),

    "dimensions":
        METRIC_ORDER,

    "metric_summary":
        summary.to_dict(
            orient="records"
        ),

    "crossmetric_medians": {

        "mean_rank_range_across_metrics":
            median_x,

        "endpoint_change_range_across_metrics":
            median_y,
    },

    "qa_rules": [

        "3300 metric-level frozen rows",

        "1100 cross-metric frozen rows",

        "1100 unique cities per metric",

        "identical city universe between frozen sources",

        (
            "rank_range equals "
            "maximum_rank minus minimum_rank"
        ),

        (
            "endpoint_absolute_rank_change equals "
            "absolute endpoint_rank_change"
        ),

        "rank values constrained to 1-1100",

        "top/bottom decile years constrained to 0-35",

        "percentages constrained to 0-100",

        "machine-readable source files written",

        "PNG and vector PDF written",

        "manuscript-ready caption written",
    ],

    "problems":
        qa_problems,
}


with QA_PATH.open(
    "w",
    encoding="utf-8",
) as handle:

    json.dump(
        qa_record,
        handle,
        indent=2,
        ensure_ascii=False,
    )


# ============================================================
# 21. FINAL STATUS
# ============================================================

print("=" * 92)


if qa_problems:

    print("STEP 50F — FAIL")
    print("=" * 92)

    for problem in qa_problems:
        print(" -", problem)

    print()
    print("QA:")
    print(QA_PATH)

    raise SystemExit(1)


print("STEP 50F — PASS")
print("=" * 92)
print()


print("PUBLICATION FIGURE CREATED")
print()


print("PNG:")
print(PNG_PATH)
print()


print("VECTOR PDF:")
print(PDF_PATH)
print()


print("MACHINE-READABLE SOURCE:")
print(SOURCE_PATH)
print()


print("CROSS-METRIC SOURCE:")
print(CROSSMETRIC_SOURCE_PATH)
print()


print("METRIC SUMMARY:")
print(SUMMARY_PATH)
print()


print("MANUSCRIPT CAPTION:")
print(CAPTION_PATH)
print()


print("QA:")
print(QA_PATH)
print()


print("=" * 92)
print("HEADLINE RESULTS")
print("=" * 92)
print()


for _, row in summary.iterrows():

    metric = str(
        row["dimension"]
    )

    print(
        f"{metric:6s} | "
        f"mean rank range "
        f"{row['mean_rank_range']:.2f} | "
        f"median "
        f"{row['median_rank_range']:.1f} | "
        f"annual movement "
        f"{row['mean_annual_absolute_rank_change']:.2f} | "
        f"endpoint absolute change "
        f"{row['mean_endpoint_absolute_rank_change']:.2f} | "
        f"ever top decile "
        f"{int(row['ever_top_decile_cities'])} | "
        f"persistent top decile "
        f"{int(row['always_top_decile_cities'])}"
    )


print()
print(
    "READY FOR VISUAL INSPECTION OF FIGURE 5"
)