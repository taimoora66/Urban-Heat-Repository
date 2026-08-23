"""
ORBIDENSE / HEAT Modeling
STEP 50E — Metric Disagreement Through Time

Purpose
-------
Visualise how disagreement among the three frozen heat dimensions
changed across 1991–2025:

    UTCI P95
    T2M P95
    Nighttime T2M P95

The figure focuses on:
1. Mean signed pairwise metric differences
2. Mean absolute pairwise metric differences
3. Cross-city Spearman rank agreement
4. High-disagreement prevalence

IMPORTANT
---------
- Reads frozen Step 45 outputs.
- Does NOT recompute divergence metrics.
- Does NOT re-estimate regressions.
- Fitted lines are reconstructed only from frozen fitted endpoints.
- Trend statistics are copied directly from the frozen Step 45 table.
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

DIV_DIR = (
    PHASE2 /
    "analysis" /
    "divergence"
)

YEAR_PATH = (
    DIV_DIR /
    "phase2_divergence_europe_year_summary.parquet"
)

TREND_PATH = (
    DIV_DIR /
    "phase2_divergence_europe_trends.parquet"
)

STEP50 = (
    PHASE2 /
    "visual_products" /
    "step50"
)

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
    "fig04_metric_disagreement.png"
)

PDF_PATH = (
    FIGURE_DIR /
    "fig04_metric_disagreement.pdf"
)

SOURCE_PATH = (
    SOURCE_DIR /
    "fig04_source.parquet"
)

SOURCE_CSV_PATH = (
    SOURCE_DIR /
    "fig04_source.csv"
)

TREND_SOURCE_PATH = (
    SOURCE_DIR /
    "fig04_trend_statistics.parquet"
)

QA_PATH = (
    QA_DIR /
    "step50E_figure04_qa.json"
)


# ============================================================
# SERIES CONFIGURATION
# ============================================================

SIGNED = {
    "utci_minus_t2m_mean":
        "UTCI − T2M",

    "utci_minus_night_mean":
        "UTCI − night",

    "t2m_minus_night_mean":
        "T2M − night",
}


ABSOLUTE = {
    "utci_minus_t2m_mean_absolute":
        "|UTCI − T2M|",

    "utci_minus_night_mean_absolute":
        "|UTCI − night|",

    "t2m_minus_night_mean_absolute":
        "|T2M − night|",
}


SPEARMAN = {
    "spearman_utci_t2m":
        "UTCI vs T2M",

    "spearman_utci_night":
        "UTCI vs night",

    "spearman_t2m_night":
        "T2M vs night",
}


# ============================================================
# HELPERS
# ============================================================

def reconstruct_frozen_fit(
    years,
    fitted_start,
    fitted_end,
):
    """
    Reconstruct frozen Step 45 fitted line from its stored
    start and end values.

    No regression is performed.
    """

    years = np.asarray(
        years,
        dtype=float,
    )

    fraction = (
        (years - years.min()) /
        (years.max() - years.min())
    )

    return (
        fitted_start
        + fraction
        * (fitted_end - fitted_start)
    )


def find_trend_row(
    trends,
    measure,
):
    """
    Require exact frozen Step 45 measure match.
    """

    rows = trends[
        trends["measure"]
        .astype(str)
        .eq(measure)
    ]

    if len(rows) != 1:

        raise RuntimeError(
            f"Expected exactly one trend row for "
            f"{measure!r}; found {len(rows)}."
        )

    return rows.iloc[0]


# ============================================================
# LOAD
# ============================================================

print("=" * 88)
print("ORBIDENSE / HEAT MODELING")
print("STEP 50E — METRIC DISAGREEMENT THROUGH TIME")
print("=" * 88)
print()

if not YEAR_PATH.exists():
    raise FileNotFoundError(YEAR_PATH)

if not TREND_PATH.exists():
    raise FileNotFoundError(TREND_PATH)

annual = pd.read_parquet(YEAR_PATH)
trends = pd.read_parquet(TREND_PATH)


print("Frozen annual divergence source:")
print(YEAR_PATH)
print(f"Rows: {len(annual):,}")
print()

print("Frozen divergence trend source:")
print(TREND_PATH)
print(f"Rows: {len(trends):,}")
print()


# ============================================================
# HARD QA
# ============================================================

problems = []


if len(annual) != 35:
    problems.append(
        f"Annual divergence rows = {len(annual)}; expected 35."
    )

if annual["year"].nunique() != 35:
    problems.append(
        "Annual divergence table does not contain 35 unique years."
    )

if int(annual["year"].min()) != 1991:
    problems.append(
        f"Minimum year = {annual['year'].min()}; expected 1991."
    )

if int(annual["year"].max()) != 2025:
    problems.append(
        f"Maximum year = {annual['year'].max()}; expected 2025."
    )


if "cities" in annual.columns:

    city_counts = sorted(
        annual["cities"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )

    if city_counts != [1100]:
        problems.append(
            f"Annual city counts = {city_counts}; expected [1100]."
        )


required_annual = (
    ["year", "cities"]
    + list(SIGNED.keys())
    + list(ABSOLUTE.keys())
    + list(SPEARMAN.keys())
    + [
        "mean_metric_percentile_range",
        "high_disagreement_percent",
        "high_agreement_percent",
    ]
)


for col in required_annual:

    if col not in annual.columns:
        problems.append(
            f"Missing annual column: {col}"
        )


if len(trends) != 10:
    problems.append(
        f"Divergence trend rows = {len(trends)}; expected 10."
    )


required_trend = [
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
]


for col in required_trend:

    if col not in trends.columns:
        problems.append(
            f"Missing trend column: {col}"
        )


if problems:

    print("=" * 88)
    print("STEP 50E — FAIL")
    print("=" * 88)

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


annual = (
    annual
    .sort_values("year")
    .reset_index(drop=True)
)


# ============================================================
# INSPECT FROZEN TREND TABLE
# ============================================================

print("Available frozen Step 45 trend measures:")
print()

print(
    trends[
        [
            "measure",
            "label",
            "slope_units_per_decade",
            "hac_ci_low",
            "hac_ci_high",
            "hac_p_value",
        ]
    ].to_string(index=False)
)

print()


# ============================================================
# DETERMINE WHICH PLOTTED SERIES HAVE FROZEN TRENDS
# ============================================================

trend_lookup = {
    str(row["measure"]): row
    for _, row in trends.iterrows()
}


# ============================================================
# MACHINE-READABLE FIGURE SOURCE
# ============================================================

source_rows = []

years = annual["year"].to_numpy()


def add_series(
    column,
    label,
    panel,
    units,
):

    if column in trend_lookup:

        row = trend_lookup[column]

        fitted = reconstruct_frozen_fit(
            years,
            float(row["fitted_start"]),
            float(row["fitted_end"]),
        )

        slope = float(
            row["slope_units_per_decade"]
        )

        ci_low = float(
            row["hac_ci_low"]
        )

        ci_high = float(
            row["hac_ci_high"]
        )

        p_value = float(
            row["hac_p_value"]
        )

    else:

        fitted = np.full(
            len(years),
            np.nan,
        )

        slope = np.nan
        ci_low = np.nan
        ci_high = np.nan
        p_value = np.nan

    for i, year in enumerate(years):

        source_rows.append({
            "figure_id":
                "fig04",

            "panel":
                panel,

            "year":
                int(year),

            "measure":
                column,

            "label":
                label,

            "units":
                units,

            "observed_value":
                float(annual.loc[i, column]),

            "fitted_step45":
                (
                    float(fitted[i])
                    if np.isfinite(fitted[i])
                    else np.nan
                ),

            "slope_units_per_decade":
                slope,

            "hac_ci_low":
                ci_low,

            "hac_ci_high":
                ci_high,

            "hac_p_value":
                p_value,
        })


for column, label in SIGNED.items():

    add_series(
        column=column,
        label=label,
        panel="signed_difference",
        units="degC",
    )


for column, label in ABSOLUTE.items():

    add_series(
        column=column,
        label=label,
        panel="absolute_difference",
        units="degC",
    )


for column, label in SPEARMAN.items():

    add_series(
        column=column,
        label=label,
        panel="rank_agreement",
        units="spearman_rho",
    )


add_series(
    column="high_disagreement_percent",
    label="High disagreement",
    panel="disagreement_prevalence",
    units="percent",
)


figure_source = pd.DataFrame(
    source_rows
)


figure_source.to_parquet(
    SOURCE_PATH,
    index=False,
)

figure_source.to_csv(
    SOURCE_CSV_PATH,
    index=False,
)

trends.to_parquet(
    TREND_SOURCE_PATH,
    index=False,
)


# ============================================================
# PLOT HELPERS
# ============================================================

def plot_series_panel(
    ax,
    series_dict,
    panel,
    ylabel,
    title,
    zero_line=False,
    ylim=None,
):
    """
    Plot annual frozen series and, where Step 45 provides one,
    the frozen fitted trend.
    """

    panel_data = figure_source[
        figure_source["panel"] == panel
    ]

    for column, label in series_dict.items():

        data = panel_data[
            panel_data["measure"] == column
        ].sort_values("year")

        line = ax.plot(
            data["year"],
            data["observed_value"],
            marker="o",
            markersize=2.7,
            linewidth=1.25,
            label=label,
        )[0]

        fit = data[
            "fitted_step45"
        ].to_numpy(dtype=float)

        if np.isfinite(fit).any():

            ax.plot(
                data["year"],
                fit,
                linestyle="--",
                linewidth=1.7,
                color=line.get_color(),
                alpha=0.90,
            )

    if zero_line:

        ax.axhline(
            0,
            linestyle=":",
            linewidth=0.9,
            alpha=0.70,
        )

    ax.axvline(
        2020,
        linestyle=":",
        linewidth=0.8,
        alpha=0.50,
    )

    ax.set_ylabel(ylabel)

    ax.set_title(
        title,
        loc="left",
        fontweight="bold",
    )

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.grid(
        axis="y",
        alpha=0.20,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        frameon=False,
        fontsize=8,
    )


# ============================================================
# FIGURE
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.titlesize": 15,
})


fig, axes = plt.subplots(
    nrows=2,
    ncols=2,
    figsize=(14, 9.5),
    sharex=True,
)


# ------------------------------------------------------------
# A — signed pairwise divergence
# ------------------------------------------------------------

plot_series_panel(
    ax=axes[0, 0],
    series_dict=SIGNED,
    panel="signed_difference",
    ylabel="Mean percentile difference",
    title="(a) Signed pairwise metric divergence",
    zero_line=True,
)


# ------------------------------------------------------------
# B — absolute divergence
# ------------------------------------------------------------

plot_series_panel(
    ax=axes[0, 1],
    series_dict=ABSOLUTE,
    panel="absolute_difference",
    ylabel="Mean absolute percentile difference",
    title="(b) Magnitude of pairwise disagreement",
)


# ------------------------------------------------------------
# C — rank agreement
# ------------------------------------------------------------

plot_series_panel(
    ax=axes[1, 0],
    series_dict=SPEARMAN,
    panel="rank_agreement",
    ylabel="Spearman rank correlation",
    title="(c) Cross-city rank agreement",
    ylim=(-0.05, 1.02),
)


# ------------------------------------------------------------
# D — high disagreement prevalence
# ------------------------------------------------------------

disagreement = figure_source[
    figure_source["measure"]
    == "high_disagreement_percent"
].sort_values("year")


line = axes[1, 1].plot(
    disagreement["year"],
    disagreement["observed_value"],
    marker="o",
    markersize=3,
    linewidth=1.4,
    label="High-disagreement cities",
)[0]


fit = disagreement[
    "fitted_step45"
].to_numpy(dtype=float)

if np.isfinite(fit).any():

    axes[1, 1].plot(
        disagreement["year"],
        fit,
        linestyle="--",
        linewidth=1.8,
        color=line.get_color(),
        label="Frozen Step 45 fit",
    )


axes[1, 1].axvline(
    2020,
    linestyle=":",
    linewidth=0.8,
    alpha=0.50,
)

axes[1, 1].set_ylabel(
    "Cities (%)"
)

axes[1, 1].set_title(
    "(d) Prevalence of high metric disagreement",
    loc="left",
    fontweight="bold",
)

axes[1, 1].grid(
    axis="y",
    alpha=0.20,
)

axes[1, 1].spines["top"].set_visible(False)
axes[1, 1].spines["right"].set_visible(False)

axes[1, 1].legend(
    frameon=False,
    fontsize=8,
)


for ax in axes[1, :]:
    ax.set_xlabel("Year")


for ax in axes.flat:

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


fig.suptitle(
    "Heat metrics increasingly disagree across European cities",
    fontweight="bold",
    y=0.985,
)


fig.text(
    0.5,
    0.015,
    (
        "Annual values are frozen Step 45 European summaries across "
        "1,100 cities. Dashed lines are shown only where Step 45 "
        "contains a frozen trend model; no regressions are estimated "
        "during visualisation. The dotted vertical line marks the end "
        "of the 1991–2020 climatological reference period."
    ),
    ha="center",
    va="bottom",
    fontsize=8.5,
    wrap=True,
)


plt.tight_layout(
    rect=[
        0.04,
        0.055,
        0.985,
        0.945,
    ]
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
# REPORT KEY FROZEN DIVERGENCE TRENDS
# ============================================================

key_measures = [
    "utci_minus_t2m_mean",
    "utci_minus_night_mean",
    "t2m_minus_night_mean",
]


print("=" * 88)
print("KEY FROZEN DIVERGENCE TRENDS")
print("=" * 88)
print()


for measure in key_measures:

    if measure not in trend_lookup:

        print(
            f"{measure}: "
            "no exact frozen trend row under this measure name"
        )

        continue

    row = trend_lookup[measure]

    print(
        f"{row['label']}: "
        f"{row['slope_units_per_decade']:+.3f} per decade "
        f"[HAC 95% CI "
        f"{row['hac_ci_low']:+.3f}, "
        f"{row['hac_ci_high']:+.3f}], "
        f"p={row['hac_p_value']:.6g}"
    )


print()


# ============================================================
# QA
# ============================================================

qa_problems = []


expected_source_rows = (
    3 * 35
    + 3 * 35
    + 3 * 35
    + 35
)

if len(figure_source) != expected_source_rows:

    qa_problems.append(
        f"Figure source rows = {len(figure_source)}; "
        f"expected {expected_source_rows}."
    )


if figure_source["year"].min() != 1991:
    qa_problems.append(
        "Figure source minimum year is not 1991."
    )

if figure_source["year"].max() != 2025:
    qa_problems.append(
        "Figure source maximum year is not 2025."
    )


if figure_source[
    "observed_value"
].isna().any():

    qa_problems.append(
        "Missing observed values in Figure 4 source."
    )


for path in [
    PNG_PATH,
    PDF_PATH,
    SOURCE_PATH,
    SOURCE_CSV_PATH,
    TREND_SOURCE_PATH,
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
    "step":
        "50E",

    "figure":
        "fig04",

    "created_utc":
        datetime.now(timezone.utc).isoformat(),

    "annual_rows":
        int(len(annual)),

    "trend_rows":
        int(len(trends)),

    "figure_source_rows":
        int(len(figure_source)),

    "years": [
        int(annual["year"].min()),
        int(annual["year"].max()),
    ],

    "cities_per_year":
        sorted(
            annual["cities"]
            .astype(int)
            .unique()
            .tolist()
        ),

    "trend_measures":
        trends["measure"]
        .astype(str)
        .tolist(),

    "hard_problem_count":
        len(qa_problems),

    "hard_problems":
        qa_problems,
}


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

print("=" * 88)

if qa_problems:

    print("STEP 50E — FAIL")
    print("=" * 88)

    for problem in qa_problems:
        print(" -", problem)

    raise SystemExit(1)


print("STEP 50E — PASS")
print("=" * 88)
print()

print("FIGURE 4 CREATED")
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
print("FROZEN TREND STATISTICS:")
print(TREND_SOURCE_PATH)

print()
print("QA:")
print(QA_PATH)

print()
print(
    "READY FOR STEP 50F — "
    "CITY RANK MOBILITY"
)