"""
ORBIDENSE / HEAT Modeling
STEP 50B — Europe-wide Historical Heat Trends

Purpose
-------
Create the first publication-quality scientific figure for the
1991–2025 historical release.

The figure shows the annual European city mean of:
    1. JJA UTCI P95
    2. JJA 2 m air-temperature P95
    3. Local-night T2M P95

for the 1,100 harmonised European urban centres.

IMPORTANT
---------
- Scientific values are read from frozen Step 44 outputs.
- No trend model is re-estimated here.
- Trend coefficients and HAC confidence intervals come directly
  from phase2_europe_metric_trends_1991_2025.parquet.
- The fitted line is reconstructed only from the already-frozen
  Step 44 fitted endpoint values.
- Every plotted value is written to a machine-readable source table.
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

TREND_DIR = PHASE2 / "analysis" / "trends"

STEP50 = PHASE2 / "visual_products" / "step50"

FIGURE_DIR = STEP50 / "figures"
SOURCE_DIR = STEP50 / "source_tables"
QA_DIR = STEP50 / "qa"
METADATA_DIR = STEP50 / "metadata"

for directory in [
    FIGURE_DIR,
    SOURCE_DIR,
    QA_DIR,
    METADATA_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


ANNUAL_PATH = (
    TREND_DIR /
    "phase2_europe_annual_heat_metrics_1991_2025.parquet"
)

TREND_PATH = (
    TREND_DIR /
    "phase2_europe_metric_trends_1991_2025.parquet"
)


# ============================================================
# OUTPUTS
# ============================================================

PNG_PATH = (
    FIGURE_DIR /
    "fig01_europe_historical_trends.png"
)

PDF_PATH = (
    FIGURE_DIR /
    "fig01_europe_historical_trends.pdf"
)

SOURCE_PATH = (
    SOURCE_DIR /
    "fig01_source.parquet"
)

SOURCE_CSV_PATH = (
    SOURCE_DIR /
    "fig01_source.csv"
)

TREND_SOURCE_PATH = (
    SOURCE_DIR /
    "fig01_trend_statistics.parquet"
)

QA_PATH = (
    QA_DIR /
    "step50B_figure01_qa.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

METRICS = {
    "UTCI": {
        "annual_column": "utci_mean_c",
        "display": "UTCI P95",
        "panel": "a",
    },

    "T2M": {
        "annual_column": "t2m_mean_c",
        "display": "2 m air temperature P95",
        "panel": "b",
    },

    "Night": {
        "annual_column": "night_mean_c",
        "display": "Nighttime T2M P95",
        "panel": "c",
    },
}


# ============================================================
# HELPERS
# ============================================================

def normalize_text(value):
    return str(value).strip().lower()


def find_trend_row(trends, metric_name, annual_column):
    """
    Find the frozen Step 44 Europe-wide mean-series trend row.

    We primarily identify it through source_column because that
    directly links the trend table to the annual source table.

    If source_column does not uniquely identify the row, dimension
    and statistic are used diagnostically rather than silently
    choosing a result.
    """

    exact = trends[
        trends["source_column"].astype(str) == annual_column
    ].copy()

    if len(exact) == 1:
        return exact.iloc[0]

    if len(exact) > 1:

        mean_rows = exact[
            exact["statistic"]
            .astype(str)
            .str.lower()
            .str.contains("mean")
        ]

        if len(mean_rows) == 1:
            return mean_rows.iloc[0]

    # Diagnostic fallback
    metric_norm = normalize_text(metric_name)

    candidates = trends[
        trends["dimension"]
        .astype(str)
        .str.lower()
        .str.contains(metric_norm, regex=False)
    ].copy()

    candidates = candidates[
        candidates["statistic"]
        .astype(str)
        .str.lower()
        .str.contains("mean")
    ]

    if len(candidates) == 1:
        return candidates.iloc[0]

    raise RuntimeError(
        "\nCould not uniquely identify frozen Step 44 trend row.\n"
        f"Metric: {metric_name}\n"
        f"Expected source column: {annual_column}\n"
        f"Rows matching source_column: {len(exact)}\n"
        f"Fallback candidate rows: {len(candidates)}\n"
        "\nTrend table contents:\n"
        f"{trends[['dimension', 'statistic', 'source_column']].to_string(index=False)}"
    )


def fitted_series_from_frozen_endpoints(
    years,
    fitted_1991,
    fitted_2025,
):
    """
    Reconstruct the already-estimated Step 44 fitted line from its
    frozen endpoint values.

    This is NOT a new regression.
    """

    years = np.asarray(years, dtype=float)

    fraction = (
        (years - 1991.0) /
        (2025.0 - 1991.0)
    )

    return (
        fitted_1991 +
        fraction * (fitted_2025 - fitted_1991)
    )


# ============================================================
# LOAD
# ============================================================

print("=" * 82)
print("ORBIDENSE / HEAT MODELING")
print("STEP 50B — EUROPE-WIDE HISTORICAL HEAT TREND FIGURE")
print("=" * 82)
print()

if not ANNUAL_PATH.exists():
    raise FileNotFoundError(ANNUAL_PATH)

if not TREND_PATH.exists():
    raise FileNotFoundError(TREND_PATH)

annual = pd.read_parquet(ANNUAL_PATH)
trends = pd.read_parquet(TREND_PATH)


print("Annual source:")
print(ANNUAL_PATH)
print(f"Rows: {len(annual):,}")
print()

print("Frozen trend source:")
print(TREND_PATH)
print(f"Rows: {len(trends):,}")
print()


# ============================================================
# HARD QA — ANNUAL TABLE
# ============================================================

problems = []

if len(annual) != 35:
    problems.append(
        f"Annual table has {len(annual)} rows; expected 35."
    )

if annual["year"].nunique() != 35:
    problems.append(
        "Annual table does not contain 35 unique years."
    )

if int(annual["year"].min()) != 1991:
    problems.append(
        f"Minimum year is {annual['year'].min()}, expected 1991."
    )

if int(annual["year"].max()) != 2025:
    problems.append(
        f"Maximum year is {annual['year'].max()}, expected 2025."
    )

if not annual["year"].is_monotonic_increasing:
    annual = annual.sort_values("year").reset_index(drop=True)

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
            f"Annual city counts are {city_counts}; expected [1100]."
        )


for metric, cfg in METRICS.items():

    col = cfg["annual_column"]

    if col not in annual.columns:
        problems.append(
            f"Missing annual metric column: {col}"
        )

    elif annual[col].isna().any():
        problems.append(
            f"{col} contains missing annual values."
        )


# ============================================================
# IDENTIFY FROZEN TREND ROWS
# ============================================================

trend_rows = {}

for metric, cfg in METRICS.items():

    try:

        row = find_trend_row(
            trends=trends,
            metric_name=metric,
            annual_column=cfg["annual_column"],
        )

        trend_rows[metric] = row

    except Exception as exc:
        problems.append(str(exc))


if problems:

    print("=" * 82)
    print("STEP 50B — FAIL")
    print("=" * 82)

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


# ============================================================
# DISPLAY EXACT FROZEN RESULTS BEFORE PLOTTING
# ============================================================

print("Frozen Step 44 trend rows selected:")
print()

for metric, row in trend_rows.items():

    print(metric)
    print(f"  dimension       : {row['dimension']}")
    print(f"  statistic       : {row['statistic']}")
    print(f"  source_column   : {row['source_column']}")
    print(
        f"  slope           : "
        f"{row['slope_c_per_decade']:+.3f} °C/decade"
    )
    print(
        f"  HAC 95% CI      : "
        f"{row['hac_ci_low_c_per_decade']:+.3f} to "
        f"{row['hac_ci_high_c_per_decade']:+.3f}"
    )
    print(
        f"  HAC p-value     : "
        f"{row['hac_p_value']:.6g}"
    )
    print(
        f"  fitted change   : "
        f"{row['fitted_change_1991_2025_c']:+.3f} °C"
    )
    print()


# ============================================================
# BUILD MACHINE-READABLE FIGURE SOURCE
# ============================================================

source_frames = []

years = annual["year"].to_numpy()

for metric, cfg in METRICS.items():

    row = trend_rows[metric]

    observed = annual[
        cfg["annual_column"]
    ].to_numpy(dtype=float)

    fitted = fitted_series_from_frozen_endpoints(
        years=years,
        fitted_1991=float(row["fitted_1991_c"]),
        fitted_2025=float(row["fitted_2025_c"]),
    )

    frame = pd.DataFrame({
        "figure_id": "fig01",
        "year": years,
        "metric": metric,
        "display_name": cfg["display"],
        "annual_source_column": cfg["annual_column"],
        "cities": annual["cities"].to_numpy(),
        "observed_europe_city_mean_c": observed,
        "fitted_step44_c": fitted,
        "slope_c_per_decade":
            float(row["slope_c_per_decade"]),
        "hac_ci_low_c_per_decade":
            float(row["hac_ci_low_c_per_decade"]),
        "hac_ci_high_c_per_decade":
            float(row["hac_ci_high_c_per_decade"]),
        "hac_p_value":
            float(row["hac_p_value"]),
        "fitted_change_1991_2025_c":
            float(row["fitted_change_1991_2025_c"]),
    })

    source_frames.append(frame)


figure_source = pd.concat(
    source_frames,
    ignore_index=True,
)

figure_source.to_parquet(
    SOURCE_PATH,
    index=False,
)

figure_source.to_csv(
    SOURCE_CSV_PATH,
    index=False,
)


# Save the exact three frozen Step 44 rows separately.
trend_source = pd.DataFrame(
    [trend_rows[m] for m in METRICS]
).reset_index(drop=True)

trend_source.to_parquet(
    TREND_SOURCE_PATH,
    index=False,
)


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


fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    figsize=(10.5, 10.5),
    sharex=True,
)


for ax, (metric, cfg) in zip(
    axes,
    METRICS.items(),
):

    data = figure_source[
        figure_source["metric"] == metric
    ].copy()

    row = trend_rows[metric]

    # Annual values
    ax.plot(
        data["year"],
        data["observed_europe_city_mean_c"],
        marker="o",
        markersize=3.4,
        linewidth=1.25,
        label="Annual European city mean",
    )

    # Frozen Step 44 fitted line
    ax.plot(
        data["year"],
        data["fitted_step44_c"],
        linestyle="--",
        linewidth=2.0,
        label="Step 44 fitted trend",
    )

    # Reference period separator
    ax.axvline(
        2020,
        linewidth=0.8,
        linestyle=":",
        alpha=0.65,
    )

    slope = float(
        row["slope_c_per_decade"]
    )

    ci_low = float(
        row["hac_ci_low_c_per_decade"]
    )

    ci_high = float(
        row["hac_ci_high_c_per_decade"]
    )

    fitted_change = float(
        row["fitted_change_1991_2025_c"]
    )

    annotation = (
        f"Trend: {slope:+.3f} °C/decade\n"
        f"95% HAC CI: {ci_low:+.3f} to {ci_high:+.3f}\n"
        f"Fitted 1991–2025 change: {fitted_change:+.2f} °C"
    )

    ax.text(
        0.015,
        0.965,
        annotation,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "0.75",
            "alpha": 0.88,
        },
    )

    ax.set_title(
        f"({cfg['panel']}) {cfg['display']}",
        loc="left",
        fontweight="bold",
    )

    ax.set_ylabel("Temperature (°C)")

    ax.grid(
        axis="y",
        alpha=0.22,
        linewidth=0.7,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


axes[-1].set_xlabel("Year")

axes[-1].set_xticks(
    [1991, 1995, 2000, 2005, 2010, 2015, 2020, 2025]
)


# One legend is enough.
axes[0].legend(
    loc="lower right",
    frameon=False,
)


fig.suptitle(
    "European urban heat metrics, 1991–2025",
    fontweight="bold",
    y=0.985,
)

fig.text(
    0.5,
    0.952,
    (
        "Annual European city mean of city-level JJA P95 metrics "
        "across 1,100 harmonised urban centres"
    ),
    ha="center",
    fontsize=10,
)


fig.text(
    0.5,
    0.018,
    (
        "Dashed lines reproduce the frozen Step 44 linear fits. "
        "Trend uncertainty is reported using Newey–West/HAC inference. "
        "The vertical dotted line marks the end of the 1991–2020 "
        "climatological reference period."
    ),
    ha="center",
    va="bottom",
    fontsize=8.5,
)


plt.tight_layout(
    rect=[0.055, 0.055, 0.985, 0.935]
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
# FINAL QA
# ============================================================

qa_problems = []


if len(figure_source) != 105:
    qa_problems.append(
        f"Figure source rows = {len(figure_source)}, expected 105."
    )


for metric in METRICS:

    subset = figure_source[
        figure_source["metric"] == metric
    ]

    if len(subset) != 35:
        qa_problems.append(
            f"{metric}: {len(subset)} source rows; expected 35."
        )

    if subset["year"].nunique() != 35:
        qa_problems.append(
            f"{metric}: year coverage is incomplete."
        )

    if subset[
        "observed_europe_city_mean_c"
    ].isna().any():
        qa_problems.append(
            f"{metric}: missing plotted observations."
        )

    if subset[
        "fitted_step44_c"
    ].isna().any():
        qa_problems.append(
            f"{metric}: missing fitted values."
        )


required_outputs = [
    PNG_PATH,
    PDF_PATH,
    SOURCE_PATH,
    SOURCE_CSV_PATH,
    TREND_SOURCE_PATH,
]

for path in required_outputs:

    if not path.exists():
        qa_problems.append(
            f"Expected output not created: {path}"
        )

    elif path.stat().st_size == 0:
        qa_problems.append(
            f"Output is empty: {path}"
        )


qa = {
    "step": "50B",
    "figure": "fig01",
    "created_utc":
        datetime.now(timezone.utc).isoformat(),

    "annual_rows":
        int(len(annual)),

    "figure_source_rows":
        int(len(figure_source)),

    "years":
        [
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

    "metrics":
        list(METRICS.keys()),

    "trend_values": {
        metric: {
            "slope_c_per_decade":
                float(
                    trend_rows[metric][
                        "slope_c_per_decade"
                    ]
                ),

            "hac_ci_low_c_per_decade":
                float(
                    trend_rows[metric][
                        "hac_ci_low_c_per_decade"
                    ]
                ),

            "hac_ci_high_c_per_decade":
                float(
                    trend_rows[metric][
                        "hac_ci_high_c_per_decade"
                    ]
                ),

            "hac_p_value":
                float(
                    trend_rows[metric][
                        "hac_p_value"
                    ]
                ),

            "fitted_change_1991_2025_c":
                float(
                    trend_rows[metric][
                        "fitted_change_1991_2025_c"
                    ]
                ),
        }

        for metric in METRICS
    },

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

print("=" * 82)

if qa_problems:

    print("STEP 50B — FAIL")
    print("=" * 82)

    for problem in qa_problems:
        print(" -", problem)

    raise SystemExit(1)


print("STEP 50B — PASS")
print("=" * 82)

print()
print("FIGURE 1 CREATED")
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
print("TREND STATISTICS:")
print(TREND_SOURCE_PATH)

print()
print("QA:")
print(QA_PATH)

print()
print("Scientific values used:")

for metric, row in trend_rows.items():

    print(
        f"{metric:6s} "
        f"{row['slope_c_per_decade']:+.3f} °C/decade "
        f"[HAC 95% CI "
        f"{row['hac_ci_low_c_per_decade']:+.3f}, "
        f"{row['hac_ci_high_c_per_decade']:+.3f}] "
        f"| fitted change "
        f"{row['fitted_change_1991_2025_c']:+.2f} °C"
    )

print()
print(
    "READY FOR STEP 50C — "
    "EUROPEAN CITY TREND MAPS"
)