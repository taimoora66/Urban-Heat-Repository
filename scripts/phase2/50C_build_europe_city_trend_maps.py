"""
ORBIDENSE / HEAT Modeling
STEP 50C — European City Trend Maps

Creates publication-quality point maps of 1991–2025 JJA trends for:
1. UTCI P95
2. T2M P95
3. Local-night T2M P95

Scientific rules
----------------
- Reads frozen Step 44 city-level trend estimates.
- Does NOT re-estimate trends.
- Uses city coordinates already frozen in the trend table.
- Does NOT interpolate city trends into a continuous raster.
- Uses a common colour scale across all three metrics.
- FDR-significant cities are distinguished from non-significant cities.
- Creates machine-readable figure source data and QA.
"""

from pathlib import Path
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = ROOT / "work" / "phase2_longterm"

INPUT_PATH = (
    PHASE2
    / "analysis"
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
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


SOURCE_PATH = SOURCE_DIR / "fig02_source.parquet"
SOURCE_CSV_PATH = SOURCE_DIR / "fig02_source.csv"

COMBINED_PNG = FIGURE_DIR / "fig02_europe_city_trend_maps.png"
COMBINED_PDF = FIGURE_DIR / "fig02_europe_city_trend_maps.pdf"

QA_PATH = QA_DIR / "step50C_figure02_qa.json"


# ============================================================
# METRIC CONFIG
# ============================================================

METRICS = {
    "UTCI": {
        "title": "UTCI P95 trend",
        "filename": "fig02_utci_trend_map",
    },
    "T2M": {
        "title": "2 m air-temperature P95 trend",
        "filename": "fig02_t2m_trend_map",
    },
    "NIGHT": {
        "title": "Nighttime T2M P95 trend",
        "filename": "fig02_night_trend_map",
    },
}


# ============================================================
# LOAD
# ============================================================

print("=" * 84)
print("ORBIDENSE / HEAT MODELING")
print("STEP 50C — EUROPEAN CITY TREND MAPS")
print("=" * 84)
print()

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

df = pd.read_parquet(INPUT_PATH)

print("Frozen Step 44 source:")
print(INPUT_PATH)
print()
print(f"Rows:   {len(df):,}")
print(f"Cities: {df['city_id'].nunique():,}")
print()


# ============================================================
# HARD QA
# ============================================================

problems = []

required_columns = [
    "city_id",
    "dimension",
    "metric",
    "slope_c_per_decade",
    "city_name",
    "country",
    "un_m49_subregion",
    "population_2025",
    "scope_latitude",
    "scope_longitude",
    "hac_q_value",
    "hac_fdr_significant_05",
    "trend_direction",
    "robust_direction_agreement",
]

for col in required_columns:
    if col not in df.columns:
        problems.append(f"Missing required column: {col}")


if len(df) != 3300:
    problems.append(
        f"Trend table contains {len(df)} rows; expected 3,300."
    )


if df["city_id"].nunique() != 1100:
    problems.append(
        f"Trend table contains {df['city_id'].nunique()} cities; "
        "expected 1,100."
    )


if df["scope_latitude"].isna().any():
    problems.append("Missing city latitude values.")

if df["scope_longitude"].isna().any():
    problems.append("Missing city longitude values.")

if df["slope_c_per_decade"].isna().any():
    problems.append("Missing trend slope values.")


dimensions = (
    df["dimension"]
    .astype(str)
    .str.upper()
    .value_counts()
)

print("Dimension counts:")
print(dimensions.to_string())
print()


for dimension in METRICS:

    n = (
        df["dimension"]
        .astype(str)
        .str.upper()
        .eq(dimension)
        .sum()
    )

    if n != 1100:
        problems.append(
            f"{dimension}: {n} rows found; expected 1,100."
        )


if problems:

    print("=" * 84)
    print("STEP 50C — FAIL")
    print("=" * 84)

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


# ============================================================
# PREPARE FIGURE SOURCE
# ============================================================

source = df[
    [
        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "scope_latitude",
        "scope_longitude",
        "dimension",
        "metric",
        "slope_c_per_decade",
        "hac_ci_low_c_per_decade",
        "hac_ci_high_c_per_decade",
        "hac_p_value",
        "hac_q_value",
        "hac_fdr_significant_05",
        "trend_direction",
        "robust_direction_agreement",
    ]
].copy()

source["dimension"] = (
    source["dimension"]
    .astype(str)
    .str.upper()
)

source["figure_id"] = "fig02"

source.to_parquet(
    SOURCE_PATH,
    index=False,
)

source.to_csv(
    SOURCE_CSV_PATH,
    index=False,
)


# ============================================================
# COMMON COLOUR SCALE
# ============================================================

slopes = source["slope_c_per_decade"].to_numpy()

absolute_limit = float(
    np.nanmax(np.abs(slopes))
)

# Round upward slightly so the colour scale is easy to interpret.
colour_limit = np.ceil(
    absolute_limit * 10
) / 10

if colour_limit <= 0:
    colour_limit = 0.1


norm = TwoSlopeNorm(
    vmin=-colour_limit,
    vcenter=0.0,
    vmax=colour_limit,
)


print(
    "Common colour scale: "
    f"{-colour_limit:.1f} to "
    f"{colour_limit:.1f} °C/decade"
)
print()


# ============================================================
# MAP LIMITS
# ============================================================

# Scope V2 extent is approximately:
# latitude 27.85–69.67
# longitude -21.87–59.98
#
# Add small visual padding.

X_MIN = float(source["scope_longitude"].min()) - 2
X_MAX = float(source["scope_longitude"].max()) + 2

Y_MIN = float(source["scope_latitude"].min()) - 2
Y_MAX = float(source["scope_latitude"].max()) + 2


# ============================================================
# MAP DRAWING FUNCTION
# ============================================================

def draw_city_map(
    ax,
    data,
    title,
    panel=None,
):
    """
    Draw a scientifically conservative city-point map.

    No raster interpolation is performed.
    """

    significant = data[
        data["hac_fdr_significant_05"]
    ].copy()

    nonsignificant = data[
        ~data["hac_fdr_significant_05"]
    ].copy()

    # Non-FDR-significant estimates:
    # plotted smaller and more transparent.
    ax.scatter(
        nonsignificant["scope_longitude"],
        nonsignificant["scope_latitude"],
        c=nonsignificant["slope_c_per_decade"],
        cmap="coolwarm",
        norm=norm,
        s=10,
        alpha=0.42,
        linewidths=0,
        rasterized=True,
    )

    # FDR-significant estimates:
    # stronger visual emphasis.
    scatter = ax.scatter(
        significant["scope_longitude"],
        significant["scope_latitude"],
        c=significant["slope_c_per_decade"],
        cmap="coolwarm",
        norm=norm,
        s=17,
        alpha=0.90,
        linewidths=0.20,
        edgecolors="black",
        rasterized=True,
    )

    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(Y_MIN, Y_MAX)

    if panel is not None:
        title = f"({panel}) {title}"

    ax.set_title(
        title,
        loc="left",
        fontweight="bold",
    )

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    ax.grid(
        alpha=0.15,
        linewidth=0.5,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Geographic aspect correction for lon/lat plotting.
    mean_lat = float(
        data["scope_latitude"].mean()
    )

    ax.set_aspect(
        1 / np.cos(np.deg2rad(mean_lat))
    )

    return scatter


# ============================================================
# INDIVIDUAL MAPS
# ============================================================

individual_outputs = []

for dimension, cfg in METRICS.items():

    data = source[
        source["dimension"] == dimension
    ].copy()

    fig, ax = plt.subplots(
        figsize=(10.5, 8.5)
    )

    scatter = draw_city_map(
        ax=ax,
        data=data,
        title=cfg["title"],
    )

    cbar = fig.colorbar(
        scatter,
        ax=ax,
        orientation="horizontal",
        fraction=0.045,
        pad=0.075,
    )

    cbar.set_label(
        "Linear trend (°C per decade)"
    )

    n_sig = int(
        data["hac_fdr_significant_05"].sum()
    )

    n_total = len(data)

    ax.text(
        0.015,
        0.018,
        (
            f"Cities: {n_total:,}   |   "
            f"FDR-significant trends: {n_sig:,}"
        ),
        transform=ax.transAxes,
        fontsize=9,
        va="bottom",
        ha="left",
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "edgecolor": "0.8",
            "alpha": 0.88,
        },
    )

    fig.suptitle(
        "European urban heat trends, 1991–2025",
        fontsize=15,
        fontweight="bold",
        y=0.975,
    )

    fig.text(
        0.5,
        0.025,
        (
            "Points represent the 1,100 harmonised urban centres. "
            "Outlined points are significant after "
            "Benjamini–Hochberg FDR correction (q < 0.05). "
            "No spatial interpolation is applied."
        ),
        ha="center",
        fontsize=8.5,
    )

    plt.tight_layout(
        rect=[0.02, 0.06, 0.98, 0.94]
    )

    png = (
        FIGURE_DIR /
        f"{cfg['filename']}.png"
    )

    pdf = (
        FIGURE_DIR /
        f"{cfg['filename']}.pdf"
    )

    fig.savefig(
        png,
        dpi=350,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf,
        bbox_inches="tight",
    )

    plt.close(fig)

    individual_outputs.extend(
        [png, pdf]
    )


# ============================================================
# COMBINED THREE-PANEL FIGURE
# ============================================================

fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(18, 7.5),
)

panels = ["a", "b", "c"]

last_scatter = None

for ax, panel, (dimension, cfg) in zip(
    axes,
    panels,
    METRICS.items(),
):

    data = source[
        source["dimension"] == dimension
    ].copy()

    last_scatter = draw_city_map(
        ax=ax,
        data=data,
        title=cfg["title"],
        panel=panel,
    )

    n_sig = int(
        data["hac_fdr_significant_05"].sum()
    )

    ax.text(
        0.02,
        0.02,
        f"FDR significant: {n_sig:,} / 1,100",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": "0.82",
            "alpha": 0.86,
        },
    )


fig.suptitle(
    "Spatial heterogeneity of European urban heat trends, 1991–2025",
    fontsize=16,
    fontweight="bold",
    y=0.98,
)


# Shared colour bar
cbar = fig.colorbar(
    last_scatter,
    ax=axes,
    orientation="horizontal",
    fraction=0.045,
    pad=0.10,
    aspect=45,
)

cbar.set_label(
    "Linear trend (°C per decade)"
)


fig.text(
    0.5,
    0.025,
    (
        "All panels use the same colour scale. "
        "Outlined points are HAC trends significant after "
        "Benjamini–Hochberg FDR correction (q < 0.05); "
        "less opaque points are not FDR-significant. "
        "Urban-centre point estimates are shown without spatial interpolation."
    ),
    ha="center",
    fontsize=9,
)


plt.subplots_adjust(
    left=0.045,
    right=0.985,
    top=0.90,
    bottom=0.18,
    wspace=0.20,
)


fig.savefig(
    COMBINED_PNG,
    dpi=350,
    bbox_inches="tight",
)

fig.savefig(
    COMBINED_PDF,
    bbox_inches="tight",
)

plt.close(fig)


# ============================================================
# SCIENTIFIC SUMMARY
# ============================================================

summary = (
    source
    .groupby("dimension")
    .agg(
        cities=(
            "city_id",
            "nunique",
        ),
        mean_slope_c_per_decade=(
            "slope_c_per_decade",
            "mean",
        ),
        median_slope_c_per_decade=(
            "slope_c_per_decade",
            "median",
        ),
        min_slope_c_per_decade=(
            "slope_c_per_decade",
            "min",
        ),
        max_slope_c_per_decade=(
            "slope_c_per_decade",
            "max",
        ),
        positive_slopes=(
            "slope_c_per_decade",
            lambda x: int((x > 0).sum()),
        ),
        fdr_significant=(
            "hac_fdr_significant_05",
            "sum",
        ),
    )
    .reset_index()
)

summary["fdr_significant"] = (
    summary["fdr_significant"]
    .astype(int)
)

summary_path = (
    SOURCE_DIR /
    "fig02_metric_summary.parquet"
)

summary.to_parquet(
    summary_path,
    index=False,
)


# ============================================================
# FINAL QA
# ============================================================

qa_problems = []

if len(source) != 3300:
    qa_problems.append(
        f"Figure source rows = {len(source)}; expected 3,300."
    )

if source["city_id"].nunique() != 1100:
    qa_problems.append(
        "Figure source does not contain exactly 1,100 cities."
    )


expected_significant = {
    "UTCI": 694,
    "T2M": 674,
    "NIGHT": 501,
}

expected_positive = {
    "UTCI": 1097,
    "T2M": 1094,
    "NIGHT": 1038,
}


for dimension in METRICS:

    data = source[
        source["dimension"] == dimension
    ]

    if len(data) != 1100:
        qa_problems.append(
            f"{dimension}: expected 1,100 rows, "
            f"found {len(data)}."
        )

    n_sig = int(
        data["hac_fdr_significant_05"].sum()
    )

    if n_sig != expected_significant[dimension]:
        qa_problems.append(
            f"{dimension}: FDR significant count = {n_sig}; "
            f"expected {expected_significant[dimension]}."
        )

    n_positive = int(
        (data["slope_c_per_decade"] > 0).sum()
    )

    if n_positive != expected_positive[dimension]:
        qa_problems.append(
            f"{dimension}: positive slope count = {n_positive}; "
            f"expected {expected_positive[dimension]}."
        )


all_outputs = (
    individual_outputs
    + [
        COMBINED_PNG,
        COMBINED_PDF,
        SOURCE_PATH,
        SOURCE_CSV_PATH,
        summary_path,
    ]
)


for path in all_outputs:

    if not path.exists():
        qa_problems.append(
            f"Missing output: {path}"
        )

    elif path.stat().st_size == 0:
        qa_problems.append(
            f"Empty output: {path}"
        )


qa = {
    "step": "50C",
    "figure": "fig02",
    "created_utc":
        datetime.now(timezone.utc).isoformat(),

    "source_rows":
        int(len(source)),

    "cities":
        int(source["city_id"].nunique()),

    "common_colour_scale_c_per_decade": [
        -float(colour_limit),
        float(colour_limit),
    ],

    "dimensions": {},

    "hard_problem_count":
        len(qa_problems),

    "hard_problems":
        qa_problems,
}


for dimension in METRICS:

    data = source[
        source["dimension"] == dimension
    ]

    qa["dimensions"][dimension] = {
        "rows": int(len(data)),

        "positive_slopes": int(
            (data["slope_c_per_decade"] > 0).sum()
        ),

        "negative_slopes": int(
            (data["slope_c_per_decade"] < 0).sum()
        ),

        "fdr_significant": int(
            data["hac_fdr_significant_05"].sum()
        ),

        "mean_slope_c_per_decade": float(
            data["slope_c_per_decade"].mean()
        ),

        "median_slope_c_per_decade": float(
            data["slope_c_per_decade"].median()
        ),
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

print("=" * 84)

if qa_problems:

    print("STEP 50C — FAIL")
    print("=" * 84)

    for problem in qa_problems:
        print(" -", problem)

    raise SystemExit(1)


print("STEP 50C — PASS")
print("=" * 84)
print()

print(summary.to_string(index=False))
print()

print("Combined map:")
print(COMBINED_PNG)
print()

print("Individual maps:")

for dimension, cfg in METRICS.items():

    print(
        FIGURE_DIR /
        f"{cfg['filename']}.png"
    )

print()
print("Machine-readable source:")
print(SOURCE_PATH)

print()
print("QA:")
print(QA_PATH)

print()
print(
    "READY FOR STEP 50D — "
    "REGIONAL HETEROGENEITY FIGURE"
)