from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# ORBIDENSE
# PHASE 3
# STEP 71 — FIGURE 6
#
# GEOGRAPHIC CONTEXT OF PERSISTENT DISAGREEMENT REGIMES
#
# FINAL CLEAN VERSION
#
# A. Geographic distribution of strict NIGHT/DAY regimes
# B. Observed ocean-coast distance distributions
# C. Primary elevation-adjusted Firth model
#
# Scientific results are unchanged.
# =============================================================================


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE3 = ROOT / "work" / "phase3_europe_release2"

REGIME_FILE = (
    PHASE3
    / "analysis"
    / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

COAST_FILE = (
    PHASE3
    / "covariates"
    / "coast_distance"
    / "city_distance_to_coast.parquet"
)

ELEVATION_FILE = (
    PHASE3
    / "covariates"
    / "elevation"
    / "city_elevation.parquet"
)

PRIMARY_RESULT_FILE = (
    PHASE3
    / "analysis"
    / "mechanism_context"
    / "final_synthesis"
    / "primary_result_summary.json"
)

OUTDIR = PHASE3 / "figures" / "publication"
OUTDIR.mkdir(parents=True, exist_ok=True)

OUTBASE = OUTDIR / "Figure_6_geographic_context"


# =============================================================================
# CONSTANTS
# =============================================================================

NIGHT = "STRICT_NIGHT_DOMINANT"
DAY = "STRICT_DAY_DOMINANT"

EXPECTED_N = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19


# =============================================================================
# HELPERS
# =============================================================================

def load_json(path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def clean_axis(axis, grid_axis="y"):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)

    axis.grid(
        axis=grid_axis,
        linestyle=":",
        linewidth=0.6,
        alpha=0.28,
    )

    axis.set_axisbelow(True)


# =============================================================================
# INPUT CHECKS
# =============================================================================

for path in [
    REGIME_FILE,
    COAST_FILE,
    ELEVATION_FILE,
    PRIMARY_RESULT_FILE,
]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required input:\n{path}"
        )


# =============================================================================
# LOAD INPUTS
# =============================================================================

regime = pd.read_parquet(REGIME_FILE)
coast = pd.read_parquet(COAST_FILE)
elevation = pd.read_parquet(ELEVATION_FILE)
primary = load_json(PRIMARY_RESULT_FILE)


# =============================================================================
# ELEVATION FIELD
# =============================================================================

if "elevation_m" in elevation.columns:
    elevation_field = "elevation_m"
else:
    candidates = [
        c
        for c in elevation.columns
        if "elevation" in str(c).lower()
    ]

    if not candidates:
        raise RuntimeError(
            "Could not identify elevation field."
        )

    elevation_field = candidates[0]


print("ELEVATION FIELD:", elevation_field)


# =============================================================================
# STRICT SAMPLE
# =============================================================================

required = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "scope_latitude",
    "scope_longitude",
    "regime",
]


missing = [
    c
    for c in required
    if c not in regime.columns
]


if missing:
    raise RuntimeError(
        "Regime table missing fields:\n"
        + "\n".join(missing)
    )


strict = (
    regime.loc[
        regime["regime"].isin([NIGHT, DAY]),
        required,
    ]
    .copy()
)


night_n = int((strict["regime"] == NIGHT).sum())
day_n = int((strict["regime"] == DAY).sum())


if len(strict) != EXPECTED_N:
    raise RuntimeError(
        f"Expected {EXPECTED_N} strict cities; "
        f"found {len(strict)}."
    )


if night_n != EXPECTED_NIGHT:
    raise RuntimeError(
        f"Expected {EXPECTED_NIGHT} NIGHT cities; "
        f"found {night_n}."
    )


if day_n != EXPECTED_DAY:
    raise RuntimeError(
        f"Expected {EXPECTED_DAY} DAY cities; "
        f"found {day_n}."
    )


# =============================================================================
# MERGE COVARIATES
# =============================================================================

analysis = (
    strict
    .merge(
        coast[
            [
                "city_id",
                "distance_to_coast_km",
            ]
        ],
        on="city_id",
        how="left",
        validate="one_to_one",
    )
    .merge(
        elevation[
            [
                "city_id",
                elevation_field,
            ]
        ].rename(
            columns={
                elevation_field: "elevation_m"
            }
        ),
        on="city_id",
        how="left",
        validate="one_to_one",
    )
)


if analysis[
    [
        "distance_to_coast_km",
        "elevation_m",
    ]
].isna().any().any():
    raise RuntimeError(
        "Missing coast/elevation values after merge."
    )


# =============================================================================
# MODEL RESULTS
# =============================================================================

if int(primary["sample_n"]) != EXPECTED_N:
    raise RuntimeError(
        "Primary model sample mismatch."
    )


coast_or = float(
    primary["coast"]["odds_ratio"]
)

coast_low = float(
    primary["coast"]["ci_low_or"]
)

coast_high = float(
    primary["coast"]["ci_high_or"]
)


elevation_or = float(
    primary["elevation"]["odds_ratio_per_100m"]
)

elevation_low = float(
    primary["elevation"]["ci_low_or"]
)

elevation_high = float(
    primary["elevation"]["ci_high_or"]
)


# =============================================================================
# GROUP DATA
# =============================================================================

night = analysis.loc[
    analysis["regime"] == NIGHT
].copy()

day = analysis.loc[
    analysis["regime"] == DAY
].copy()


night_coast = night[
    "distance_to_coast_km"
].to_numpy(dtype=float)

day_coast = day[
    "distance_to_coast_km"
].to_numpy(dtype=float)


night_mean = float(
    np.mean(night_coast)
)

night_median = float(
    np.median(night_coast)
)

day_mean = float(
    np.mean(day_coast)
)

day_median = float(
    np.median(day_coast)
)


# =============================================================================
# TYPOGRAPHY
# =============================================================================

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    }
)


# =============================================================================
# FIGURE STRUCTURE
# =============================================================================

figure = plt.figure(
    figsize=(13.5, 8.2),
    facecolor="white",
)


grid = figure.add_gridspec(
    nrows=2,
    ncols=2,
    height_ratios=[
        1.15,
        0.85,
    ],
    width_ratios=[
        1.0,
        1.0,
    ],
    left=0.075,
    right=0.965,
    bottom=0.095,
    top=0.945,
    hspace=0.40,
    wspace=0.30,
)


axis_a = figure.add_subplot(
    grid[0, :]
)

axis_b = figure.add_subplot(
    grid[1, 0]
)

axis_c = figure.add_subplot(
    grid[1, 1]
)


# =============================================================================
# PANEL A — GEOGRAPHIC DISTRIBUTION
# =============================================================================

coastline_drawn = False


gshhg_candidates = list(
    PHASE3.rglob("GSHHS_h_L1.shp")
)


lon_min = float(
    analysis["scope_longitude"].min()
)

lon_max = float(
    analysis["scope_longitude"].max()
)

lat_min = float(
    analysis["scope_latitude"].min()
)

lat_max = float(
    analysis["scope_latitude"].max()
)


# -----------------------------------------------------------------------------
# Draw coastline background
# -----------------------------------------------------------------------------

if gshhg_candidates:
    try:
        import geopandas as gpd

        coastline_path = gshhg_candidates[0]

        gshhg = gpd.read_file(
            coastline_path,
            bbox=(
                lon_min - 4,
                lat_min - 3,
                lon_max + 4,
                lat_max + 4,
            ),
        )

        if not gshhg.empty:
            gshhg.boundary.plot(
                ax=axis_a,
                linewidth=0.50,
                edgecolor="0.72",
                zorder=0,
            )

            coastline_drawn = True

    except Exception as exc:
        print(
            "WARNING — coastline background:",
            exc
        )


# -----------------------------------------------------------------------------
# Professional geographic padding
#
# Extra space above the northernmost city prevents visual collision
# with title/legend.
# -----------------------------------------------------------------------------

lon_pad_left = 3.0
lon_pad_right = 3.0

lat_pad_bottom = 2.0
lat_pad_top = 3.5


axis_a.set_xlim(
    lon_min - lon_pad_left,
    lon_max + lon_pad_right,
)

axis_a.set_ylim(
    lat_min - lat_pad_bottom,
    lat_max + lat_pad_top,
)


# -----------------------------------------------------------------------------
# Correct approximate lon/lat aspect
#
# This avoids the artificial horizontal stretching from aspect="auto".
# -----------------------------------------------------------------------------

mean_lat_rad = np.deg2rad(
    analysis["scope_latitude"].mean()
)


axis_a.set_aspect(
    1.0 / np.cos(mean_lat_rad)
)


# -----------------------------------------------------------------------------
# Cities
# -----------------------------------------------------------------------------

axis_a.scatter(
    night["scope_longitude"],
    night["scope_latitude"],
    s=36,
    marker="o",
    alpha=0.82,
    linewidth=0.4,
    edgecolor="white",
    label=f"NIGHT-dominant (n={night_n})",
    zorder=3,
)


axis_a.scatter(
    day["scope_longitude"],
    day["scope_latitude"],
    s=48,
    marker="^",
    alpha=0.92,
    linewidth=0.45,
    edgecolor="white",
    label=f"DAY-dominant (n={day_n})",
    zorder=4,
)


axis_a.set_xlabel(
    "Longitude"
)

axis_a.set_ylabel(
    "Latitude"
)


axis_a.set_title(
    "A  Geographic distribution of strict disagreement regimes",
    loc="left",
    fontweight="bold",
    pad=10,
)


# -----------------------------------------------------------------------------
# Legend in dedicated space under title
# -----------------------------------------------------------------------------

axis_a.legend(
    frameon=False,
    loc="upper left",
    bbox_to_anchor=(0.0, 0.985),
    ncol=2,
    columnspacing=1.5,
    handletextpad=0.5,
)


axis_a.grid(
    linestyle=":",
    linewidth=0.5,
    alpha=0.22,
)


axis_a.spines["top"].set_visible(False)
axis_a.spines["right"].set_visible(False)


# =============================================================================
# PANEL B — OCEAN-COAST DISTANCE
# =============================================================================

night_plot = np.log10(
    1.0 + night_coast
)

day_plot = np.log10(
    1.0 + day_coast
)


box_data = [
    night_plot,
    day_plot,
]


box = axis_b.boxplot(
    box_data,
    tick_labels=[
        f"NIGHT-dominant\nn={night_n}",
        f"DAY-dominant\nn={day_n}",
    ],
    widths=0.46,
    patch_artist=True,
    showfliers=False,
    medianprops={
        "linewidth": 1.4,
        "color": "black",
    },
)


for patch in box["boxes"]:
    patch.set_facecolor("0.90")
    patch.set_edgecolor("0.35")


for whisker in box["whiskers"]:
    whisker.set_color("0.45")


for cap in box["caps"]:
    cap.set_color("0.45")


rng = np.random.default_rng(
    12345
)


for index, values in enumerate(
    box_data,
    start=1,
):
    jitter = rng.normal(
        0,
        0.038,
        size=len(values),
    )

    axis_b.scatter(
        np.full(
            len(values),
            index,
        ) + jitter,
        values,
        s=17,
        alpha=0.60,
        zorder=3,
    )


distance_ticks = np.array(
    [
        0,
        1,
        5,
        10,
        50,
        100,
        250,
        500,
    ],
    dtype=float,
)


axis_b.set_yticks(
    np.log10(
        1.0 + distance_ticks
    )
)


axis_b.set_yticklabels(
    [
        f"{int(value)}"
        for value in distance_ticks
    ]
)


axis_b.set_ylim(
    -0.05,
    np.log10(
        1.0
        +
        max(
            550,
            analysis[
                "distance_to_coast_km"
            ].max()
            *
            1.10,
        )
    ),
)


axis_b.set_ylabel(
    "Distance to ocean coastline (km)"
)


axis_b.set_title(
    "B  Ocean-coast distance by regime",
    loc="left",
    fontweight="bold",
    pad=8,
)


axis_b.text(
    0.035,
    0.95,
    (
        "Median distance\n"
        f"NIGHT   {night_median:.1f} km\n"
        f"DAY      {day_median:.1f} km"
    ),
    transform=axis_b.transAxes,
    ha="left",
    va="top",
    fontsize=7.8,
    linespacing=1.30,
    bbox={
        "boxstyle": "round,pad=0.32",
        "facecolor": "white",
        "edgecolor": "0.75",
        "linewidth": 0.7,
    },
)


clean_axis(axis_b)


# =============================================================================
# PANEL C — PRIMARY FIRTH MODEL
# =============================================================================

effect_labels = [
    "Ocean-coast distance\nlog1p(km)",
    "Elevation\nper 100 m",
]


estimates = np.array(
    [
        coast_or,
        elevation_or,
    ]
)


lower = np.array(
    [
        coast_low,
        elevation_low,
    ]
)


upper = np.array(
    [
        coast_high,
        elevation_high,
    ]
)


y = np.array(
    [
        1.0,
        0.0,
    ]
)


axis_c.axvline(
    1.0,
    linestyle="--",
    linewidth=0.9,
    alpha=0.65,
)


axis_c.errorbar(
    estimates,
    y,
    xerr=[
        estimates - lower,
        upper - estimates,
    ],
    fmt="o",
    markersize=6,
    capsize=4,
    linewidth=1.35,
)


axis_c.set_xscale(
    "log"
)


axis_c.set_xlim(
    0.10,
    2.30,
)


axis_c.set_ylim(
    -0.55,
    1.55,
)


axis_c.set_yticks(y)

axis_c.set_yticklabels(
    effect_labels
)


axis_c.set_xlabel(
    "Odds ratio for NIGHT-dominant status"
)


axis_c.set_title(
    "C  Primary elevation-adjusted Firth model",
    loc="left",
    fontweight="bold",
    pad=8,
)


# -----------------------------------------------------------------------------
# Dedicated OR-label area on right
# -----------------------------------------------------------------------------

label_x = 1.18


for yi, estimate, lo, hi in zip(
    y,
    estimates,
    lower,
    upper,
):
    axis_c.text(
        label_x,
        yi,
        (
            f"OR {estimate:.2f} "
            f"[{lo:.2f}, {hi:.2f}]"
        ),
        ha="left",
        va="center",
        fontsize=7.9,
    )


axis_c.grid(
    axis="x",
    linestyle=":",
    linewidth=0.6,
    alpha=0.28,
)


axis_c.spines["top"].set_visible(False)
axis_c.spines["right"].set_visible(False)


# =============================================================================
# EXPORT
# =============================================================================

png_path = OUTBASE.with_suffix(".png")
pdf_path = OUTBASE.with_suffix(".pdf")
svg_path = OUTBASE.with_suffix(".svg")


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
# SOURCE OUTPUT
# =============================================================================

analysis.to_parquet(
    OUTDIR / "Figure_6_source.parquet",
    index=False,
)


analysis.to_csv(
    OUTDIR / "Figure_6_source.csv",
    index=False,
)


# =============================================================================
# QA
# =============================================================================

qa = pd.DataFrame(
    [
        {
            "test": "strict_sample_n",
            "observed": len(analysis),
            "expected": EXPECTED_N,
            "pass": len(analysis) == EXPECTED_N,
        },
        {
            "test": "night_n",
            "observed": night_n,
            "expected": EXPECTED_NIGHT,
            "pass": night_n == EXPECTED_NIGHT,
        },
        {
            "test": "day_n",
            "observed": day_n,
            "expected": EXPECTED_DAY,
            "pass": day_n == EXPECTED_DAY,
        },
        {
            "test": "coast_complete",
            "observed": int(
                analysis[
                    "distance_to_coast_km"
                ].notna().sum()
            ),
            "expected": EXPECTED_N,
            "pass": analysis[
                "distance_to_coast_km"
            ].notna().all(),
        },
        {
            "test": "elevation_complete",
            "observed": int(
                analysis[
                    "elevation_m"
                ].notna().sum()
            ),
            "expected": EXPECTED_N,
            "pass": analysis[
                "elevation_m"
            ].notna().all(),
        },
        {
            "test": "coast_or",
            "observed": coast_or,
            "expected": 0.3513090738597638,
            "pass": np.isclose(
                coast_or,
                0.3513090738597638,
            ),
        },
    ]
)


if not qa["pass"].all():
    print(qa.to_string(index=False))

    raise RuntimeError(
        "Figure 6 QA failed."
    )


qa_path = OUTDIR / "Figure_6_QA.parquet"

qa.to_parquet(
    qa_path,
    index=False,
)

qa.to_csv(
    OUTDIR / "Figure_6_QA.csv",
    index=False,
)


# =============================================================================
# CAPTION
# =============================================================================

caption = (
    "Geographic context of persistent strict day/night cross-metric "
    "disagreement. Panel A shows the 87 strict-profile study cities "
    "classified as NIGHT-dominant or DAY-dominant. Panel B shows observed "
    "distance to the nearest GSHHG Level-1 land-ocean shoreline; the plotting "
    "scale is logarithmic while tick labels remain in kilometres. Panel C "
    "reports odds ratios and 95% confidence intervals from the primary Firth "
    "bias-reduced logistic regression for NIGHT-dominant status, using log1p "
    "ocean-coast distance and elevation per 100 m. The coast-distance "
    "association is observational and does not establish causation or a "
    "demonstrated maritime mechanism."
)


caption_path = OUTDIR / "Figure_6_caption.txt"

caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# REPORT
# =============================================================================

print("=" * 100)
print("FIGURE 6 COMPLETE")
print("=" * 100)

print(f"Strict sample: {len(analysis)}")
print(f"NIGHT-dominant: {night_n}")
print(f"DAY-dominant: {day_n}")

print()

print(
    f"NIGHT coast median: "
    f"{night_median:.2f} km"
)

print(
    f"DAY coast median: "
    f"{day_median:.2f} km"
)

print()

print(
    f"Coast OR: "
    f"{coast_or:.3f} "
    f"[{coast_low:.3f}, {coast_high:.3f}]"
)

print(
    f"Elevation OR / 100 m: "
    f"{elevation_or:.3f} "
    f"[{elevation_low:.3f}, {elevation_high:.3f}]"
)

print()

print(
    "COASTLINE BACKGROUND:",
    "DRAWN" if coastline_drawn else "NOT FOUND",
)

print()

print("Saved:")
print(png_path)
print(pdf_path)
print(svg_path)
print(qa_path)
print(caption_path)

print("=" * 100)