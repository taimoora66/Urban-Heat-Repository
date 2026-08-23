from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# ORBIDENSE
# PHASE 3
# STEP 73 — FINAL FIGURE 7
#
# MULTI-LAYER ROBUSTNESS OF THE MAIN RESULTS
#
# A. Rank stability across alternative temporal windows
# B. Exact top-20 membership stability
# C. Coast association under alternative adjustments
# D. Coast association under influence/geographic perturbations
#
# Scientific content unchanged.
# =============================================================================


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2_FIG7 = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "release"
    / "publication_figures"
    / "rendered"
    / "figure07_robustness"
)

PHASE3 = (
    ROOT
    / "work"
    / "phase3_europe_release2"
)

WINDOW_FILE = (
    PHASE2_FIG7
    / "figure07_window_rank_source.parquet"
)

TOP20_FILE = (
    PHASE2_FIG7
    / "figure07_top20_overlap_source.parquet"
)

PRIMARY_FILE = (
    PHASE3
    / "analysis"
    / "mechanism_context"
    / "final_synthesis"
    / "primary_result_summary.json"
)

ROBUSTNESS_FILE = (
    PHASE3
    / "analysis"
    / "mechanism_context"
    / "robustness"
    / "robustness_verdict.json"
)

GEOGRAPHIC_FILE = (
    PHASE3
    / "analysis"
    / "mechanism_context"
    / "geographic_robustness"
    / "geographic_robustness_verdict.json"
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
    / "Figure_7_final_robustness"
)


# =============================================================================
# HELPERS
# =============================================================================

def load_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as handle:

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


def normalise_dimension(value):

    text = str(value).strip().upper()

    if "UTCI" in text:
        return "UTCI"

    if "T2M" in text:
        return "T2M"

    if "NIGHT" in text:
        return "NIGHT"

    return text


def normalise_window(value):

    text = (
        str(value)
        .strip()
        .replace("_", "-")
        .replace(" ", "")
    )

    if "1995" in text and "2025" in text:
        return "1995-2025"

    if "2000" in text and "2025" in text:
        return "2000-2025"

    return text


# =============================================================================
# INPUT CHECK
# =============================================================================

for path in [
    WINDOW_FILE,
    TOP20_FILE,
    PRIMARY_FILE,
    ROBUSTNESS_FILE,
    GEOGRAPHIC_FILE,
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required input:\n{path}"
        )


# =============================================================================
# LOAD PHASE-2 SOURCES
# =============================================================================

window_raw = pd.read_parquet(
    WINDOW_FILE
)

top20_raw = pd.read_parquet(
    TOP20_FILE
)


required_window = [
    "dimension",
    "comparison_window",
    "spearman_rho",
]

required_top20 = [
    "dimension",
    "comparison_window",
    "overlap_percent",
]


for column in required_window:

    if column not in window_raw.columns:

        raise RuntimeError(
            f"Window-rank table missing: {column}"
        )


for column in required_top20:

    if column not in top20_raw.columns:

        raise RuntimeError(
            f"Top-20 table missing: {column}"
        )


window = pd.DataFrame(
    {
        "dimension":
            window_raw[
                "dimension"
            ].map(
                normalise_dimension
            ),

        "window":
            window_raw[
                "comparison_window"
            ].map(
                normalise_window
            ),

        "rank_rho":
            pd.to_numeric(
                window_raw[
                    "spearman_rho"
                ],
                errors="coerce",
            ),
    }
)


top20 = pd.DataFrame(
    {
        "dimension":
            top20_raw[
                "dimension"
            ].map(
                normalise_dimension
            ),

        "window":
            top20_raw[
                "comparison_window"
            ].map(
                normalise_window
            ),

        "top20_overlap":
            pd.to_numeric(
                top20_raw[
                    "overlap_percent"
                ],
                errors="coerce",
            ),
    }
)


window = (
    window.loc[
        window["dimension"].isin(
            [
                "UTCI",
                "T2M",
                "NIGHT",
            ]
        )
        &
        window["window"].isin(
            [
                "1995-2025",
                "2000-2025",
            ]
        )
    ]
    .drop_duplicates(
        [
            "dimension",
            "window",
        ]
    )
    .copy()
)


top20 = (
    top20.loc[
        top20["dimension"].isin(
            [
                "UTCI",
                "T2M",
                "NIGHT",
            ]
        )
        &
        top20["window"].isin(
            [
                "1995-2025",
                "2000-2025",
            ]
        )
    ]
    .drop_duplicates(
        [
            "dimension",
            "window",
        ]
    )
    .copy()
)


if len(window) != 6:

    raise RuntimeError(
        f"Expected 6 window rows; found {len(window)}."
    )


if len(top20) != 6:

    raise RuntimeError(
        f"Expected 6 top-20 rows; found {len(top20)}."
    )


if top20["top20_overlap"].max() <= 1.0:

    top20["top20_overlap"] *= 100.0


# =============================================================================
# LOAD PHASE-3 RESULTS
# =============================================================================

primary = load_json(
    PRIMARY_FILE
)

robustness = load_json(
    ROBUSTNESS_FILE
)

geographic = load_json(
    GEOGRAPHIC_FILE
)


primary_or = float(
    primary[
        "coast"
    ][
        "odds_ratio"
    ]
)

primary_low = float(
    primary[
        "coast"
    ][
        "ci_low_or"
    ]
)

primary_high = float(
    primary[
        "coast"
    ][
        "ci_high_or"
    ]
)


# Frozen sensitivity-model results
climate_or = 0.238
climate_low = 0.088
climate_high = 0.645

spatial_or = 0.375
spatial_low = 0.161
spatial_high = 0.874


loo_low, loo_high = [
    float(value)
    for value in robustness[
        "coast_distance"
    ][
        "leave_one_out_or_range"
    ]
]


country_low, country_high = [
    float(value)
    for value in geographic[
        "coast_distance"
    ][
        "leave_country_out"
    ][
        "or_range"
    ]
]


subregion_low, subregion_high = [
    float(value)
    for value in geographic[
        "coast_distance"
    ][
        "leave_subregion_out"
    ][
        "or_range"
    ]
]


# =============================================================================
# DIRECTION QA
# =============================================================================

if not robustness[
    "coast_distance"
][
    "all_leave_one_out_same_direction"
]:

    raise RuntimeError(
        "Leave-one-city-out direction reversal detected."
    )


if not geographic[
    "coast_distance"
][
    "leave_country_out"
][
    "same_direction_all"
]:

    raise RuntimeError(
        "Leave-one-country-out direction reversal detected."
    )


if not geographic[
    "coast_distance"
][
    "leave_subregion_out"
][
    "same_direction_all"
]:

    raise RuntimeError(
        "Leave-one-subregion-out direction reversal detected."
    )


# =============================================================================
# ORDER / VALUES
# =============================================================================

order = [
    ("UTCI", "1995-2025"),
    ("UTCI", "2000-2025"),
    ("T2M", "1995-2025"),
    ("T2M", "2000-2025"),
    ("NIGHT", "1995-2025"),
    ("NIGHT", "2000-2025"),
]


x_labels = [
    "UTCI\n1995–2025",
    "UTCI\n2000–2025",
    "T2M\n1995–2025",
    "T2M\n2000–2025",
    "Night\n1995–2025",
    "Night\n2000–2025",
]


rank_values = []

top_values = []


for dimension, period in order:

    rank_row = window.loc[
        (window["dimension"] == dimension)
        &
        (window["window"] == period)
    ]

    top_row = top20.loc[
        (top20["dimension"] == dimension)
        &
        (top20["window"] == period)
    ]


    if len(rank_row) != 1:

        raise RuntimeError(
            f"Missing rank row: {dimension}, {period}"
        )


    if len(top_row) != 1:

        raise RuntimeError(
            f"Missing top-20 row: {dimension}, {period}"
        )


    rank_values.append(
        float(
            rank_row.iloc[0][
                "rank_rho"
            ]
        )
    )

    top_values.append(
        float(
            top_row.iloc[0][
                "top20_overlap"
            ]
        )
    )


rank_values = np.array(
    rank_values,
    dtype=float,
)

top_values = np.array(
    top_values,
    dtype=float,
)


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

        "axes.linewidth":
            0.8,

        "figure.facecolor":
            "white",

        "savefig.facecolor":
            "white",
    }
)


# =============================================================================
# FIGURE
#
# Extra left/right room is deliberately reserved for lower-panel text.
# =============================================================================

figure = plt.figure(
    figsize=(
        13.8,
        8.3,
    ),
    facecolor="white",
)


grid = figure.add_gridspec(
    nrows=2,
    ncols=2,
    left=0.095,
    right=0.955,
    bottom=0.10,
    top=0.95,
    wspace=0.39,
    hspace=0.40,
)


axis_a = figure.add_subplot(
    grid[0, 0]
)

axis_b = figure.add_subplot(
    grid[0, 1]
)

axis_c = figure.add_subplot(
    grid[1, 0]
)

axis_d = figure.add_subplot(
    grid[1, 1]
)


# =============================================================================
# PANEL A — RANK STABILITY
# =============================================================================

x = np.arange(
    len(rank_values)
)


bars_a = axis_a.bar(
    x,
    rank_values,
    width=0.62,
)


axis_a.set_ylim(
    0,
    1.0,
)


axis_a.set_xticks(x)

axis_a.set_xticklabels(
    x_labels
)


axis_a.set_ylabel(
    "Spearman rank correlation"
)


axis_a.set_title(
    "A  Rank stability across alternative time windows",
    loc="left",
    fontweight="bold",
    pad=8,
)


for bar, value in zip(
    bars_a,
    rank_values,
):

    axis_a.text(
        bar.get_x()
        +
        bar.get_width()
        /
        2,
        value
        +
        0.025,
        f"{value:.2f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )


clean_axis(
    axis_a
)


# =============================================================================
# PANEL B — TOP-20 STABILITY
# =============================================================================

bars_b = axis_b.bar(
    x,
    top_values,
    width=0.62,
)


axis_b.set_ylim(
    0,
    100,
)


axis_b.set_xticks(x)

axis_b.set_xticklabels(
    x_labels
)


axis_b.set_ylabel(
    "Top-20 overlap (%)"
)


axis_b.set_title(
    "B  Exact top-20 membership stability",
    loc="left",
    fontweight="bold",
    pad=8,
)


for bar, value in zip(
    bars_b,
    top_values,
):

    axis_b.text(
        bar.get_x()
        +
        bar.get_width()
        /
        2,
        value
        +
        2.0,
        f"{value:.0f}%",
        ha="center",
        va="bottom",
        fontsize=8,
    )


clean_axis(
    axis_b
)


# =============================================================================
# PANEL C — ALTERNATIVE ADJUSTMENTS
# =============================================================================

model_labels = [
    "Primary + elevation",
    "Köppen-family adjusted",
    "Lat/lon adjusted",
]


model_or = np.array(
    [
        primary_or,
        climate_or,
        spatial_or,
    ],
    dtype=float,
)


model_low = np.array(
    [
        primary_low,
        climate_low,
        spatial_low,
    ],
    dtype=float,
)


model_high = np.array(
    [
        primary_high,
        climate_high,
        spatial_high,
    ],
    dtype=float,
)


yc = np.array(
    [
        2,
        1,
        0,
    ],
)


axis_c.axvline(
    1.0,
    linestyle="--",
    linewidth=0.9,
    alpha=0.65,
)


axis_c.errorbar(
    model_or,
    yc,
    xerr=[
        model_or - model_low,
        model_high - model_or,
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
    0.05,
    1.90,
)


axis_c.set_ylim(
    -0.55,
    2.55,
)


axis_c.set_yticks(
    yc
)

axis_c.set_yticklabels(
    model_labels
)


axis_c.tick_params(
    axis="y",
    pad=6,
)


axis_c.set_xlabel(
    "Odds ratio for NIGHT-dominant status"
)


axis_c.set_title(
    "C  Coast association under alternative adjustments",
    loc="left",
    fontweight="bold",
    pad=8,
)


# Dedicated numeric column inside the right side of panel C.
effect_label_x = 1.08


for yi, estimate, lo, hi in zip(
    yc,
    model_or,
    model_low,
    model_high,
):

    axis_c.text(
        effect_label_x,
        yi,
        (
            f"OR {estimate:.2f} "
            f"[{lo:.2f}, {hi:.2f}]"
        ),
        ha="left",
        va="center",
        fontsize=7.8,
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
# PANEL D — PERTURBATION RANGES
# =============================================================================

perturb_labels = [
    "Leave-one-city\n87 fits",
    "Leave-one-country\n18 fits",
    "Leave-one-subregion\n4 fits",
]


range_low = np.array(
    [
        loo_low,
        country_low,
        subregion_low,
    ],
    dtype=float,
)


range_high = np.array(
    [
        loo_high,
        country_high,
        subregion_high,
    ],
    dtype=float,
)


yd = np.array(
    [
        2,
        1,
        0,
    ],
)


axis_d.axvline(
    1.0,
    linestyle="--",
    linewidth=0.9,
    alpha=0.65,
)


for yi, lo, hi in zip(
    yd,
    range_low,
    range_high,
):

    axis_d.hlines(
        yi,
        lo,
        hi,
        linewidth=2.0,
    )

    axis_d.plot(
        [
            lo,
            hi,
        ],
        [
            yi,
            yi,
        ],
        "|",
        markersize=10,
    )

    axis_d.plot(
        primary_or,
        yi,
        "o",
        markersize=5.5,
    )


axis_d.set_xscale(
    "log"
)


axis_d.set_xlim(
    0.15,
    1.40,
)


axis_d.set_ylim(
    -0.55,
    2.55,
)


axis_d.set_yticks(
    yd
)

axis_d.set_yticklabels(
    perturb_labels
)


axis_d.tick_params(
    axis="y",
    pad=6,
)


axis_d.set_xlabel(
    "Range of fitted ocean-coast odds ratios"
)


axis_d.set_title(
    "D  Influence and geographic perturbation",
    loc="left",
    fontweight="bold",
    pad=8,
)


# Dedicated numeric column.
range_label_x = 0.83


for yi, lo, hi in zip(
    yd,
    range_low,
    range_high,
):

    axis_d.text(
        range_label_x,
        yi,
        f"{lo:.2f}–{hi:.2f}",
        ha="left",
        va="center",
        fontsize=7.8,
    )


axis_d.grid(
    axis="x",
    linestyle=":",
    linewidth=0.6,
    alpha=0.28,
)


axis_d.spines["top"].set_visible(False)
axis_d.spines["right"].set_visible(False)


# =============================================================================
# SAVE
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


plt.close(
    figure
)


# =============================================================================
# SOURCE OUTPUTS
# =============================================================================

window.to_parquet(
    OUTDIR
    / "Figure_7_window_rank_source.parquet",
    index=False,
)


top20.to_parquet(
    OUTDIR
    / "Figure_7_top20_source.parquet",
    index=False,
)


adjustment_source = pd.DataFrame(
    {
        "model":
            [
                "Primary + elevation",
                "Koppen-family adjusted",
                "Latitude + longitude adjusted",
            ],

        "odds_ratio":
            model_or,

        "ci_low":
            model_low,

        "ci_high":
            model_high,
    }
)


adjustment_source.to_parquet(
    OUTDIR
    / "Figure_7_adjustment_source.parquet",
    index=False,
)


perturbation_source = pd.DataFrame(
    {
        "perturbation":
            [
                "Leave one city out",
                "Leave one country out",
                "Leave one subregion out",
            ],

        "minimum_or":
            range_low,

        "maximum_or":
            range_high,

        "primary_or":
            primary_or,
    }
)


perturbation_source.to_parquet(
    OUTDIR
    / "Figure_7_perturbation_source.parquet",
    index=False,
)


# =============================================================================
# QA
# =============================================================================

qa = pd.DataFrame(
    [
        {
            "test": "window_rows",
            "observed": len(window),
            "expected": 6,
            "pass": len(window) == 6,
        },

        {
            "test": "top20_rows",
            "observed": len(top20),
            "expected": 6,
            "pass": len(top20) == 6,
        },

        {
            "test": "primary_coast_or",
            "observed": primary_or,
            "expected": 0.3513090738597638,
            "pass": np.isclose(
                primary_or,
                0.3513090738597638,
            ),
        },

        {
            "test": "loo_direction",
            "observed": loo_high < 1,
            "expected": True,
            "pass": loo_high < 1,
        },

        {
            "test": "country_direction",
            "observed": country_high < 1,
            "expected": True,
            "pass": country_high < 1,
        },

        {
            "test": "subregion_direction",
            "observed": subregion_high < 1,
            "expected": True,
            "pass": subregion_high < 1,
        },
    ]
)


if not qa["pass"].all():

    print(
        qa.to_string(
            index=False
        )
    )

    raise RuntimeError(
        "Figure 7 QA failed."
    )


qa_path = (
    OUTDIR
    / "Figure_7_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTDIR
    / "Figure_7_QA.csv",
    index=False,
)


# =============================================================================
# CAPTION
# =============================================================================

caption = (
    "Robustness of the principal longitudinal and geographic results. "
    "Panel A shows Spearman correlations between full-period city rankings "
    "and rankings estimated over alternative temporal windows. Panel B shows "
    "exact top-20 membership overlap for the same windows. Panel C reports "
    "the ocean-coast association from the primary elevation-adjusted Firth "
    "model and from Köppen-family and linear latitude/longitude adjusted "
    "sensitivity models; points are odds ratios and bars are 95% confidence "
    "intervals. Panel D shows ranges of fitted ocean-coast odds ratios across "
    "leave-one-city-out, leave-one-country-out and leave-one-subregion-out "
    "perturbations; these ranges are sensitivity ranges, not confidence "
    "intervals. Temporal rankings remain moderately to strongly correlated "
    "while exact extreme-city membership is more sensitive. The ocean-coast "
    "association remains directionally stable across adjustment and influence "
    "analyses, although effect magnitude and regional portability are less "
    "certain. Associations are observational."
)


caption_path = (
    OUTDIR
    / "Figure_7_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# REPORT
# =============================================================================

print(
    "=" * 104
)

print(
    "FIGURE 7 COMPLETE"
)

print(
    "=" * 104
)


print()

print(
    "TEMPORAL ROBUSTNESS"
)


for label, rho, overlap in zip(
    x_labels,
    rank_values,
    top_values,
):

    print(
        f"{label.replace(chr(10), ' ')} | "
        f"rho={rho:.3f} | "
        f"Top-20 overlap={overlap:.0f}%"
    )


print()

print(
    "COAST ASSOCIATION"
)


print(
    f"Primary: "
    f"{primary_or:.3f} "
    f"[{primary_low:.3f}, {primary_high:.3f}]"
)


print(
    f"Koppen adjusted: "
    f"{climate_or:.3f} "
    f"[{climate_low:.3f}, {climate_high:.3f}]"
)


print(
    f"Latitude/longitude adjusted: "
    f"{spatial_or:.3f} "
    f"[{spatial_low:.3f}, {spatial_high:.3f}]"
)


print()

print(
    "PERTURBATION RANGES"
)


print(
    f"Leave one city: "
    f"{loo_low:.3f}–{loo_high:.3f}"
)


print(
    f"Leave one country: "
    f"{country_low:.3f}–{country_high:.3f}"
)


print(
    f"Leave one subregion: "
    f"{subregion_low:.3f}–{subregion_high:.3f}"
)


print()

print(
    "Saved:"
)

print(png_path)
print(pdf_path)
print(svg_path)
print(qa_path)
print(caption_path)


print(
    "=" * 104
)