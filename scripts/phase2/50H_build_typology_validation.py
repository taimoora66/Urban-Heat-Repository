"""
ORBIDENSE / HEAT MODELING
STEP 50H — TYPOLOGY VALIDATION

Scientific role
---------------
Validate and package the frozen Step 47 five-cluster European heat typology.

IMPORTANT
---------
This script DOES NOT:
- rerun clustering
- alter k
- alter city assignments
- re-standardize clustering features
- redefine typologies

It uses frozen Step 47 validation outputs only.

Outputs
-------
Figure 7:
    fig07_typology_validation.png
    fig07_typology_validation.pdf

Machine-readable sources:
    fig07_city_validation.parquet
    fig07_boundary_cities.parquet
    fig07_confidence_sensitivity.parquet
    fig07_interpretation_evidence.parquet
    fig07_pairwise_tests.parquet
    fig07_validation_summary.parquet
    fig07_validation_summary.csv

Other:
    fig07_caption.txt
    step50H_figure07_qa.json

NOTE
----
Visualization is provisional. Professional redesign will be performed
after the complete Step 50 scientific pipeline has been frozen.
"""

from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# 1. PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = ROOT / "work" / "phase2_longterm"

TYPOLOGY_DIR = PHASE2 / "analysis" / "typology"
VALIDATION_DIR = PHASE2 / "analysis" / "typology_validation"

STEP50 = PHASE2 / "visual_products" / "step50"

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


# =============================================================================
# 2. FROZEN INPUTS
# =============================================================================

CLUSTERS_PATH = (
    TYPOLOGY_DIR
    / "phase2_city_typology_clusters.parquet"
)

BOUNDARY_PATH = (
    VALIDATION_DIR
    / "phase2_typology_boundary_cities.parquet"
)

VALIDATION_PATH = (
    VALIDATION_DIR
    / "phase2_typology_city_validation_features.parquet"
)

CONFIDENCE_PATH = (
    VALIDATION_DIR
    / "phase2_typology_confidence_sensitivity_profiles.parquet"
)

INTERPRETATION_PATH = (
    VALIDATION_DIR
    / "phase2_typology_interpretation_evidence.parquet"
)

PAIRWISE_PATH = (
    VALIDATION_DIR
    / "phase2_typology_pairwise_tests.parquet"
)


# Optional frozen Step 47 validation products

EFFECT_SIZES_PATH = (
    VALIDATION_DIR
    / "phase2_typology_effect_sizes.parquet"
)

EXTERNAL_PROFILES_PATH = (
    VALIDATION_DIR
    / "phase2_typology_external_cluster_profiles.parquet"
)

GEOGRAPHY_PATH = (
    VALIDATION_DIR
    / "phase2_typology_geography_association.parquet"
)


# =============================================================================
# 3. OUTPUTS
# =============================================================================

PNG_PATH = (
    FIGURE_DIR
    / "fig07_typology_validation.png"
)

PDF_PATH = (
    FIGURE_DIR
    / "fig07_typology_validation.pdf"
)

CITY_SOURCE_PATH = (
    SOURCE_DIR
    / "fig07_city_validation.parquet"
)

BOUNDARY_SOURCE_PATH = (
    SOURCE_DIR
    / "fig07_boundary_cities.parquet"
)

CONFIDENCE_SOURCE_PATH = (
    SOURCE_DIR
    / "fig07_confidence_sensitivity.parquet"
)

INTERPRETATION_SOURCE_PATH = (
    SOURCE_DIR
    / "fig07_interpretation_evidence.parquet"
)

PAIRWISE_SOURCE_PATH = (
    SOURCE_DIR
    / "fig07_pairwise_tests.parquet"
)

SUMMARY_PATH = (
    SOURCE_DIR
    / "fig07_validation_summary.parquet"
)

SUMMARY_CSV_PATH = (
    SOURCE_DIR
    / "fig07_validation_summary.csv"
)

PAIRWISE_SUMMARY_PATH = (
    SOURCE_DIR
    / "fig07_pairwise_summary.parquet"
)

CAPTION_PATH = (
    CAPTION_DIR
    / "fig07_caption.txt"
)

QA_PATH = (
    QA_DIR
    / "step50H_figure07_qa.json"
)


# =============================================================================
# 4. FROZEN EXPECTATIONS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_CLUSTERS = 5
EXPECTED_BOUNDARY_ROWS = 50
EXPECTED_CONFIDENCE_ROWS = 10
EXPECTED_INTERPRETATION_ROWS = 250
EXPECTED_PAIRWISE_ROWS = 500

CLUSTER_ORDER = [1, 2, 3, 4, 5]


# =============================================================================
# 5. PROVISIONAL FIGURE STYLE
# =============================================================================

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "DejaVu Sans",
        ],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.titlesize": 14,
        "figure.titleweight": "bold",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
    }
)


# =============================================================================
# 6. HELPERS
# =============================================================================

def section(title):
    print()
    print("=" * 100)
    print(title)
    print("=" * 100)
    print()


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        axis="y",
        linewidth=0.5,
        alpha=0.18,
    )

    ax.set_axisbelow(True)


def panel_title(ax, letter, title):
    ax.set_title(
        f"({letter})  {title}",
        loc="left",
        pad=9,
        fontweight="bold",
    )


def safe_read(path):
    if not path.exists():
        return None

    return pd.read_parquet(path)


def require_file(path, label):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing frozen Step 47 source "
            f"({label}):\n{path}"
        )


def require_columns(
    df,
    required,
    table_name,
    problems,
):
    missing = [
        column
        for column in required
        if column not in df.columns
    ]

    for column in missing:
        problems.append(
            f"{table_name}: missing required "
            f"column '{column}'."
        )


# =============================================================================
# 7. START
# =============================================================================

section(
    "ORBIDENSE / HEAT MODELING\n"
    "STEP 50H — TYPOLOGY VALIDATION"
)


# =============================================================================
# 8. VERIFY INPUT FILES
# =============================================================================

required_paths = {
    "city clusters": CLUSTERS_PATH,
    "boundary cities": BOUNDARY_PATH,
    "city validation features": VALIDATION_PATH,
    "confidence sensitivity": CONFIDENCE_PATH,
    "interpretation evidence": INTERPRETATION_PATH,
    "pairwise tests": PAIRWISE_PATH,
}


for label, path in required_paths.items():
    require_file(
        path,
        label,
    )

    print(f"{label.upper()}:")
    print(path)
    print()


# =============================================================================
# 9. LOAD FROZEN TABLES
# =============================================================================

clusters = pd.read_parquet(
    CLUSTERS_PATH
)

boundary = pd.read_parquet(
    BOUNDARY_PATH
)

validation = pd.read_parquet(
    VALIDATION_PATH
)

confidence = pd.read_parquet(
    CONFIDENCE_PATH
)

interpretation = pd.read_parquet(
    INTERPRETATION_PATH
)

pairwise = pd.read_parquet(
    PAIRWISE_PATH
)


# Optional products

effect_sizes = safe_read(
    EFFECT_SIZES_PATH
)

external_profiles = safe_read(
    EXTERNAL_PROFILES_PATH
)

geography = safe_read(
    GEOGRAPHY_PATH
)


section("FROZEN TABLES LOADED")

print(
    f"City clusters          : "
    f"{len(clusters):,}"
)

print(
    f"Boundary cities        : "
    f"{len(boundary):,}"
)

print(
    f"Validation features    : "
    f"{len(validation):,}"
)

print(
    f"Confidence sensitivity : "
    f"{len(confidence):,}"
)

print(
    f"Interpretation evidence: "
    f"{len(interpretation):,}"
)

print(
    f"Pairwise tests         : "
    f"{len(pairwise):,}"
)

if effect_sizes is not None:
    print(
        f"Effect sizes           : "
        f"{len(effect_sizes):,}"
    )

if external_profiles is not None:
    print(
        f"External profiles      : "
        f"{len(external_profiles):,}"
    )

if geography is not None:
    print(
        f"Geography association  : "
        f"{len(geography):,}"
    )


# =============================================================================
# 10. SCHEMA VALIDATION
# =============================================================================

problems = []


require_columns(
    clusters,
    [
        "city_id",
        "cluster_id",
        "distance_to_centroid",
        "assignment_margin",
        "assignment_margin_percentile",
        "low_assignment_confidence",
    ],
    "clusters",
    problems,
)


require_columns(
    boundary,
    [
        "city_id",
        "city_name",
        "country",
        "cluster_id",
        "distance_to_centroid",
        "assignment_margin",
        "assignment_margin_percentile",
        "low_assignment_confidence",
        "boundary_rank_within_cluster",
    ],
    "boundary",
    problems,
)


require_columns(
    validation,
    [
        "city_id",
        "city_name",
        "country",
        "cluster_id",
        "distance_to_centroid",
        "assignment_margin",
        "assignment_margin_percentile",
        "low_assignment_confidence",
    ],
    "validation",
    problems,
)


require_columns(
    confidence,
    [
        "subset",
        "cluster_id",
        "cities",
    ],
    "confidence",
    problems,
)


require_columns(
    interpretation,
    [
        "cluster_id",
        "variable",
        "cluster_mean",
        "cluster_median",
        "overall_mean",
        "standardized_difference_from_overall",
        "direction",
    ],
    "interpretation",
    problems,
)


require_columns(
    pairwise,
    [
        "variable",
        "cluster_a",
        "cluster_b",
        "n_a",
        "n_b",
        "median_a",
        "median_b",
        "median_difference_a_minus_b",
        "mann_whitney_u",
        "p_value",
        "rank_biserial",
        "q_value",
        "fdr_significant_05",
    ],
    "pairwise",
    problems,
)


if problems:
    section("STEP 50H — SCHEMA QA FAIL")

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


# =============================================================================
# 11. STRUCTURAL QA
# =============================================================================

if len(clusters) != EXPECTED_CITIES:
    problems.append(
        f"Cluster rows = {len(clusters)}; "
        f"expected {EXPECTED_CITIES}."
    )


if clusters["city_id"].nunique() != EXPECTED_CITIES:
    problems.append(
        "Cluster table does not contain "
        "1,100 unique cities."
    )


if len(validation) != EXPECTED_CITIES:
    problems.append(
        f"Validation rows = {len(validation)}; "
        f"expected {EXPECTED_CITIES}."
    )


if validation["city_id"].nunique() != EXPECTED_CITIES:
    problems.append(
        "Validation table does not contain "
        "1,100 unique cities."
    )


if len(boundary) != EXPECTED_BOUNDARY_ROWS:
    problems.append(
        f"Boundary rows = {len(boundary)}; "
        f"expected {EXPECTED_BOUNDARY_ROWS}."
    )


if len(confidence) != EXPECTED_CONFIDENCE_ROWS:
    problems.append(
        f"Confidence rows = {len(confidence)}; "
        f"expected {EXPECTED_CONFIDENCE_ROWS}."
    )


if len(interpretation) != EXPECTED_INTERPRETATION_ROWS:
    problems.append(
        f"Interpretation rows = "
        f"{len(interpretation)}; "
        f"expected "
        f"{EXPECTED_INTERPRETATION_ROWS}."
    )


if len(pairwise) != EXPECTED_PAIRWISE_ROWS:
    problems.append(
        f"Pairwise rows = {len(pairwise)}; "
        f"expected {EXPECTED_PAIRWISE_ROWS}."
    )


cluster_ids = sorted(
    clusters[
        "cluster_id"
    ]
    .dropna()
    .astype(int)
    .unique()
    .tolist()
)


if cluster_ids != CLUSTER_ORDER:
    problems.append(
        f"Unexpected cluster IDs: "
        f"{cluster_ids}"
    )


# =============================================================================
# 12. VERIFY CITY ASSIGNMENT CONSISTENCY
# =============================================================================

assignment_check = (
    clusters[
        [
            "city_id",
            "cluster_id",
        ]
    ]
    .merge(
        validation[
            [
                "city_id",
                "cluster_id",
            ]
        ],
        on="city_id",
        how="outer",
        suffixes=(
            "_cluster",
            "_validation",
        ),
        indicator=True,
    )
)


if not (
    assignment_check["_merge"]
    == "both"
).all():
    problems.append(
        "City membership mismatch between "
        "cluster and validation tables."
    )


same_assignment = (
    assignment_check[
        "cluster_id_cluster"
    ]
    ==
    assignment_check[
        "cluster_id_validation"
    ]
)


if not same_assignment.all():
    problems.append(
        "Cluster assignments differ "
        "between frozen tables."
    )


# =============================================================================
# 13. BOUNDARY CITY QA
# =============================================================================

unknown_boundary = (
    set(boundary["city_id"])
    -
    set(clusters["city_id"])
)


if unknown_boundary:
    problems.append(
        f"{len(unknown_boundary)} boundary "
        "cities are absent from cluster table."
    )


boundary_counts = (
    boundary
    .groupby("cluster_id")
    .size()
)


for cluster_id in CLUSTER_ORDER:

    count = int(
        boundary_counts.get(
            cluster_id,
            0,
        )
    )

    if count != 10:
        problems.append(
            f"Cluster {cluster_id}: "
            f"boundary rows = {count}; "
            "expected 10."
        )


# =============================================================================
# 14. ASSIGNMENT PERCENTILE QA
# =============================================================================

percentiles = pd.to_numeric(
    validation[
        "assignment_margin_percentile"
    ],
    errors="coerce",
)


if percentiles.isna().any():
    problems.append(
        "Missing/non-numeric assignment "
        "margin percentile detected."
    )


if (
    (percentiles < 0)
    |
    (percentiles > 100)
).any():
    problems.append(
        "Assignment-margin percentiles "
        "outside 0–100."
    )


# =============================================================================
# 15. PAIRWISE QA
# =============================================================================

if pairwise[
    "fdr_significant_05"
].isna().any():
    problems.append(
        "Missing FDR-significance values "
        "in pairwise tests."
    )


# =============================================================================
# 16. STOP IF SCIENTIFIC INPUT QA FAILS
# =============================================================================

if problems:
    section("STEP 50H — INPUT QA FAIL")

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


print()
print(
    "Frozen Step 47 scientific/structural QA: PASS"
)


# =============================================================================
# 17. CLUSTER CONFIDENCE SUMMARY
# =============================================================================

cluster_confidence_summary = (
    validation
    .groupby(
        "cluster_id",
        as_index=False,
    )
    .agg(
        cities=(
            "city_id",
            "size",
        ),

        median_assignment_margin=(
            "assignment_margin",
            "median",
        ),

        mean_assignment_margin=(
            "assignment_margin",
            "mean",
        ),

        median_distance_to_centroid=(
            "distance_to_centroid",
            "median",
        ),

        mean_distance_to_centroid=(
            "distance_to_centroid",
            "mean",
        ),

        low_confidence_cities=(
            "low_assignment_confidence",
            "sum",
        ),
    )
)


cluster_confidence_summary[
    "low_confidence_percent"
] = (
    cluster_confidence_summary[
        "low_confidence_cities"
    ]
    /
    cluster_confidence_summary[
        "cities"
    ]
    * 100.0
)


# =============================================================================
# 18. INTERPRETATION SUMMARY
# =============================================================================

interpretation_work = (
    interpretation.copy()
)


interpretation_work[
    "standardized_difference_from_overall"
] = pd.to_numeric(
    interpretation_work[
        "standardized_difference_from_overall"
    ],
    errors="coerce",
)


interpretation_work[
    "absolute_standardized_difference"
] = (
    interpretation_work[
        "standardized_difference_from_overall"
    ].abs()
)


interpretation_summary = (
    interpretation_work
    .groupby(
        "cluster_id",
        as_index=False,
    )
    .agg(
        variables=(
            "variable",
            "size",
        ),

        median_absolute_standardized_difference=(
            "absolute_standardized_difference",
            "median",
        ),

        mean_absolute_standardized_difference=(
            "absolute_standardized_difference",
            "mean",
        ),

        maximum_absolute_standardized_difference=(
            "absolute_standardized_difference",
            "max",
        ),
    )
)


# =============================================================================
# 19. PAIRWISE CLUSTER SUMMARY
# =============================================================================

pairwise_work = pairwise.copy()


pairwise_work[
    "rank_biserial"
] = pd.to_numeric(
    pairwise_work[
        "rank_biserial"
    ],
    errors="coerce",
)


pairwise_work[
    "absolute_rank_biserial"
] = (
    pairwise_work[
        "rank_biserial"
    ].abs()
)


pairwise_summary = (
    pairwise_work
    .groupby(
        [
            "cluster_a",
            "cluster_b",
        ],
        as_index=False,
    )
    .agg(
        variables_tested=(
            "variable",
            "size",
        ),

        fdr_significant_variables=(
            "fdr_significant_05",
            "sum",
        ),

        median_absolute_rank_biserial=(
            "absolute_rank_biserial",
            "median",
        ),

        mean_absolute_rank_biserial=(
            "absolute_rank_biserial",
            "mean",
        ),
    )
)


pairwise_summary[
    "fdr_significant_percent"
] = (
    pairwise_summary[
        "fdr_significant_variables"
    ]
    /
    pairwise_summary[
        "variables_tested"
    ]
    * 100.0
)


# =============================================================================
# 20. FINAL CLUSTER VALIDATION SUMMARY
# =============================================================================

validation_summary = (
    cluster_confidence_summary
    .merge(
        interpretation_summary,
        on="cluster_id",
        how="left",
        validate="one_to_one",
    )
    .sort_values("cluster_id")
    .reset_index(drop=True)
)


# =============================================================================
# 21. OVERALL VALIDATION RESULTS
# =============================================================================

overall_low_confidence = int(
    validation[
        "low_assignment_confidence"
    ].sum()
)


overall_low_confidence_percent = (
    overall_low_confidence
    /
    EXPECTED_CITIES
    * 100.0
)


total_pairwise_tests = int(
    len(pairwise)
)


total_pairwise_fdr = int(
    pairwise[
        "fdr_significant_05"
    ].sum()
)


total_pairwise_fdr_percent = (
    total_pairwise_fdr
    /
    total_pairwise_tests
    * 100.0
)


# =============================================================================
# 22. TERMINAL SUMMARY
# =============================================================================

section("TYPOLOGY ASSIGNMENT CONFIDENCE")


print(
    validation_summary[
        [
            "cluster_id",
            "cities",
            "median_assignment_margin",
            "median_distance_to_centroid",
            "low_confidence_cities",
            "low_confidence_percent",
            "median_absolute_standardized_difference",
        ]
    ].to_string(
        index=False
    )
)


print()

print(
    "Low-assignment-confidence cities: "
    f"{overall_low_confidence:,}/"
    f"{EXPECTED_CITIES:,} "
    f"({overall_low_confidence_percent:.1f}%)"
)


print(
    "FDR-significant pairwise comparisons: "
    f"{total_pairwise_fdr:,}/"
    f"{total_pairwise_tests:,} "
    f"({total_pairwise_fdr_percent:.1f}%)"
)


# =============================================================================
# 23. SAVE MACHINE-READABLE SOURCES
# =============================================================================

validation.to_parquet(
    CITY_SOURCE_PATH,
    index=False,
)

boundary.to_parquet(
    BOUNDARY_SOURCE_PATH,
    index=False,
)

confidence.to_parquet(
    CONFIDENCE_SOURCE_PATH,
    index=False,
)

interpretation.to_parquet(
    INTERPRETATION_SOURCE_PATH,
    index=False,
)

pairwise.to_parquet(
    PAIRWISE_SOURCE_PATH,
    index=False,
)

validation_summary.to_parquet(
    SUMMARY_PATH,
    index=False,
)

validation_summary.to_csv(
    SUMMARY_CSV_PATH,
    index=False,
)

pairwise_summary.to_parquet(
    PAIRWISE_SUMMARY_PATH,
    index=False,
)


# =============================================================================
# 24. FIGURE 7
# =============================================================================

fig = plt.figure(
    figsize=(13.2, 9.2)
)


gs = fig.add_gridspec(
    nrows=2,
    ncols=2,
    left=0.08,
    right=0.96,
    bottom=0.10,
    top=0.86,
    wspace=0.30,
    hspace=0.42,
)


ax_a = fig.add_subplot(
    gs[0, 0]
)

ax_b = fig.add_subplot(
    gs[0, 1]
)

ax_c = fig.add_subplot(
    gs[1, 0]
)

ax_d = fig.add_subplot(
    gs[1, 1]
)


fig.suptitle(
    "Validation of the five European heat typologies",
    x=0.08,
    y=0.965,
    ha="left",
)


fig.text(
    0.08,
    0.922,
    (
        "Frozen Step 47 validation  ·  "
        "1,100 European cities  ·  "
        "five-cluster solution"
    ),
    fontsize=10,
    ha="left",
)


# =============================================================================
# 25. PANEL A — ASSIGNMENT MARGINS
# =============================================================================

panel_title(
    ax_a,
    "a",
    "Assignment confidence by typology",
)


margin_data = []


for cluster_id in CLUSTER_ORDER:

    values = (
        validation.loc[
            validation[
                "cluster_id"
            ]
            == cluster_id,
            "assignment_margin",
        ]
        .dropna()
        .to_numpy()
    )

    margin_data.append(
        values
    )


# Matplotlib 3.11 compatible:
# tick_labels= rather than labels=

ax_a.boxplot(
    margin_data,
    tick_labels=[
        f"T{cluster_id}"
        for cluster_id
        in CLUSTER_ORDER
    ],
    showfliers=False,
)


ax_a.set_xlabel(
    "Typology"
)

ax_a.set_ylabel(
    "Assignment margin"
)


clean_axis(
    ax_a
)


# =============================================================================
# 26. PANEL B — LOW CONFIDENCE
# =============================================================================

panel_title(
    ax_b,
    "b",
    "Cities close to typology boundaries",
)


x_labels = [
    f"T{int(cluster_id)}"
    for cluster_id
    in validation_summary[
        "cluster_id"
    ]
]


low_values = (
    validation_summary[
        "low_confidence_percent"
    ]
    .astype(float)
    .to_numpy()
)


bars_b = ax_b.bar(
    x_labels,
    low_values,
)


ax_b.set_xlabel(
    "Typology"
)

ax_b.set_ylabel(
    "Low-confidence cities (%)"
)


clean_axis(
    ax_b
)


upper_b = (
    max(low_values)
    * 1.28
    if len(low_values)
    else 1
)

ax_b.set_ylim(
    0,
    upper_b,
)


for bar, (_, row) in zip(
    bars_b,
    validation_summary.iterrows(),
):

    value = float(
        row[
            "low_confidence_percent"
        ]
    )

    n = int(
        row[
            "low_confidence_cities"
        ]
    )

    ax_b.text(
        bar.get_x()
        +
        bar.get_width() / 2,
        value
        +
        upper_b * 0.025,
        f"{value:.1f}%\n(n={n})",
        ha="center",
        va="bottom",
        fontsize=8,
    )


# =============================================================================
# 27. PANEL C — INTERPRETATION DIFFERENTIATION
# =============================================================================

panel_title(
    ax_c,
    "c",
    "Separation from the European average",
)


interpretation_values = (
    interpretation_summary[
        "median_absolute_standardized_difference"
    ]
    .astype(float)
    .to_numpy()
)


bars_c = ax_c.bar(
    [
        f"T{int(cluster_id)}"
        for cluster_id
        in interpretation_summary[
            "cluster_id"
        ]
    ],
    interpretation_values,
)


ax_c.set_xlabel(
    "Typology"
)

ax_c.set_ylabel(
    "Median |standardized difference|"
)


clean_axis(
    ax_c
)


upper_c = (
    max(interpretation_values)
    * 1.22
    if len(interpretation_values)
    else 1
)


ax_c.set_ylim(
    0,
    upper_c,
)


for bar, value in zip(
    bars_c,
    interpretation_values,
):

    ax_c.text(
        bar.get_x()
        +
        bar.get_width() / 2,
        value
        +
        upper_c * 0.025,
        f"{value:.2f}",
        ha="center",
        va="bottom",
        fontsize=8,
    )


# =============================================================================
# 28. PANEL D — PAIRWISE SEPARATION MATRIX
# =============================================================================

panel_title(
    ax_d,
    "d",
    "Pairwise typology separation",
)


matrix = np.full(
    (
        EXPECTED_CLUSTERS,
        EXPECTED_CLUSTERS,
    ),
    np.nan,
)


for _, row in pairwise_summary.iterrows():

    cluster_a = int(
        row["cluster_a"]
    )

    cluster_b = int(
        row["cluster_b"]
    )

    value = float(
        row[
            "fdr_significant_percent"
        ]
    )

    i = cluster_a - 1
    j = cluster_b - 1

    matrix[i, j] = value
    matrix[j, i] = value


# Diagonal is not a comparison.
# Use NaN rather than pretending it is 100%.

masked_matrix = np.ma.masked_invalid(
    matrix
)


cmap = plt.get_cmap(
    "viridis"
).copy()


cmap.set_bad(
    "white"
)


image = ax_d.imshow(
    masked_matrix,
    vmin=0,
    vmax=100,
    cmap=cmap,
    aspect="equal",
)


ticks = np.arange(
    EXPECTED_CLUSTERS
)


tick_names = [
    f"T{cluster_id}"
    for cluster_id
    in CLUSTER_ORDER
]


ax_d.set_xticks(
    ticks,
    labels=tick_names,
)

ax_d.set_yticks(
    ticks,
    labels=tick_names,
)


ax_d.set_xlabel(
    "Typology"
)

ax_d.set_ylabel(
    "Typology"
)


for i in range(
    EXPECTED_CLUSTERS
):

    for j in range(
        EXPECTED_CLUSTERS
    ):

        if i == j:

            text = "—"

        elif np.isfinite(
            matrix[i, j]
        ):

            text = (
                f"{matrix[i, j]:.0f}%"
            )

        else:

            text = ""


        if text:

            value = (
                matrix[i, j]
                if np.isfinite(
                    matrix[i, j]
                )
                else 0
            )

            text_color = (
                "white"
                if value >= 55
                else "black"
            )

            ax_d.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=8.5,
                color=text_color,
            )


colorbar = fig.colorbar(
    image,
    ax=ax_d,
    fraction=0.046,
    pad=0.04,
)


colorbar.set_label(
    "FDR-significant variables (%)"
)


# =============================================================================
# 29. FIGURE FOOTER
# =============================================================================

fig.text(
    0.08,
    0.035,
    (
        "Validation uses frozen Step 47 assignments and "
        "statistical outputs. No clustering or city "
        "reassignment is performed in Step 50H."
    ),
    fontsize=8.2,
    ha="left",
)


# =============================================================================
# 30. SAVE FIGURE
# =============================================================================

fig.savefig(
    PNG_PATH,
    dpi=320,
    facecolor="white",
)


fig.savefig(
    PDF_PATH,
    facecolor="white",
)


plt.close(
    fig
)


# =============================================================================
# 31. MANUSCRIPT CAPTION
# =============================================================================

caption = f"""
Figure 7. Validation of the frozen five-typology European heat classification.

The figure evaluates assignment confidence and statistical differentiation
of the five frozen Step 47 city typologies without rerunning clustering or
altering city membership.

Panel (a) shows distributions of assignment margins within each typology.
Larger margins indicate stronger separation between the assigned typology and
the nearest competing typology under the frozen classification.

Panel (b) reports the percentage of cities flagged by the frozen Step 47
validation analysis as having low assignment confidence. Across the complete
sample, {overall_low_confidence:,} of {EXPECTED_CITIES:,} cities
({overall_low_confidence_percent:.1f}%) were flagged.

Panel (c) summarizes differentiation of each typology from the European city
sample using the median absolute standardized difference across the frozen
interpretation-evidence variables.

Panel (d) reports the percentage of pairwise Mann-Whitney comparisons between
each pair of typologies that remain significant after false-discovery-rate
correction. Across all {total_pairwise_tests:,} frozen comparisons,
{total_pairwise_fdr:,} ({total_pairwise_fdr_percent:.1f}%) were
FDR-significant.

The boundary-city, confidence-sensitivity, interpretation-evidence and
pairwise-test products are retained as machine-readable Figure 7 sources.
These diagnostics quantify classification confidence and statistical
separation; they do not establish the five typologies as immutable or
universally transferable natural classes.
""".strip()


CAPTION_PATH.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# 32. OUTPUT QA
# =============================================================================

output_problems = []


required_outputs = [
    PNG_PATH,
    PDF_PATH,
    CITY_SOURCE_PATH,
    BOUNDARY_SOURCE_PATH,
    CONFIDENCE_SOURCE_PATH,
    INTERPRETATION_SOURCE_PATH,
    PAIRWISE_SOURCE_PATH,
    SUMMARY_PATH,
    SUMMARY_CSV_PATH,
    PAIRWISE_SUMMARY_PATH,
    CAPTION_PATH,
]


for path in required_outputs:

    if not path.exists():

        output_problems.append(
            f"Missing output: {path}"
        )

    elif path.stat().st_size <= 0:

        output_problems.append(
            f"Empty output: {path}"
        )


# =============================================================================
# 33. QA RECORD
# =============================================================================

qa_record = {
    "step": "50H",

    "figure":
        "fig07_typology_validation",

    "status":
        (
            "PASS"
            if not output_problems
            else "FAIL"
        ),

    "created_utc":
        datetime.now(
            timezone.utc
        ).isoformat(),

    "scientific_authority":
        (
            "Frozen Step 47 typology "
            "and typology-validation outputs"
        ),

    "clustering_recomputed":
        False,

    "cluster_assignments_modified":
        False,

    "cities":
        EXPECTED_CITIES,

    "clusters":
        EXPECTED_CLUSTERS,

    "boundary_city_rows":
        int(
            len(boundary)
        ),

    "confidence_sensitivity_rows":
        int(
            len(confidence)
        ),

    "interpretation_evidence_rows":
        int(
            len(interpretation)
        ),

    "pairwise_test_rows":
        int(
            len(pairwise)
        ),

    "low_assignment_confidence_cities":
        overall_low_confidence,

    "low_assignment_confidence_percent":
        float(
            overall_low_confidence_percent
        ),

    "fdr_significant_pairwise_tests":
        total_pairwise_fdr,

    "fdr_significant_pairwise_percent":
        float(
            total_pairwise_fdr_percent
        ),

    "cluster_validation_summary":
        validation_summary.to_dict(
            orient="records"
        ),

    "pairwise_cluster_summary":
        pairwise_summary.to_dict(
            orient="records"
        ),

    "optional_sources_present": {
        "effect_sizes":
            effect_sizes is not None,

        "external_cluster_profiles":
            external_profiles
            is not None,

        "geography_association":
            geography is not None,
    },

    "qa_rules": [
        "1100 frozen city assignments",
        "1100 frozen validation rows",
        "5 frozen cluster IDs",
        "50 boundary-city rows",
        "10 boundary cities per typology",
        "10 confidence-sensitivity rows",
        "250 interpretation-evidence rows",
        "500 pairwise-test rows",
        "city assignments identical across frozen tables",
        "assignment percentiles constrained to 0–100",
        "no clustering recomputation",
        "no city reassignment",
        "PNG written",
        "vector PDF written",
        "machine-readable sources written",
        "caption written",
    ],

    "problems":
        output_problems,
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


# =============================================================================
# 34. FINAL STATUS
# =============================================================================

section(
    "STEP 50H — "
    + (
        "PASS"
        if not output_problems
        else "FAIL"
    )
)


if output_problems:

    for problem in output_problems:
        print(" -", problem)

    raise SystemExit(1)


print("FIGURE 7 CREATED")
print()

print("PNG:")
print(PNG_PATH)
print()

print("VECTOR PDF:")
print(PDF_PATH)
print()

print("CITY VALIDATION SOURCE:")
print(CITY_SOURCE_PATH)
print()

print("BOUNDARY CITY SOURCE:")
print(BOUNDARY_SOURCE_PATH)
print()

print("CONFIDENCE-SENSITIVITY SOURCE:")
print(CONFIDENCE_SOURCE_PATH)
print()

print("INTERPRETATION EVIDENCE:")
print(INTERPRETATION_SOURCE_PATH)
print()

print("PAIRWISE TEST SOURCE:")
print(PAIRWISE_SOURCE_PATH)
print()

print("VALIDATION SUMMARY:")
print(SUMMARY_PATH)
print()

print("MANUSCRIPT CAPTION:")
print(CAPTION_PATH)
print()

print("QA:")
print(QA_PATH)
print()


section("FROZEN VALIDATION SUMMARY")


print(
    f"Low-confidence cities       : "
    f"{overall_low_confidence:,}/"
    f"{EXPECTED_CITIES:,} "
    f"({overall_low_confidence_percent:.1f}%)"
)


print(
    f"FDR-significant comparisons: "
    f"{total_pairwise_fdr:,}/"
    f"{total_pairwise_tests:,} "
    f"({total_pairwise_fdr_percent:.1f}%)"
)


print()


print(
    validation_summary[
        [
            "cluster_id",
            "cities",
            "median_assignment_margin",
            "median_distance_to_centroid",
            "low_confidence_cities",
            "low_confidence_percent",
            "median_absolute_standardized_difference",
        ]
    ].to_string(
        index=False
    )
)


print()

print(
    "READY FOR STEP 50I — FINAL STEP-50 "
    "SCIENTIFIC PRODUCT AUDIT / MANIFEST"
)