# =============================================================================
# ORBIDENSE
# PHASE 2
# STEP 59D — FINAL PUBLICATION FIGURE 6
#
# EXPLORATORY MULTIDIMENSIONAL CITY HEAT TYPOLOGIES
#
# Scientific purpose
# ------------------
# Visualize the final Step-48B city typology solution while preserving
# the conservative interpretation established during Steps 48A–49.
#
# Final clustering solution
# -------------------------
# Algorithm:
#     K-means
#
# Final k:
#     5
#
# Representation used for clustering:
#     standardized retained original features
#
# Retained variables:
#     13
#
# Cities:
#     1,100
#
# IMPORTANT
# ---------
# PCA is used ONLY for visualization in Panel A.
# Clustering itself was NOT performed on PC1-PC2.
#
# Cluster IDs remain statistical identifiers.
# No substantive cluster names are invented here.
#
# Panels
# ------
# A. PCA projection of the 1,100 cities, coloured by final cluster.
# B. Standardized cluster centroid profiles across the 13 retained features.
# C. Cluster prevalence / cluster sizes.
# D. Candidate-k separation and stability diagnostics.
#
# Scientific interpretation
# -------------------------
# The solution represents reproducible multidimensional structure,
# but cluster separation is moderate rather than sharply discrete.
#
# No new clustering or inferential modelling is performed here.
# =============================================================================


from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[2]

PHASE2 = (
    ROOT
    / "work"
    / "phase2_longterm"
)

ANALYSIS = (
    PHASE2
    / "analysis"
)

VALIDATION = (
    PHASE2
    / "validation"
)

RELEASE = (
    PHASE2
    / "release"
)

TYPOLOGY_DIR = (
    ANALYSIS
    / "typology"
)


# =============================================================================
# FROZEN INPUTS
# =============================================================================

CLUSTERS_FILE = (
    TYPOLOGY_DIR
    / "phase2_city_typology_clusters.parquet"
)

CENTROIDS_FILE = (
    TYPOLOGY_DIR
    / "phase2_city_typology_standardized_centroids.parquet"
)

PCA_SCORES_FILE = (
    TYPOLOGY_DIR
    / "phase2_typology_pca_scores.parquet"
)

PCA_VARIANCE_FILE = (
    TYPOLOGY_DIR
    / "phase2_typology_pca_variance.parquet"
)

CLUSTER_DIAGNOSTICS_FILE = (
    TYPOLOGY_DIR
    / "phase2_typology_cluster_diagnostics.parquet"
)

CLUSTER_STABILITY_FILE = (
    TYPOLOGY_DIR
    / "phase2_typology_cluster_stability.parquet"
)

CONSTRUCTION_SUMMARY_FILE = (
    VALIDATION
    / "phase2_typology_construction_summary.json"
)

STRUCTURE_SUMMARY_FILE = (
    VALIDATION
    / "phase2_typology_structure_summary.json"
)

VALIDATION_SUMMARY_FILE = (
    VALIDATION
    / "phase2_typology_validation_summary.json"
)


# =============================================================================
# OUTPUT
# =============================================================================

OUTPUT = (
    RELEASE
    / "publication_figures"
    / "rendered"
    / "figure06_city_typologies"
)

OUTPUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITIES = 1100
EXPECTED_CLUSTERS = 5
EXPECTED_FEATURES = 13
FINAL_K = 5

CLUSTER_ORDER = [
    1,
    2,
    3,
    4,
    5,
]

FEATURE_ORDER = [
    "z_utci_trend",
    "z_t2m_trend",
    "z_night_trend",
    "z_trend_crossmetric_range",
    "z_high_disagreement_percent",
    "z_mean_percentile_range",
    "z_utci_mean_rank",
    "z_night_mean_rank",
    "z_utci_rank_sd",
    "z_night_rank_sd",
    "z_utci_top_decile_years",
    "z_t2m_top_decile_years",
    "z_night_top_decile_years",
]

FEATURE_LABELS = {
    "z_utci_trend":
        "UTCI trend",

    "z_t2m_trend":
        "T2M trend",

    "z_night_trend":
        "Night trend",

    "z_trend_crossmetric_range":
        "Trend\nrange",

    "z_high_disagreement_percent":
        "High-\ndisagreement\nfrequency",

    "z_mean_percentile_range":
        "Mean\npercentile\nrange",

    "z_utci_mean_rank":
        "UTCI\nmean rank",

    "z_night_mean_rank":
        "Night\nmean rank",

    "z_utci_rank_sd":
        "UTCI\nrank SD",

    "z_night_rank_sd":
        "Night\nrank SD",

    "z_utci_top_decile_years":
        "UTCI top-\ndecile years",

    "z_t2m_top_decile_years":
        "T2M top-\ndecile years",

    "z_night_top_decile_years":
        "Night top-\ndecile years",
}


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 116
    )

    print(text)

    print(
        "=" * 116
    )


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def load_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def save_json(
    path,
    payload,
):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


def save_figure(
    figure,
    stem,
):

    png_path = (
        OUTPUT
        / f"{stem}.png"
    )

    pdf_path = (
        OUTPUT
        / f"{stem}.pdf"
    )

    svg_path = (
        OUTPUT
        / f"{stem}.svg"
    )


    figure.savefig(
        png_path,
        dpi=600,
        bbox_inches="tight",
    )

    figure.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    figure.savefig(
        svg_path,
        bbox_inches="tight",
    )


    return {
        "png":
            str(
                png_path
            ),

        "pdf":
            str(
                pdf_path
            ),

        "svg":
            str(
                svg_path
            ),
    }


def clean_axes(axis):

    axis.spines[
        "top"
    ].set_visible(
        False
    )

    axis.spines[
        "right"
    ].set_visible(
        False
    )

    axis.grid(
        alpha=0.13,
        linewidth=0.75,
    )

    axis.tick_params(
        labelsize=9,
    )


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "PHASE 2\n"
    "STEP 59D — FINAL FIGURE 6: CITY TYPOLOGIES"
)


# =============================================================================
# INPUT CHECK
# =============================================================================

required_files = [
    CLUSTERS_FILE,
    CENTROIDS_FILE,
    PCA_SCORES_FILE,
    PCA_VARIANCE_FILE,
    CLUSTER_DIAGNOSTICS_FILE,
    CLUSTER_STABILITY_FILE,
    CONSTRUCTION_SUMMARY_FILE,
    STRUCTURE_SUMMARY_FILE,
    VALIDATION_SUMMARY_FILE,
]


for path in required_files:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required typology source:\n{path}"
        )


# =============================================================================
# LOAD DATA
# =============================================================================

clusters = pd.read_parquet(
    CLUSTERS_FILE
)

centroids = pd.read_parquet(
    CENTROIDS_FILE
)

pca_scores = pd.read_parquet(
    PCA_SCORES_FILE
)

pca_variance = pd.read_parquet(
    PCA_VARIANCE_FILE
)

diagnostics = pd.read_parquet(
    CLUSTER_DIAGNOSTICS_FILE
)

stability = pd.read_parquet(
    CLUSTER_STABILITY_FILE
)

construction_summary = load_json(
    CONSTRUCTION_SUMMARY_FILE
)

structure_summary = load_json(
    STRUCTURE_SUMMARY_FILE
)

validation_summary = load_json(
    VALIDATION_SUMMARY_FILE
)


print(
    "CITY ASSIGNMENTS:",
    len(
        clusters
    )
)

print(
    "CENTROIDS:",
    len(
        centroids
    )
)

print(
    "PCA SCORES:",
    len(
        pca_scores
    )
)

print(
    "DIAGNOSTIC K VALUES:",
    len(
        diagnostics
    )
)

print(
    "STABILITY K VALUES:",
    len(
        stability
    )
)


# =============================================================================
# VERIFY FINAL TYPOLOGY SPECIFICATION
# =============================================================================

banner(
    "VERIFYING FINAL TYPOLOGY SPECIFICATION"
)


selected_k = int(
    construction_summary[
        "selected_k"
    ]
)


final_representation = str(
    construction_summary[
        "final_representation"
    ]
)


retained_features = list(
    construction_summary[
        "retained_features"
    ]
)


final_silhouette = float(
    construction_summary[
        "final_silhouette"
    ]
)


final_calinski = float(
    construction_summary[
        "final_calinski_harabasz"
    ]
)


final_davies = float(
    construction_summary[
        "final_davies_bouldin"
    ]
)


low_confidence_cities = int(
    construction_summary[
        "low_assignment_confidence_cities"
    ]
)


low_confidence_percent = float(
    construction_summary[
        "low_assignment_confidence_percent"
    ]
)


structure_assessment = str(
    structure_summary[
        "structure_assessment"
    ]
)


hopkins_mean = float(
    structure_summary[
        "hopkins_mean"
    ]
)


substantive_labels_frozen = bool(
    construction_summary[
        "substantive_labels_frozen"
    ]
)


print(
    "SELECTED K:",
    selected_k
)

print(
    "FINAL REPRESENTATION:",
    final_representation
)

print(
    "RETAINED FEATURES:",
    len(
        retained_features
    )
)

print(
    "STRUCTURE ASSESSMENT:",
    structure_assessment
)

print(
    "SUBSTANTIVE LABELS FROZEN:",
    substantive_labels_frozen
)


if selected_k != FINAL_K:

    raise RuntimeError(
        f"Expected final k={FINAL_K}, "
        f"but construction summary reports k={selected_k}."
    )


if len(
    retained_features
) != EXPECTED_FEATURES:

    raise RuntimeError(
        f"Expected {EXPECTED_FEATURES} retained features."
    )


if substantive_labels_frozen:

    raise RuntimeError(
        "Substantive labels are reported as frozen, but this rendering "
        "script is designed for identifier-only clusters."
    )


# =============================================================================
# VERIFY CITY ASSIGNMENTS
# =============================================================================

required_cluster_columns = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "cluster_id",
    "distance_to_centroid",
    "assignment_margin",
    "assignment_margin_percentile",
    "low_assignment_confidence",
]


missing_cluster_columns = [
    column
    for column in required_cluster_columns
    if column not in clusters.columns
]


if missing_cluster_columns:

    raise RuntimeError(
        "Final cluster assignment table is missing:\n"
        +
        "\n".join(
            missing_cluster_columns
        )
    )


if len(
    clusters
) != EXPECTED_CITIES:

    raise RuntimeError(
        f"Expected {EXPECTED_CITIES} city assignments."
    )


if (
    clusters[
        "city_id"
    ]
    .nunique()
    !=
    EXPECTED_CITIES
):

    raise RuntimeError(
        "City IDs are not unique in final typology assignments."
    )


if clusters[
    "cluster_id"
].isna().any():

    raise RuntimeError(
        "Missing final cluster assignments detected."
    )


if (
    clusters[
        "cluster_id"
    ]
    .nunique()
    !=
    EXPECTED_CLUSTERS
):

    raise RuntimeError(
        f"Expected {EXPECTED_CLUSTERS} final clusters."
    )


# =============================================================================
# CLUSTER SIZE TABLE
# =============================================================================

cluster_sizes = (
    clusters[
        "cluster_id"
    ]
    .value_counts()
    .sort_index()
    .rename_axis(
        "cluster_id"
    )
    .reset_index(
        name="cities"
    )
)


cluster_sizes[
    "cluster_percent"
] = (
    100.0
    *
    cluster_sizes[
        "cities"
    ]
    /
    EXPECTED_CITIES
)


print(
    "\nFINAL CLUSTER SIZES"
)

print(
    cluster_sizes.to_string(
        index=False
    )
)


# =============================================================================
# PANEL A SOURCE
# PCA VISUALIZATION ONLY
# =============================================================================

banner(
    "BUILDING PANEL A — PCA PROJECTION"
)


required_pca_columns = [
    "city_id",
    "PC1",
    "PC2",
]


for column in required_pca_columns:

    if column not in pca_scores.columns:

        raise RuntimeError(
            f"PCA scores missing {column}."
        )


pca_plot = (
    pca_scores[
        [
            "city_id",
            "PC1",
            "PC2",
        ]
    ]
    .merge(
        clusters[
            [
                "city_id",
                "cluster_id",
                "low_assignment_confidence",
            ]
        ],
        on="city_id",
        how="left",
        validate="one_to_one",
    )
)


if pca_plot[
    "cluster_id"
].isna().any():

    raise RuntimeError(
        "Cluster assignment missing after PCA merge."
    )


pc1_variance = float(
    pca_variance.loc[
        pca_variance[
            "component"
        ]
        ==
        "PC1",
        "explained_variance_percent",
    ]
    .iloc[
        0
    ]
)


pc2_variance = float(
    pca_variance.loc[
        pca_variance[
            "component"
        ]
        ==
        "PC2",
        "explained_variance_percent",
    ]
    .iloc[
        0
    ]
)


pc12_variance = (
    pc1_variance
    +
    pc2_variance
)


# =============================================================================
# PANEL B SOURCE
# STANDARDIZED CENTROID PROFILE
# =============================================================================

banner(
    "BUILDING PANEL B — STANDARDIZED CLUSTER PROFILES"
)


required_centroid_columns = (
    [
        "cluster_id",
    ]
    +
    FEATURE_ORDER
)


missing_centroid_columns = [
    column
    for column in required_centroid_columns
    if column not in centroids.columns
]


if missing_centroid_columns:

    raise RuntimeError(
        "Standardized centroid table is missing:\n"
        +
        "\n".join(
            missing_centroid_columns
        )
    )


centroid_plot = (
    centroids[
        required_centroid_columns
    ]
    .copy()
    .sort_values(
        "cluster_id"
    )
)


if len(
    centroid_plot
) != EXPECTED_CLUSTERS:

    raise RuntimeError(
        "Expected five standardized centroid rows."
    )


heatmap_matrix = (
    centroid_plot[
        FEATURE_ORDER
    ]
    .to_numpy(
        dtype=float
    )
)


# =============================================================================
# PANEL D SOURCE
# CLUSTERING SEPARATION + STABILITY
# =============================================================================

banner(
    "BUILDING PANEL D — CLUSTER DIAGNOSTICS"
)


required_diagnostic_columns = [
    "k",
    "silhouette",
    "davies_bouldin",
]


for column in required_diagnostic_columns:

    if column not in diagnostics.columns:

        raise RuntimeError(
            f"Cluster diagnostics missing {column}."
        )


required_stability_columns = [
    "k",
    "mean_ari",
]


for column in required_stability_columns:

    if column not in stability.columns:

        raise RuntimeError(
            f"Cluster stability table missing {column}."
        )


diagnostic_plot = (
    diagnostics[
        [
            "k",
            "silhouette",
            "davies_bouldin",
        ]
    ]
    .merge(
        stability[
            [
                "k",
                "mean_ari",
            ]
        ],
        on="k",
        how="inner",
        validate="one_to_one",
    )
    .sort_values(
        "k"
    )
)


if (
    diagnostic_plot[
        "k"
    ]
    .tolist()
    !=
    [
        2,
        3,
        4,
        5,
        6,
        7,
        8,
    ]
):

    raise RuntimeError(
        "Expected cluster diagnostics for k=2 through k=8."
    )


selected_diagnostic = (
    diagnostic_plot.loc[
        diagnostic_plot[
            "k"
        ]
        ==
        FINAL_K
    ]
    .iloc[
        0
    ]
)


selected_mean_ari = float(
    selected_diagnostic[
        "mean_ari"
    ]
)


# =============================================================================
# SAVE FIGURE SOURCE TABLES
# =============================================================================

pca_plot.to_parquet(
    OUTPUT
    / "figure06_pca_projection_source.parquet",
    index=False,
)


pca_plot.to_csv(
    OUTPUT
    / "figure06_pca_projection_source.csv",
    index=False,
)


centroid_plot.to_parquet(
    OUTPUT
    / "figure06_standardized_profiles_source.parquet",
    index=False,
)


centroid_plot.to_csv(
    OUTPUT
    / "figure06_standardized_profiles_source.csv",
    index=False,
)


cluster_sizes.to_parquet(
    OUTPUT
    / "figure06_cluster_sizes_source.parquet",
    index=False,
)


cluster_sizes.to_csv(
    OUTPUT
    / "figure06_cluster_sizes_source.csv",
    index=False,
)


diagnostic_plot.to_parquet(
    OUTPUT
    / "figure06_cluster_diagnostics_source.parquet",
    index=False,
)


diagnostic_plot.to_csv(
    OUTPUT
    / "figure06_cluster_diagnostics_source.csv",
    index=False,
)


# =============================================================================
# RENDER
#
# Layout:
#
#   A spans entire top row
#
#   B     C
#
#   D spans entire bottom row
#
# This gives sufficient width to:
#   - PCA structure
#   - 13-feature heatmap
#   - diagnostic curves
# =============================================================================

banner(
    "RENDERING FINAL FIGURE 6"
)


figure = plt.figure(
    figsize=(
        14.2,
        11.0,
    )
)


grid = figure.add_gridspec(
    nrows=3,
    ncols=2,
    height_ratios=[
        1.30,
        1.10,
        0.95,
    ],
    hspace=0.43,
    wspace=0.30,
)


axis_a = figure.add_subplot(
    grid[
        0,
        :
    ]
)


axis_b = figure.add_subplot(
    grid[
        1,
        0
    ]
)


axis_c = figure.add_subplot(
    grid[
        1,
        1
    ]
)


axis_d = figure.add_subplot(
    grid[
        2,
        :
    ]
)


# =============================================================================
# PANEL A
# PCA PROJECTION OF FINAL CLUSTERS
# =============================================================================

for cluster_id in CLUSTER_ORDER:

    subset = (
        pca_plot.loc[
            pca_plot[
                "cluster_id"
            ]
            ==
            cluster_id
        ]
    )


    axis_a.scatter(
        subset[
            "PC1"
        ],
        subset[
            "PC2"
        ],
        s=18,
        alpha=0.52,
        label=(
            f"Cluster {cluster_id}"
        ),
    )


# Centroids in PCA display space.
#
# These are means of PC coordinates of cities assigned to each final
# cluster. They are visual summaries only and are not used for clustering.

pca_centroids = (
    pca_plot
    .groupby(
        "cluster_id",
        as_index=False,
    )
    .agg(
        PC1=(
            "PC1",
            "mean",
        ),
        PC2=(
            "PC2",
            "mean",
        ),
    )
)


axis_a.scatter(
    pca_centroids[
        "PC1"
    ],
    pca_centroids[
        "PC2"
    ],
    s=110,
    marker="X",
    edgecolors="black",
    linewidths=0.7,
    label="Cluster centroid",
)


for row in pca_centroids.itertuples():

    axis_a.text(
        row.PC1,
        row.PC2,
        f" {int(row.cluster_id)}",
        fontsize=9,
        fontweight="bold",
        va="center",
    )


axis_a.set_xlabel(
    f"PC1 ({pc1_variance:.1f}% variance)",
    fontsize=10,
)


axis_a.set_ylabel(
    f"PC2 ({pc2_variance:.1f}% variance)",
    fontsize=10,
)


axis_a.set_title(
    "A  Multidimensional city structure",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


axis_a.legend(
    frameon=False,
    ncol=6,
    loc="upper center",
    bbox_to_anchor=(
        0.5,
        -0.12,
    ),
    fontsize=8,
)


clean_axes(
    axis_a
)


# =============================================================================
# PANEL B
# STANDARDIZED CLUSTER PROFILE HEATMAP
# =============================================================================

max_abs = float(
    np.nanmax(
        np.abs(
            heatmap_matrix
        )
    )
)


image = axis_b.imshow(
    heatmap_matrix,
    aspect="auto",
    cmap="coolwarm",
    vmin=-max_abs,
    vmax=max_abs,
)


axis_b.set_yticks(
    np.arange(
        EXPECTED_CLUSTERS
    )
)


axis_b.set_yticklabels(
    [
        f"Cluster {cluster_id}"
        for cluster_id in CLUSTER_ORDER
    ],
    fontsize=9,
)


axis_b.set_xticks(
    np.arange(
        len(
            FEATURE_ORDER
        )
    )
)


axis_b.set_xticklabels(
    [
        FEATURE_LABELS[
            feature
        ]
        for feature in FEATURE_ORDER
    ],
    fontsize=7,
    rotation=55,
    ha="right",
)


axis_b.set_title(
    "B  Standardized cluster profiles",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


# Value annotations.
for row_index in range(
    heatmap_matrix.shape[
        0
    ]
):

    for column_index in range(
        heatmap_matrix.shape[
            1
        ]
    ):

        value = float(
            heatmap_matrix[
                row_index,
                column_index
            ]
        )


        axis_b.text(
            column_index,
            row_index,
            f"{value:+.1f}",
            ha="center",
            va="center",
            fontsize=6.5,
        )


colorbar = figure.colorbar(
    image,
    ax=axis_b,
    fraction=0.046,
    pad=0.04,
)


colorbar.set_label(
    "Standardized centroid (z-score)",
    fontsize=9,
)


colorbar.ax.tick_params(
    labelsize=8,
)


# =============================================================================
# PANEL C
# CLUSTER PREVALENCE
# =============================================================================

positions_c = np.arange(
    len(
        cluster_sizes
    )
)


axis_c.bar(
    positions_c,
    cluster_sizes[
        "cluster_percent"
    ],
    width=0.62,
)


axis_c.set_xticks(
    positions_c
)


axis_c.set_xticklabels(
    [
        f"Cluster {cluster_id}"
        for cluster_id in cluster_sizes[
            "cluster_id"
        ]
    ],
    fontsize=9,
)


axis_c.set_ylabel(
    "Cities (%)",
    fontsize=10,
)


axis_c.set_title(
    "C  Cluster prevalence",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


axis_c.set_ylim(
    0,
    float(
        cluster_sizes[
            "cluster_percent"
        ]
        .max()
    )
    *
    1.22,
)


clean_axes(
    axis_c
)


for position, row in enumerate(
    cluster_sizes.itertuples()
):

    axis_c.text(
        position,
        row.cluster_percent
        +
        0.8,
        (
            f"{row.cluster_percent:.1f}%\n"
            f"n={int(row.cities)}"
        ),
        ha="center",
        va="bottom",
        fontsize=8,
    )


# =============================================================================
# PANEL D
# SEPARATION + RESAMPLING STABILITY
#
# Two complementary diagnostics:
#
#   left axis:
#       silhouette score
#
#   right axis:
#       mean ARI
#
# The selected k=5 is marked with a vertical reference line.
#
# This panel deliberately exposes that:
#     separation is moderate
#     stability is high
# =============================================================================

axis_d_stability = (
    axis_d
    .twinx()
)


axis_d.plot(
    diagnostic_plot[
        "k"
    ],
    diagnostic_plot[
        "silhouette"
    ],
    marker="o",
    linewidth=1.8,
    label="Silhouette",
)


axis_d_stability.plot(
    diagnostic_plot[
        "k"
    ],
    diagnostic_plot[
        "mean_ari"
    ],
    marker="s",
    linestyle="--",
    linewidth=1.8,
    label="Mean ARI",
)


axis_d.axvline(
    FINAL_K,
    linestyle=":",
    linewidth=1.4,
)


axis_d.set_xlabel(
    "Number of clusters (k)",
    fontsize=10,
)


axis_d.set_ylabel(
    "Silhouette score",
    fontsize=10,
)


axis_d_stability.set_ylabel(
    "Mean resampling ARI",
    fontsize=10,
)


axis_d.set_xticks(
    diagnostic_plot[
        "k"
    ]
)


axis_d.set_ylim(
    0,
    max(
        0.40,
        float(
            diagnostic_plot[
                "silhouette"
            ]
            .max()
        )
        *
        1.18,
    ),
)


axis_d_stability.set_ylim(
    0.5,
    1.0,
)


axis_d.set_title(
    "D  Separation and resampling stability",
    loc="left",
    fontweight="bold",
    fontsize=12,
)


clean_axes(
    axis_d
)


axis_d_stability.spines[
    "top"
].set_visible(
    False
)


axis_d_stability.tick_params(
    labelsize=9,
)


# Combined legend.
handles_left, labels_left = (
    axis_d
    .get_legend_handles_labels()
)


handles_right, labels_right = (
    axis_d_stability
    .get_legend_handles_labels()
)


axis_d.legend(
    handles_left
    +
    handles_right,
    labels_left
    +
    labels_right,
    frameon=False,
    loc="lower right",
    fontsize=8.5,
)


# =============================================================================
# GLOBAL LAYOUT
#
# Deliberately absent:
#
# - overall title
# - substantive typology names
# - "natural classes" language
# - workflow labels
# - publication-status language
# - footer
# =============================================================================

figure.subplots_adjust(
    left=0.07,
    right=0.95,
    bottom=0.07,
    top=0.98,
)


figure_paths = save_figure(
    figure,
    "Figure_06_city_typologies",
)


plt.close(
    figure
)


# =============================================================================
# CAPTION
# =============================================================================

caption = (
    "Exploratory multidimensional structure of European city heat "
    "trajectories. Panel A shows the first two principal components for "
    "1,100 cities coloured by their final five-cluster assignment. "
    f"PC1 and PC2 jointly explain {pc12_variance:.1f}% of variance; "
    "the PCA projection is used for visualization only, whereas clustering "
    "was performed on the standardized 13-feature representation. "
    "Panel B shows standardized cluster centroids for the retained features; "
    "positive and negative values indicate above- and below-sample-average "
    "values respectively for each standardized feature. "
    "Panel C shows cluster prevalence. "
    "Panel D compares silhouette separation with mean resampling adjusted "
    "Rand index across candidate values of k. "
    f"The selected five-cluster solution had a silhouette score of "
    f"{final_silhouette:.3f}, Davies–Bouldin index of "
    f"{final_davies:.3f}, Calinski–Harabasz index of "
    f"{final_calinski:.1f}, and mean resampling ARI of "
    f"{selected_mean_ari:.3f}. "
    "The diagnostics support reproducible multidimensional structure but "
    "only moderate cluster separation; cluster numbers are therefore treated "
    "as statistical identifiers rather than discrete natural city types."
)


caption_path = (
    OUTPUT
    / "Figure_06_caption.txt"
)


caption_path.write_text(
    caption,
    encoding="utf-8",
)


# =============================================================================
# QA
# =============================================================================

banner(
    "STEP 59D QA"
)


qa_records = []


def add_qa(
    test,
    observed,
    expected,
    passed,
):

    qa_records.append(
        {
            "test":
                str(
                    test
                ),

            "observed":
                str(
                    observed
                ),

            "expected":
                str(
                    expected
                ),

            "pass":
                bool(
                    passed
                ),
        }
    )


add_qa(
    "city_assignments",
    len(
        clusters
    ),
    EXPECTED_CITIES,
    (
        len(
            clusters
        )
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "unique_city_ids",
    clusters[
        "city_id"
    ]
    .nunique(),
    EXPECTED_CITIES,
    (
        clusters[
            "city_id"
        ]
        .nunique()
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "cluster_count",
    clusters[
        "cluster_id"
    ]
    .nunique(),
    EXPECTED_CLUSTERS,
    (
        clusters[
            "cluster_id"
        ]
        .nunique()
        ==
        EXPECTED_CLUSTERS
    ),
)


add_qa(
    "selected_k",
    selected_k,
    FINAL_K,
    (
        selected_k
        ==
        FINAL_K
    ),
)


add_qa(
    "retained_features",
    len(
        retained_features
    ),
    EXPECTED_FEATURES,
    (
        len(
            retained_features
        )
        ==
        EXPECTED_FEATURES
    ),
)


add_qa(
    "centroid_rows",
    len(
        centroid_plot
    ),
    EXPECTED_CLUSTERS,
    (
        len(
            centroid_plot
        )
        ==
        EXPECTED_CLUSTERS
    ),
)


add_qa(
    "pca_rows",
    len(
        pca_plot
    ),
    EXPECTED_CITIES,
    (
        len(
            pca_plot
        )
        ==
        EXPECTED_CITIES
    ),
)


add_qa(
    "candidate_k_rows",
    len(
        diagnostic_plot
    ),
    7,
    (
        len(
            diagnostic_plot
        )
        ==
        7
    ),
)


add_qa(
    "substantive_labels_not_frozen",
    substantive_labels_frozen,
    False,
    (
        substantive_labels_frozen
        is False
    ),
)


add_qa(
    "low_confidence_assignment_count",
    int(
        clusters[
            "low_assignment_confidence"
        ]
        .sum()
    ),
    low_confidence_cities,
    (
        int(
            clusters[
                "low_assignment_confidence"
            ]
            .sum()
        )
        ==
        low_confidence_cities
    ),
)


for extension in [
    "png",
    "pdf",
    "svg",
]:

    path = Path(
        figure_paths[
            extension
        ]
    )


    add_qa(
        f"figure_{extension}_created",
        path.exists(),
        True,
        path.exists(),
    )


qa = pd.DataFrame(
    qa_records
)


qa[
    "test"
] = qa[
    "test"
].astype(str)


qa[
    "observed"
] = qa[
    "observed"
].astype(str)


qa[
    "expected"
] = qa[
    "expected"
].astype(str)


qa[
    "pass"
] = qa[
    "pass"
].astype(bool)


qa_path = (
    OUTPUT
    / "Figure_06_QA.parquet"
)


qa.to_parquet(
    qa_path,
    index=False,
)


qa.to_csv(
    OUTPUT
    / "Figure_06_QA.csv",
    index=False,
)


print(
    qa.to_string(
        index=False
    )
)


if not qa[
    "pass"
].all():

    raise RuntimeError(
        "Figure 6 QA failed."
    )


# =============================================================================
# METADATA
# =============================================================================

metadata = {

    "created_utc":
        utc_now(),

    "figure":
        "Figure 6",

    "scientific_role":
        (
            "Exploratory multidimensional structure of "
            "European city heat trajectories"
        ),

    "cities":
        EXPECTED_CITIES,

    "selected_k":
        selected_k,

    "final_representation":
        final_representation,

    "retained_feature_count":
        len(
            retained_features
        ),

    "retained_features":
        retained_features,

    "cluster_sizes":
        {
            str(
                int(
                    row.cluster_id
                )
            ):
            int(
                row.cities
            )

            for row in cluster_sizes.itertuples()
        },

    "pca_visualization": {

        "pc1_variance_percent":
            pc1_variance,

        "pc2_variance_percent":
            pc2_variance,

        "pc1_pc2_combined_percent":
            pc12_variance,

        "used_for_clustering":
            False,
    },

    "selected_solution_diagnostics": {

        "silhouette":
            final_silhouette,

        "calinski_harabasz":
            final_calinski,

        "davies_bouldin":
            final_davies,

        "mean_resampling_ari":
            selected_mean_ari,

        "hopkins_mean":
            hopkins_mean,

        "structure_assessment":
            structure_assessment,
    },

    "assignment_uncertainty": {

        "low_confidence_cities":
            low_confidence_cities,

        "low_confidence_percent":
            low_confidence_percent,
    },

    "interpretation_policy": {

        "cluster_ids_are_identifiers":
            True,

        "substantive_labels_frozen":
            substantive_labels_frozen,

        "natural_class_claim":
            False,

        "recommended_language":
            (
                "exploratory multidimensional trajectory groups"
            ),
    },

    "sources": {

        "clusters":
            str(
                CLUSTERS_FILE
            ),

        "standardized_centroids":
            str(
                CENTROIDS_FILE
            ),

        "pca_scores":
            str(
                PCA_SCORES_FILE
            ),

        "pca_variance":
            str(
                PCA_VARIANCE_FILE
            ),

        "cluster_diagnostics":
            str(
                CLUSTER_DIAGNOSTICS_FILE
            ),

        "cluster_stability":
            str(
                CLUSTER_STABILITY_FILE
            ),

        "construction_summary":
            str(
                CONSTRUCTION_SUMMARY_FILE
            ),

        "structure_summary":
            str(
                STRUCTURE_SUMMARY_FILE
            ),

        "validation_summary":
            str(
                VALIDATION_SUMMARY_FILE
            ),
    },

    "outputs":
        figure_paths,

    "caption":
        str(
            caption_path
        ),

    "qa":
        str(
            qa_path
        ),
}


metadata_path = (
    OUTPUT
    / "Figure_06_metadata.json"
)


save_json(
    metadata_path,
    metadata,
)


# =============================================================================
# FINAL SCIENTIFIC SUMMARY
# =============================================================================

banner(
    "FIGURE 6 SCIENTIFIC SUMMARY"
)


print(
    "FINAL SOLUTION"
)

print(
    "k:",
    selected_k
)

print(
    "Representation:",
    final_representation
)

print(
    "Features:",
    len(
        retained_features
    )
)


print(
    "\nCLUSTER SIZES"
)

print(
    cluster_sizes.to_string(
        index=False
    )
)


print(
    "\nPCA DISPLAY"
)

print(
    "PC1 variance:",
    round(
        pc1_variance,
        2,
    ),
    "%"
)

print(
    "PC2 variance:",
    round(
        pc2_variance,
        2,
    ),
    "%"
)

print(
    "Combined:",
    round(
        pc12_variance,
        2,
    ),
    "%"
)


print(
    "\nSELECTED-K DIAGNOSTICS"
)

print(
    "Silhouette:",
    round(
        final_silhouette,
        4,
    )
)

print(
    "Davies-Bouldin:",
    round(
        final_davies,
        4,
    )
)

print(
    "Calinski-Harabasz:",
    round(
        final_calinski,
        2,
    )
)

print(
    "Mean resampling ARI:",
    round(
        selected_mean_ari,
        4,
    )
)

print(
    "Hopkins mean:",
    round(
        hopkins_mean,
        4,
    )
)


print(
    "\nASSIGNMENT UNCERTAINTY"
)

print(
    "Low-confidence cities:",
    low_confidence_cities,
    "/",
    EXPECTED_CITIES
)

print(
    "Low-confidence percent:",
    round(
        low_confidence_percent,
        1,
    ),
    "%"
)


print(
    "\nINTERPRETATION"
)

print(
    "Reproducible multidimensional structure with moderate "
    "cluster separation."
)

print(
    "Cluster IDs are statistical identifiers, not substantive "
    "natural city classes."
)


banner(
    "OUTPUT INVENTORY"
)


print(
    "\nPNG:"
)

print(
    figure_paths[
        "png"
    ]
)


print(
    "\nPDF:"
)

print(
    figure_paths[
        "pdf"
    ]
)


print(
    "\nSVG:"
)

print(
    figure_paths[
        "svg"
    ]
)


print(
    "\nCAPTION:"
)

print(
    caption_path
)


print(
    "\nMETADATA:"
)

print(
    metadata_path
)


print(
    "\nQA:"
)

print(
    qa_path
)


banner(
    "STEP 59D — PASS\n"
    "FINAL PUBLICATION FIGURE 6 RENDERED."
)