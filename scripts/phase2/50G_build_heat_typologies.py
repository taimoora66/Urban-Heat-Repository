"""
ORBIDENSE / HEAT MODELING
STEP 50G — EUROPEAN HEAT TYPOLOGIES / CITY ARCHETYPES

Purpose
-------
Create publication-quality Figure 6 from the frozen Step 47 typology outputs.

IMPORTANT
---------
This script DOES NOT:
- rerun K-means
- choose a new k
- standardize features again
- alter cluster membership
- reinterpret raw K-means labels

It visualizes and QA-checks the frozen five-cluster Step 47 solution.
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
    directory.mkdir(parents=True, exist_ok=True)


CLUSTERS_PATH = (
    TYPOLOGY_DIR /
    "phase2_city_typology_clusters.parquet"
)

PROFILES_PATH = (
    TYPOLOGY_DIR /
    "phase2_city_typology_cluster_profiles.parquet"
)

CENTROIDS_PATH = (
    TYPOLOGY_DIR /
    "phase2_city_typology_standardized_centroids.parquet"
)

REPRESENTATIVES_PATH = (
    VALIDATION_DIR /
    "phase2_typology_representative_cities.parquet"
)


PNG_PATH = FIGURE_DIR / "fig06_europe_heat_typologies.png"
PDF_PATH = FIGURE_DIR / "fig06_europe_heat_typologies.pdf"

CLUSTER_SOURCE_PATH = SOURCE_DIR / "fig06_city_clusters.parquet"
PROFILE_SOURCE_PATH = SOURCE_DIR / "fig06_cluster_profiles.parquet"
CENTROID_SOURCE_PATH = SOURCE_DIR / "fig06_centroids.parquet"
REP_SOURCE_PATH = SOURCE_DIR / "fig06_representative_cities.parquet"

PROFILE_CSV_PATH = SOURCE_DIR / "fig06_cluster_profiles.csv"
REP_CSV_PATH = SOURCE_DIR / "fig06_representative_cities.csv"

CAPTION_PATH = CAPTION_DIR / "fig06_caption.txt"

QA_PATH = QA_DIR / "step50G_figure06_qa.json"


# ============================================================
# 2. EXPECTED FROZEN STRUCTURE
# ============================================================

EXPECTED_CITIES = 1100
EXPECTED_CLUSTERS = 5
EXPECTED_REPRESENTATIVES = 50

CLUSTER_ORDER = [1, 2, 3, 4, 5]


# ============================================================
# 3. PUBLICATION STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,

    "axes.titlesize": 11,
    "axes.titleweight": "bold",

    "axes.labelsize": 10,

    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,

    "legend.fontsize": 8.5,

    "figure.titlesize": 15,
    "figure.titleweight": "bold",

    "axes.linewidth": 0.8,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    "savefig.bbox": "tight",
})


# ============================================================
# 4. HELPERS
# ============================================================

def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    ax.tick_params(
        axis="both",
        which="major",
        length=3.2,
        width=0.8,
    )

    ax.set_axisbelow(True)


def panel_title(ax, letter, title):
    ax.set_title(
        f"({letter})  {title}",
        loc="left",
        pad=10,
        fontweight="bold",
    )


# ============================================================
# 5. START
# ============================================================

print("=" * 96)
print("ORBIDENSE / HEAT MODELING")
print("STEP 50G — EUROPEAN HEAT TYPOLOGIES / CITY ARCHETYPES")
print("=" * 96)
print()


# ============================================================
# 6. VERIFY FILES
# ============================================================

input_paths = {
    "clusters": CLUSTERS_PATH,
    "profiles": PROFILES_PATH,
    "centroids": CENTROIDS_PATH,
    "representatives": REPRESENTATIVES_PATH,
}

for name, path in input_paths.items():

    if not path.exists():
        raise FileNotFoundError(
            f"Missing frozen Step 47 {name} source:\n{path}"
        )

    print(f"{name.upper()}:")
    print(path)
    print()


# ============================================================
# 7. LOAD
# ============================================================

clusters = pd.read_parquet(CLUSTERS_PATH)
profiles = pd.read_parquet(PROFILES_PATH)
centroids = pd.read_parquet(CENTROIDS_PATH)
representatives = pd.read_parquet(REPRESENTATIVES_PATH)


print(f"City cluster rows       : {len(clusters):,}")
print(f"Cluster profile rows    : {len(profiles):,}")
print(f"Centroid rows           : {len(centroids):,}")
print(f"Representative rows     : {len(representatives):,}")
print()


# ============================================================
# 8. REQUIRED COLUMNS
# ============================================================

cluster_required = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",
    "population_2025",
    "scope_latitude",
    "scope_longitude",

    "utci_trend",
    "t2m_trend",
    "night_trend",

    "trend_crossmetric_range",
    "high_disagreement_percent",
    "mean_percentile_range",

    "utci_mean_rank",
    "night_mean_rank",

    "utci_rank_sd",
    "night_rank_sd",

    "utci_top_decile_years",
    "t2m_top_decile_years",
    "night_top_decile_years",

    "cluster_id",
    "raw_kmeans_cluster",

    "distance_to_centroid",
    "assignment_margin",
    "assignment_margin_percentile",
    "low_assignment_confidence",
]


profile_required = [
    "cluster_id",
    "cities",
    "cluster_percent",

    "mean_utci_trend",
    "mean_t2m_trend",
    "mean_night_trend",

    "mean_trend_crossmetric_range",
    "mean_high_disagreement_percent",
    "mean_mean_percentile_range",

    "mean_utci_mean_rank",
    "mean_night_mean_rank",

    "mean_utci_rank_sd",
    "mean_night_rank_sd",

    "mean_utci_top_decile_years",
    "mean_t2m_top_decile_years",
    "mean_night_top_decile_years",
]


centroid_required = [
    "cluster_id",
    "raw_kmeans_cluster",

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


rep_required = [
    "city_id",
    "city_name",
    "country",
    "un_m49_subregion",

    "cluster_id",

    "distance_to_centroid",
    "assignment_margin",
    "assignment_margin_percentile",

    "low_assignment_confidence",

    "representative_rank_within_cluster",
]


# ============================================================
# 9. SCIENTIFIC QA
# ============================================================

problems = []


def check_columns(df, required, name):

    missing = [
        col for col in required
        if col not in df.columns
    ]

    for col in missing:
        problems.append(
            f"{name}: missing column {col}"
        )


check_columns(
    clusters,
    cluster_required,
    "clusters",
)

check_columns(
    profiles,
    profile_required,
    "profiles",
)

check_columns(
    centroids,
    centroid_required,
    "centroids",
)

check_columns(
    representatives,
    rep_required,
    "representatives",
)


if problems:
    print("COLUMN QA FAIL")

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


# ------------------------------------------------------------
# Row counts
# ------------------------------------------------------------

if len(clusters) != EXPECTED_CITIES:
    problems.append(
        f"Cluster table rows = {len(clusters)}; "
        f"expected {EXPECTED_CITIES}."
    )


if clusters["city_id"].nunique() != EXPECTED_CITIES:
    problems.append(
        "Cluster table does not contain exactly "
        "1100 unique cities."
    )


if len(profiles) != EXPECTED_CLUSTERS:
    problems.append(
        f"Profile rows = {len(profiles)}; expected 5."
    )


if len(centroids) != EXPECTED_CLUSTERS:
    problems.append(
        f"Centroid rows = {len(centroids)}; expected 5."
    )


if len(representatives) != EXPECTED_REPRESENTATIVES:
    problems.append(
        f"Representative rows = {len(representatives)}; "
        f"expected 50."
    )


# ------------------------------------------------------------
# Cluster IDs
# ------------------------------------------------------------

cluster_ids = sorted(
    clusters["cluster_id"]
    .dropna()
    .astype(int)
    .unique()
    .tolist()
)


profile_ids = sorted(
    profiles["cluster_id"]
    .dropna()
    .astype(int)
    .unique()
    .tolist()
)


centroid_ids = sorted(
    centroids["cluster_id"]
    .dropna()
    .astype(int)
    .unique()
    .tolist()
)


rep_ids = sorted(
    representatives["cluster_id"]
    .dropna()
    .astype(int)
    .unique()
    .tolist()
)


if cluster_ids != CLUSTER_ORDER:
    problems.append(
        f"Unexpected city cluster IDs: {cluster_ids}"
    )


if profile_ids != CLUSTER_ORDER:
    problems.append(
        f"Unexpected profile cluster IDs: {profile_ids}"
    )


if centroid_ids != CLUSTER_ORDER:
    problems.append(
        f"Unexpected centroid cluster IDs: {centroid_ids}"
    )


if rep_ids != CLUSTER_ORDER:
    problems.append(
        f"Unexpected representative cluster IDs: {rep_ids}"
    )


# ------------------------------------------------------------
# Cluster sizes
# ------------------------------------------------------------

observed_sizes = (
    clusters
    .groupby("cluster_id")
    .size()
    .sort_index()
)


profile_sizes = (
    profiles
    .set_index("cluster_id")["cities"]
    .sort_index()
)


for cid in CLUSTER_ORDER:

    observed = int(
        observed_sizes.get(cid, 0)
    )

    profile = int(
        profile_sizes.get(cid, -1)
    )

    if observed != profile:

        problems.append(
            f"Cluster {cid}: membership count {observed} "
            f"!= profile count {profile}."
        )


if int(profiles["cities"].sum()) != EXPECTED_CITIES:

    problems.append(
        "Cluster-profile city counts do not sum to 1100."
    )


if not np.isclose(
    profiles["cluster_percent"].sum(),
    100.0,
    atol=0.2,
):

    problems.append(
        "Cluster percentages do not sum approximately to 100%."
    )


# ------------------------------------------------------------
# Representatives
# ------------------------------------------------------------

for cid in CLUSTER_ORDER:

    rep_subset = representatives.loc[
        representatives["cluster_id"] == cid
    ]

    if len(rep_subset) != 10:

        problems.append(
            f"Cluster {cid}: expected 10 representative cities, "
            f"found {len(rep_subset)}."
        )


# ------------------------------------------------------------
# Coordinates
# ------------------------------------------------------------

if clusters["scope_latitude"].isna().any():
    problems.append(
        "Missing city latitude values."
    )


if clusters["scope_longitude"].isna().any():
    problems.append(
        "Missing city longitude values."
    )


invalid_lat = (
    (clusters["scope_latitude"] < -90)
    |
    (clusters["scope_latitude"] > 90)
)

invalid_lon = (
    (clusters["scope_longitude"] < -180)
    |
    (clusters["scope_longitude"] > 180)
)


if invalid_lat.any():
    problems.append(
        "Invalid latitude values detected."
    )


if invalid_lon.any():
    problems.append(
        "Invalid longitude values detected."
    )


# ------------------------------------------------------------
# Assignment values
# ------------------------------------------------------------

if (clusters["distance_to_centroid"] < 0).any():
    problems.append(
        "Negative distance_to_centroid values detected."
    )


if (
    (clusters["assignment_margin_percentile"] < 0)
    |
    (clusters["assignment_margin_percentile"] > 100)
).any():

    problems.append(
        "assignment_margin_percentile outside 0–100."
    )


# ============================================================
# 10. STOP IF QA FAILS
# ============================================================

if problems:

    print("=" * 96)
    print("STEP 50G — INPUT QA FAIL")
    print("=" * 96)

    for problem in problems:
        print(" -", problem)

    raise SystemExit(1)


print("Frozen Step 47 scientific QA: PASS")
print()


# ============================================================
# 11. SORT / FREEZE FIGURE SOURCES
# ============================================================

clusters = (
    clusters
    .sort_values(
        ["cluster_id", "city_id"]
    )
    .reset_index(drop=True)
)


profiles = (
    profiles
    .sort_values("cluster_id")
    .reset_index(drop=True)
)


centroids = (
    centroids
    .sort_values("cluster_id")
    .reset_index(drop=True)
)


representatives = (
    representatives
    .sort_values(
        [
            "cluster_id",
            "representative_rank_within_cluster",
        ]
    )
    .reset_index(drop=True)
)


# ============================================================
# 12. SAVE FIGURE SOURCES
# ============================================================

clusters.to_parquet(
    CLUSTER_SOURCE_PATH,
    index=False,
)

profiles.to_parquet(
    PROFILE_SOURCE_PATH,
    index=False,
)

centroids.to_parquet(
    CENTROID_SOURCE_PATH,
    index=False,
)

representatives.to_parquet(
    REP_SOURCE_PATH,
    index=False,
)

profiles.to_csv(
    PROFILE_CSV_PATH,
    index=False,
)

representatives.to_csv(
    REP_CSV_PATH,
    index=False,
)


# ============================================================
# 13. PRINT CLUSTER SUMMARY
# ============================================================

print("=" * 96)
print("FROZEN FIVE-TYPOLOGY SOLUTION")
print("=" * 96)
print()


print(
    profiles[
        [
            "cluster_id",
            "cities",
            "cluster_percent",
            "mean_utci_trend",
            "mean_t2m_trend",
            "mean_night_trend",
            "mean_high_disagreement_percent",
            "mean_utci_rank_sd",
            "mean_night_rank_sd",
        ]
    ].to_string(index=False)
)

print()


# ============================================================
# 14. FIGURE SETUP
# ============================================================

fig = plt.figure(
    figsize=(13.0, 9.2)
)


gs = fig.add_gridspec(
    2,
    2,
    left=0.07,
    right=0.97,
    bottom=0.075,
    top=0.875,
    wspace=0.27,
    hspace=0.37,
)


ax_map = fig.add_subplot(gs[0, 0])
ax_heat = fig.add_subplot(gs[0, 1])
ax_bar = fig.add_subplot(gs[1, 0])
ax_rep = fig.add_subplot(gs[1, 1])


fig.suptitle(
    "European cities form five distinct long-term heat typologies",
    x=0.07,
    y=0.965,
    ha="left",
)


fig.text(
    0.07,
    0.925,
    "Frozen Step 47 solution  ·  1,100 European cities  ·  1991–2025",
    fontsize=10.2,
    ha="left",
)


# ============================================================
# 15. PANEL A — GEOGRAPHIC DISTRIBUTION
# ============================================================

panel_title(
    ax_map,
    "a",
    "Geographic distribution",
)


# Five stable plotting categories.
# Matplotlib default categorical palette is intentionally used.
for cid in CLUSTER_ORDER:

    data = clusters.loc[
        clusters["cluster_id"] == cid
    ]

    ax_map.scatter(
        data["scope_longitude"],
        data["scope_latitude"],
        s=12,
        alpha=0.68,
        label=f"Typology {cid}",
        linewidths=0,
    )


ax_map.set_xlim(
    clusters["scope_longitude"].min() - 3,
    clusters["scope_longitude"].max() + 3,
)

ax_map.set_ylim(
    clusters["scope_latitude"].min() - 2,
    clusters["scope_latitude"].max() + 2,
)


ax_map.set_xlabel("Longitude")
ax_map.set_ylabel("Latitude")


ax_map.grid(
    True,
    linewidth=0.5,
    alpha=0.12,
)


ax_map.legend(
    frameon=False,
    loc="lower left",
    ncol=2,
    handletextpad=0.4,
    columnspacing=0.9,
)


clean_axis(ax_map)


# ============================================================
# 16. PANEL B — STANDARDIZED TYPOLOGY FINGERPRINTS
# ============================================================

panel_title(
    ax_heat,
    "b",
    "Standardized typology fingerprints",
)


fingerprint_columns = [
    "z_utci_trend",
    "z_t2m_trend",
    "z_night_trend",

    "z_trend_crossmetric_range",
    "z_high_disagreement_percent",
    "z_mean_percentile_range",

    "z_utci_rank_sd",
    "z_night_rank_sd",

    "z_utci_top_decile_years",
    "z_t2m_top_decile_years",
    "z_night_top_decile_years",
]


fingerprint_labels = [
    "UTCI trend",
    "T2M trend",
    "Night trend",

    "Trend disagreement",
    "Annual disagreement",
    "Percentile disagreement",

    "UTCI rank variability",
    "Night rank variability",

    "UTCI top-decile years",
    "T2M top-decile years",
    "Night top-decile years",
]


matrix = (
    centroids
    .set_index("cluster_id")
    .loc[CLUSTER_ORDER, fingerprint_columns]
    .to_numpy(dtype=float)
)


limit = float(
    np.nanmax(
        np.abs(matrix)
    )
)


if not np.isfinite(limit) or limit == 0:
    limit = 1.0


im = ax_heat.imshow(
    matrix,
    aspect="auto",
    cmap="RdBu_r",
    vmin=-limit,
    vmax=limit,
)


ax_heat.set_yticks(
    np.arange(EXPECTED_CLUSTERS)
)

ax_heat.set_yticklabels(
    [
        f"Typology {cid}"
        for cid in CLUSTER_ORDER
    ]
)


ax_heat.set_xticks(
    np.arange(
        len(fingerprint_labels)
    )
)

ax_heat.set_xticklabels(
    fingerprint_labels,
    rotation=48,
    ha="right",
    rotation_mode="anchor",
)


# Zero-centred standardized profiles:
for i in range(matrix.shape[0]):

    for j in range(matrix.shape[1]):

        value = matrix[i, j]

        ax_heat.text(
            j,
            i,
            f"{value:+.1f}",
            ha="center",
            va="center",
            fontsize=7.0,
        )


cbar = fig.colorbar(
    im,
    ax=ax_heat,
    fraction=0.035,
    pad=0.025,
)


cbar.set_label(
    "Standardized centroid (z)"
)


# ============================================================
# 17. PANEL C — TYPOLOGY PREVALENCE
# ============================================================

panel_title(
    ax_bar,
    "c",
    "Typology prevalence",
)


bar_labels = [
    f"Typology {cid}"
    for cid in profiles["cluster_id"]
]


bars = ax_bar.barh(
    bar_labels,
    profiles["cluster_percent"],
)


ax_bar.invert_yaxis()


ax_bar.set_xlabel(
    "Share of European cities (%)"
)


ax_bar.set_ylabel("")


ax_bar.xaxis.grid(
    True,
    linewidth=0.6,
    alpha=0.15,
)


clean_axis(ax_bar)


for bar, (_, row) in zip(
    bars,
    profiles.iterrows(),
):

    width = float(
        bar.get_width()
    )

    ax_bar.text(
        width + 0.4,
        bar.get_y() + bar.get_height() / 2,
        (
            f"{row['cluster_percent']:.1f}%"
            f"  ({int(row['cities'])})"
        ),
        va="center",
        fontsize=9,
    )


ax_bar.set_xlim(
    0,
    profiles["cluster_percent"].max() * 1.28,
)


# ============================================================
# 18. PANEL D — REPRESENTATIVE CITIES
# ============================================================

panel_title(
    ax_rep,
    "d",
    "Representative cities",
)


ax_rep.axis("off")


# Use the three closest-to-centroid cities per typology.
rep_lines = []


for cid in CLUSTER_ORDER:

    subset = (
        representatives.loc[
            representatives["cluster_id"] == cid
        ]
        .sort_values(
            "representative_rank_within_cluster"
        )
        .head(3)
    )


    city_strings = []

    for _, row in subset.iterrows():

        city = str(
            row["city_name"]
        )

        country = str(
            row["country"]
        )

        city_strings.append(
            f"{city} ({country})"
        )


    rep_lines.append(
        (
            cid,
            city_strings,
        )
    )


y_positions = np.linspace(
    0.88,
    0.16,
    EXPECTED_CLUSTERS,
)


for (
    (cid, city_strings),
    y,
) in zip(
    rep_lines,
    y_positions,
):

    profile_row = profiles.loc[
        profiles["cluster_id"] == cid
    ].iloc[0]


    ax_rep.text(
        0.03,
        y,
        f"Typology {cid}",
        transform=ax_rep.transAxes,
        fontsize=10.3,
        fontweight="bold",
        va="center",
    )


    ax_rep.text(
        0.25,
        y,
        "  ·  ".join(city_strings),
        transform=ax_rep.transAxes,
        fontsize=9.1,
        va="center",
    )


    ax_rep.text(
        0.03,
        y - 0.065,
        (
            f"{int(profile_row['cities'])} cities  ·  "
            f"UTCI trend {profile_row['mean_utci_trend']:+.2f} °C/decade  ·  "
            f"Night trend {profile_row['mean_night_trend']:+.2f} °C/decade"
        ),
        transform=ax_rep.transAxes,
        fontsize=8.1,
        alpha=0.78,
        va="center",
    )


# ============================================================
# 19. FOOTER
# ============================================================

fig.text(
    0.07,
    0.025,
    (
        "Typologies are the frozen five-cluster Step 47 solution; "
        "Figure 6 does not rerun clustering or redefine cluster membership."
    ),
    fontsize=8.4,
    ha="left",
)


# ============================================================
# 20. SAVE FIGURE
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
# 21. CAPTION
# ============================================================

profile_caption_lines = []


for _, row in profiles.iterrows():

    profile_caption_lines.append(
        (
            f"Typology {int(row['cluster_id'])}: "
            f"{int(row['cities'])} cities "
            f"({row['cluster_percent']:.1f}%); "
            f"mean UTCI trend "
            f"{row['mean_utci_trend']:+.3f} °C/decade, "
            f"T2M trend "
            f"{row['mean_t2m_trend']:+.3f} °C/decade, "
            f"night trend "
            f"{row['mean_night_trend']:+.3f} °C/decade."
        )
    )


caption = f"""
Figure 6. European cities form five distinct long-term heat typologies.

The figure visualizes the frozen Step 47 five-cluster solution for
{EXPECTED_CITIES:,} European cities during 1991–2025. No clustering,
standardization, cluster-number selection, or cluster reassignment is
performed in Step 50G.

(a) Geographic distribution of the five frozen city typologies based on
the harmonised city coordinates.

(b) Standardized centroid fingerprints for selected dimensions of long-term
warming, cross-metric disagreement, rank variability, and persistence in
the European top decile. Values are frozen Step 47 standardized centroid
values; positive and negative values indicate positions above and below
the full-city standardized mean for each feature.

(c) Prevalence of each typology across the {EXPECTED_CITIES:,}-city European
sample.

(d) Three representative cities per typology, selected from the frozen
Step 47 representative-city table using representative rank within each
cluster. These examples are descriptive archetypes and should not be
interpreted as defining the clusters.

Frozen cluster summaries:

{chr(10).join(profile_caption_lines)}
""".strip()


CAPTION_PATH.write_text(
    caption,
    encoding="utf-8",
)


# ============================================================
# 22. OUTPUT QA
# ============================================================

qa_problems = []


outputs = [
    PNG_PATH,
    PDF_PATH,

    CLUSTER_SOURCE_PATH,
    PROFILE_SOURCE_PATH,
    CENTROID_SOURCE_PATH,
    REP_SOURCE_PATH,

    PROFILE_CSV_PATH,
    REP_CSV_PATH,

    CAPTION_PATH,
]


for path in outputs:

    if not path.exists():

        qa_problems.append(
            f"Missing output: {path}"
        )

    elif path.stat().st_size == 0:

        qa_problems.append(
            f"Empty output: {path}"
        )


# ============================================================
# 23. QA RECORD
# ============================================================

qa_record = {

    "step":
        "50G",

    "figure":
        "fig06_europe_heat_typologies",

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
        "Frozen Step 47 typology outputs",

    "clustering_recomputed":
        False,

    "cluster_number_reselected":
        False,

    "standardization_recomputed":
        False,

    "cluster_membership_modified":
        False,

    "cities":
        EXPECTED_CITIES,

    "clusters":
        EXPECTED_CLUSTERS,

    "representative_city_rows":
        EXPECTED_REPRESENTATIVES,

    "cluster_ids":
        CLUSTER_ORDER,

    "cluster_summary":
        profiles.to_dict(
            orient="records"
        ),

    "low_assignment_confidence_cities":
        int(
            clusters[
                "low_assignment_confidence"
            ].sum()
        ),

    "qa_rules": [
        "1100 frozen city memberships",
        "5 frozen cluster profiles",
        "5 frozen standardized centroids",
        "50 frozen representative-city rows",
        "10 representative cities per typology",
        "profile city counts equal membership counts",
        "profile city counts sum to 1100",
        "cluster percentages sum approximately to 100%",
        "valid geographic coordinates",
        "no clustering recomputation",
        "PNG written",
        "vector PDF written",
        "machine-readable figure sources written",
        "caption written",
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
# 24. FINAL
# ============================================================

print("=" * 96)


if qa_problems:

    print("STEP 50G — FAIL")
    print("=" * 96)

    for problem in qa_problems:
        print(" -", problem)

    raise SystemExit(1)


print("STEP 50G — PASS")
print("=" * 96)
print()


print("FIGURE 6 CREATED")
print()


print("PNG:")
print(PNG_PATH)
print()


print("VECTOR PDF:")
print(PDF_PATH)
print()


print("CITY CLUSTER SOURCE:")
print(CLUSTER_SOURCE_PATH)
print()


print("CLUSTER PROFILE SOURCE:")
print(PROFILE_SOURCE_PATH)
print()


print("STANDARDIZED CENTROID SOURCE:")
print(CENTROID_SOURCE_PATH)
print()


print("REPRESENTATIVE CITY SOURCE:")
print(REP_SOURCE_PATH)
print()


print("MANUSCRIPT CAPTION:")
print(CAPTION_PATH)
print()


print("QA:")
print(QA_PATH)
print()


print("=" * 96)
print("FROZEN TYPOLOGY SUMMARY")
print("=" * 96)
print()


for _, row in profiles.iterrows():

    print(
        f"Typology {int(row['cluster_id'])} | "
        f"{int(row['cities'])} cities "
        f"({row['cluster_percent']:.1f}%) | "
        f"UTCI {row['mean_utci_trend']:+.3f} | "
        f"T2M {row['mean_t2m_trend']:+.3f} | "
        f"Night {row['mean_night_trend']:+.3f} °C/decade"
    )


print()
print(
    "READY FOR VISUAL INSPECTION OF FIGURE 6"
)