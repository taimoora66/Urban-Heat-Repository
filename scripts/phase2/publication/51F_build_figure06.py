"""
ORBIDENSE / HEAT MODELING
STEP 51F — PUBLICATION FIGURE 6

Figure:
European urban heat regimes

Panels
------
A. Geographic distribution of the five urban heat regimes.

B. Standardized heat-regime profiles using the existing standardized
   centroid variables produced by the clustering analysis.

C. Regional composition of each regime using the existing city-level
   cluster assignments and UN M49 European subregions.

Scientific contract
-------------------
This publication script DOES NOT:
    - rerun K-means;
    - standardize variables;
    - recompute centroids;
    - reassign cities;
    - recompute trends;
    - refit any model;
    - perform new inferential statistics.

Panel B uses the existing standardized centroid coordinates directly.

Panel C performs only a descriptive count/proportion aggregation of the
existing city-level assignments by existing UN M49 subregion.

Representative-city data are preserved in the publication source-data
directory but are not displayed in the main figure.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:
    import geopandas as gpd
except ImportError:
    gpd = None


# =============================================================================
# PROJECT PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

STEP50_DIR = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "visual_products"
    / "step50"
    / "source_tables"
)

CENTROIDS_FILE = STEP50_DIR / "fig06_centroids.parquet"
CITIES_FILE = STEP50_DIR / "fig06_city_clusters.parquet"
PROFILES_FILE = STEP50_DIR / "fig06_cluster_profiles.parquet"
REPRESENTATIVES_FILE = STEP50_DIR / "fig06_representative_cities.parquet"

BOUNDARY_FILE = (
    PROJECT_ROOT
    / "data"
    / "boundaries"
    / "natural_earth"
    / "ne_50m_admin_0_countries"
    / "ne_50m_admin_0_countries.shp"
)

PUBLICATION_DIR = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "publication"
)

FIGURE_DIR = PUBLICATION_DIR / "figures"
SOURCE_DIR = PUBLICATION_DIR / "source_tables"
CAPTION_DIR = PUBLICATION_DIR / "captions"
QA_DIR = PUBLICATION_DIR / "qa"

PNG_FILE = FIGURE_DIR / "fig06_urban_heat_regimes.png"
PDF_FILE = FIGURE_DIR / "fig06_urban_heat_regimes.pdf"

PUB_CENTROIDS_FILE = SOURCE_DIR / "fig06_centroids.parquet"
PUB_CITIES_FILE = SOURCE_DIR / "fig06_city_clusters.parquet"
PUB_PROFILES_FILE = SOURCE_DIR / "fig06_cluster_profiles.parquet"
PUB_REPRESENTATIVES_FILE = SOURCE_DIR / "fig06_representative_cities.parquet"

REGIONAL_COMPOSITION_FILE = (
    SOURCE_DIR / "fig06_regional_composition.parquet"
)

CAPTION_FILE = CAPTION_DIR / "fig06_caption.txt"
QA_FILE = QA_DIR / "step51F_figure06_qa.json"


# =============================================================================
# EXPECTED SCIENTIFIC STRUCTURE
# =============================================================================

EXPECTED_CITY_COUNT = 1100
EXPECTED_CLUSTER_COUNT = 5
EXPECTED_CENTROID_ROWS = 5
EXPECTED_PROFILE_ROWS = 5
EXPECTED_REPRESENTATIVE_ROWS = 50


# =============================================================================
# PUBLICATION STYLE
# =============================================================================

DPI = 400

# Larger canvas gives the right column enough vertical room.
FIG_WIDTH = 15.2
FIG_HEIGHT = 10.0

CLUSTER_COLORS = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
]

REGION_COLORS = {
    "Northern Europe": "#56B4E9",
    "Western Europe": "#009E73",
    "Eastern Europe": "#D55E00",
    "Southern Europe": "#E69F00",
    "Study exception": "#999999",
}

REGION_ORDER = [
    "Northern Europe",
    "Western Europe",
    "Eastern Europe",
    "Southern Europe",
    "Study exception",
]


# =============================================================================
# STANDARDIZED CENTROID VARIABLES
# =============================================================================

# IMPORTANT:
# These are existing standardized clustering coordinates.
# No standardization is performed here.
#
# Only DISPLAY LABELS are shortened for publication readability.

CENTROID_VARIABLES = [
    ("z_utci_trend", "UTCI\ntrend"),
    ("z_t2m_trend", "T2M\ntrend"),
    ("z_night_trend", "Night\ntrend"),
    ("z_trend_crossmetric_range", "Trend\nrange"),
    ("z_high_disagreement_percent", "High\ndisagreement"),
    ("z_mean_percentile_range", "Percentile\nrange"),
    ("z_utci_mean_rank", "UTCI mean\nrank"),
    ("z_night_mean_rank", "Night mean\nrank"),
    ("z_utci_rank_sd", "UTCI rank\nSD"),
    ("z_night_rank_sd", "Night rank\nSD"),
    ("z_utci_top_decile_years", "UTCI top-decile\nyears"),
    ("z_t2m_top_decile_years", "T2M top-decile\nyears"),
    ("z_night_top_decile_years", "Night top-decile\nyears"),
]


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def banner(text: str) -> None:
    print("=" * 100)
    print(text)
    print("=" * 100)


def ensure_directories() -> None:

    for directory in [
        FIGURE_DIR,
        SOURCE_DIR,
        CAPTION_DIR,
        QA_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


def first_existing_column(
    df: pd.DataFrame,
    candidates: list[str],
    description: str,
) -> str:

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    available = "\n".join(
        f"  - {column}"
        for column in df.columns
    )

    candidates_text = "\n".join(
        f"  - {candidate}"
        for candidate in candidates
    )

    raise KeyError(
        f"\nCould not identify {description} column.\n"
        f"Candidates:\n{candidates_text}\n\n"
        f"Available columns:\n{available}"
    )


def optional_existing_column(
    df: pd.DataFrame,
    candidates: list[str],
) -> str | None:

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    return None


def cluster_sort_key(value):

    try:
        return (0, float(value))

    except (TypeError, ValueError):
        return (1, str(value))


def clean_cluster_label(value) -> str:

    if isinstance(value, (np.integer, int)):
        return f"Cluster {int(value)}"

    if isinstance(value, (np.floating, float)):
        if np.isfinite(value) and float(value).is_integer():
            return f"Cluster {int(value)}"

    text = str(value)

    if text.lower().startswith("cluster"):
        return text

    return f"Cluster {text}"


# =============================================================================
# SCHEMA RESOLUTION
# =============================================================================

def resolve_city_schema(
    cities: pd.DataFrame,
) -> dict:

    return {
        "city_id": first_existing_column(
            cities,
            ["city_id", "id"],
            "city ID",
        ),

        "city_name": first_existing_column(
            cities,
            ["city_name", "city", "name"],
            "city name",
        ),

        "country": optional_existing_column(
            cities,
            ["country", "country_name"],
        ),

        "subregion": first_existing_column(
            cities,
            [
                "un_m49_subregion",
                "subregion",
                "region",
            ],
            "UN M49 subregion",
        ),

        "population": optional_existing_column(
            cities,
            [
                "population_2025",
                "population",
            ],
        ),

        "longitude": first_existing_column(
            cities,
            [
                "scope_longitude",
                "longitude",
                "lon",
                "lng",
                "centroid_lon",
                "centroid_longitude",
            ],
            "longitude",
        ),

        "latitude": first_existing_column(
            cities,
            [
                "scope_latitude",
                "latitude",
                "lat",
                "centroid_lat",
                "centroid_latitude",
            ],
            "latitude",
        ),

        "cluster": first_existing_column(
            cities,
            [
                "cluster_id",
                "cluster",
                "cluster_label",
                "raw_kmeans_cluster",
            ],
            "cluster",
        ),

        "low_confidence": optional_existing_column(
            cities,
            [
                "low_assignment_confidence",
                "low_confidence",
            ],
        ),
    }


def resolve_cluster_column(
    df: pd.DataFrame,
    description: str,
) -> str:

    return first_existing_column(
        df,
        [
            "cluster_id",
            "cluster",
            "cluster_label",
            "raw_kmeans_cluster",
        ],
        description,
    )


# =============================================================================
# FILE VALIDATION
# =============================================================================

def validate_files() -> None:

    required = [
        CENTROIDS_FILE,
        CITIES_FILE,
        PROFILES_FILE,
        REPRESENTATIVES_FILE,
    ]

    missing = [
        str(path)
        for path in required
        if not path.exists()
    ]

    if missing:
        raise FileNotFoundError(
            "Missing Figure-6 source file(s):\n"
            + "\n".join(missing)
        )


# =============================================================================
# SCIENTIFIC INPUT VALIDATION
# =============================================================================

def validate_tables(
    centroids: pd.DataFrame,
    cities: pd.DataFrame,
    profiles: pd.DataFrame,
    representatives: pd.DataFrame,
    city_schema: dict,
    centroid_cluster_col: str,
    profile_cluster_col: str,
    representative_cluster_col: str,
) -> list[str]:

    problems = []

    if len(cities) != EXPECTED_CITY_COUNT:
        problems.append(
            f"Expected {EXPECTED_CITY_COUNT} city rows; "
            f"found {len(cities)}."
        )

    if len(centroids) != EXPECTED_CENTROID_ROWS:
        problems.append(
            f"Expected {EXPECTED_CENTROID_ROWS} centroid rows; "
            f"found {len(centroids)}."
        )

    if len(profiles) != EXPECTED_PROFILE_ROWS:
        problems.append(
            f"Expected {EXPECTED_PROFILE_ROWS} profile rows; "
            f"found {len(profiles)}."
        )

    if len(representatives) != EXPECTED_REPRESENTATIVE_ROWS:
        problems.append(
            f"Expected {EXPECTED_REPRESENTATIVE_ROWS} "
            f"representative-city rows; "
            f"found {len(representatives)}."
        )

    city_clusters = set(
        cities[city_schema["cluster"]]
        .dropna()
        .unique()
        .tolist()
    )

    centroid_clusters = set(
        centroids[centroid_cluster_col]
        .dropna()
        .unique()
        .tolist()
    )

    profile_clusters = set(
        profiles[profile_cluster_col]
        .dropna()
        .unique()
        .tolist()
    )

    representative_clusters = set(
        representatives[representative_cluster_col]
        .dropna()
        .unique()
        .tolist()
    )

    if len(city_clusters) != EXPECTED_CLUSTER_COUNT:
        problems.append(
            f"Expected {EXPECTED_CLUSTER_COUNT} clusters; "
            f"found {len(city_clusters)}."
        )

    if city_clusters != centroid_clusters:
        problems.append(
            "City cluster IDs do not match centroid cluster IDs."
        )

    if city_clusters != profile_clusters:
        problems.append(
            "City cluster IDs do not match profile cluster IDs."
        )

    if city_clusters != representative_clusters:
        problems.append(
            "City cluster IDs do not match representative-city cluster IDs."
        )

    if cities[city_schema["longitude"]].isna().any():
        problems.append(
            "Missing city longitude values."
        )

    if cities[city_schema["latitude"]].isna().any():
        problems.append(
            "Missing city latitude values."
        )

    if cities[city_schema["cluster"]].isna().any():
        problems.append(
            "Missing cluster assignments."
        )

    duplicate_ids = (
        cities[city_schema["city_id"]]
        .duplicated()
        .sum()
    )

    if duplicate_ids:
        problems.append(
            f"{duplicate_ids} duplicate city IDs detected."
        )

    if cities[city_schema["subregion"]].isna().any():
        problems.append(
            "Missing UN M49 subregion values."
        )

    required_centroid_variables = [
        variable
        for variable, _ in CENTROID_VARIABLES
    ]

    missing_centroid_variables = [
        variable
        for variable in required_centroid_variables
        if variable not in centroids.columns
    ]

    if missing_centroid_variables:
        problems.append(
            "Centroid table is missing required standardized "
            "coordinates: "
            + ", ".join(missing_centroid_variables)
        )

    else:
        if centroids[
            required_centroid_variables
        ].isna().any().any():
            problems.append(
                "Standardized centroid coordinates contain missing values."
            )

    return problems


# =============================================================================
# STYLE
# =============================================================================

def configure_style() -> None:

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.2,
            "axes.titlesize": 10.7,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 8.0,
            "figure.titlesize": 16,
            "axes.linewidth": 0.7,
            "savefig.dpi": DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


# =============================================================================
# PANEL LABEL
# =============================================================================

def panel_label(
    ax,
    letter: str,
) -> None:

    ax.text(
        -0.085,
        1.035,
        letter,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


# =============================================================================
# PANEL A — GEOGRAPHIC DISTRIBUTION
# =============================================================================

def draw_map(
    ax,
    cities: pd.DataFrame,
    city_schema: dict,
    cluster_order: list,
    color_lookup: dict,
) -> None:

    if gpd is not None and BOUNDARY_FILE.exists():

        boundaries = gpd.read_file(
            BOUNDARY_FILE
        )

        boundaries = boundaries.cx[
            -25:45,
            34:72
        ]

        boundaries.plot(
            ax=ax,
            facecolor="#F4F4F4",
            edgecolor="#B7B7B7",
            linewidth=0.45,
            zorder=0,
        )

    for cluster in cluster_order:

        subset = cities[
            cities[city_schema["cluster"]] == cluster
        ]

        ax.scatter(
            subset[city_schema["longitude"]],
            subset[city_schema["latitude"]],
            s=12,
            color=color_lookup[cluster],
            alpha=0.78,
            edgecolors="none",
            rasterized=True,
            zorder=3,
        )

    ax.set_xlim(-25, 45)
    ax.set_ylim(34, 72)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")

    ax.grid(
        True,
        linewidth=0.35,
        alpha=0.23,
    )

    ax.set_title(
        "Geographic distribution of urban heat regimes",
        loc="left",
        pad=12,
        fontweight="bold",
    )

    panel_label(
        ax,
        "A",
    )


# =============================================================================
# PANEL B — STANDARDIZED CENTROID PROFILES
# =============================================================================

def draw_standardized_profiles(
    ax,
    centroids: pd.DataFrame,
    cluster_col: str,
    cluster_order: list,
    color_lookup: dict,
) -> None:

    variables = [
        variable
        for variable, _ in CENTROID_VARIABLES
    ]

    labels = [
        label
        for _, label in CENTROID_VARIABLES
    ]

    x = np.arange(
        len(variables)
    )

    ax.axhline(
        0,
        color="#666666",
        linewidth=0.9,
        linestyle="--",
        zorder=1,
    )

    for cluster in cluster_order:

        row = centroids[
            centroids[cluster_col] == cluster
        ]

        if len(row) != 1:
            raise ValueError(
                f"Expected exactly one centroid row for "
                f"{clean_cluster_label(cluster)}; "
                f"found {len(row)}."
            )

        values = (
            row.iloc[0][variables]
            .astype(float)
            .to_numpy()
        )

        ax.plot(
            x,
            values,
            marker="o",
            markersize=4.6,
            linewidth=1.7,
            color=color_lookup[cluster],
            zorder=3,
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        labels,
        rotation=30,
        ha="right",
        rotation_mode="anchor",
    )

    ax.set_ylabel(
        "Standardized value (z-score)"
    )

    # Deliberately no x-axis label.
    # The tick labels already identify the characteristics.

    ax.grid(
        axis="y",
        linewidth=0.45,
        alpha=0.25,
    )

    ax.margins(
        x=0.025
    )

    ax.set_title(
        "Standardized heat-regime profiles",
        loc="left",
        pad=12,
        fontweight="bold",
    )

    panel_label(
        ax,
        "B",
    )


# =============================================================================
# PANEL C — REGIONAL COMPOSITION
# =============================================================================

def build_regional_composition(
    cities: pd.DataFrame,
    city_schema: dict,
    cluster_order: list,
) -> pd.DataFrame:

    working = cities[
        [
            city_schema["cluster"],
            city_schema["subregion"],
        ]
    ].copy()

    working.columns = [
        "cluster_id",
        "subregion",
    ]

    counts = (
        working
        .groupby(
            [
                "cluster_id",
                "subregion",
            ],
            observed=False,
        )
        .size()
        .rename("cities")
        .reset_index()
    )

    complete_index = pd.MultiIndex.from_product(
        [
            cluster_order,
            REGION_ORDER,
        ],
        names=[
            "cluster_id",
            "subregion",
        ],
    )

    counts = (
        counts
        .set_index(
            [
                "cluster_id",
                "subregion",
            ]
        )
        .reindex(
            complete_index,
            fill_value=0,
        )
        .reset_index()
    )

    totals = (
        counts
        .groupby("cluster_id")["cities"]
        .transform("sum")
    )

    counts["percent_within_cluster"] = np.where(
        totals > 0,
        100 * counts["cities"] / totals,
        0,
    )

    return counts


def draw_regional_composition(
    ax,
    composition: pd.DataFrame,
    cluster_order: list,
    cluster_counts: dict,
) -> None:

    y_positions = np.arange(
        len(cluster_order)
    )

    left = np.zeros(
        len(cluster_order),
        dtype=float,
    )

    for region in REGION_ORDER:

        values = []

        for cluster in cluster_order:

            subset = composition[
                (
                    composition["cluster_id"] == cluster
                )
                &
                (
                    composition["subregion"] == region
                )
            ]

            if len(subset) != 1:
                raise ValueError(
                    f"Expected one regional-composition row for "
                    f"{clean_cluster_label(cluster)} / {region}."
                )

            values.append(
                float(
                    subset.iloc[0]["percent_within_cluster"]
                )
            )

        values = np.asarray(
            values
        )

        ax.barh(
            y_positions,
            values,
            left=left,
            height=0.58,
            color=REGION_COLORS[region],
            edgecolor="white",
            linewidth=0.6,
        )

        for i, value in enumerate(values):

            if value >= 10:
                ax.text(
                    left[i] + value / 2,
                    y_positions[i],
                    f"{value:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=7.4,
                    color="black",
                )

        left += values

    ax.set_xlim(
        0,
        100,
    )

    ax.set_xticks(
        [0, 20, 40, 60, 80, 100]
    )

    ax.set_xlabel(
        "Share of cities within regime (%)"
    )

    ax.set_yticks(
        y_positions
    )

    ax.set_yticklabels(
        [
            (
                f"{clean_cluster_label(cluster)} "
                f"(n={cluster_counts[cluster]:,})"
            )
            for cluster in cluster_order
        ]
    )

    ax.invert_yaxis()

    ax.grid(
        axis="x",
        linewidth=0.4,
        alpha=0.22,
    )

    ax.set_axisbelow(
        True
    )

    ax.set_title(
        "Regional composition of urban heat regimes",
        loc="left",
        pad=12,
        fontweight="bold",
    )

    panel_label(
        ax,
        "C",
    )


# =============================================================================
# CAPTION
# =============================================================================

def build_caption(
    cluster_order: list,
    cluster_counts: dict,
) -> str:

    counts_text = "; ".join(
        (
            f"{clean_cluster_label(cluster)} "
            f"(n = {cluster_counts[cluster]:,})"
        )
        for cluster in cluster_order
    )

    return (
        "Figure 6. European urban heat regimes derived from the "
        "multivariate clustering analysis of 1,100 urban centres. "
        "Panel A shows the geographic distribution of the five "
        "city-level heat-regime assignments. "
        "Panel B shows the existing standardized cluster centroids "
        "across heat-trend, cross-metric disagreement, heat-ranking "
        "and top-decile persistence dimensions; zero denotes the "
        "standardized overall reference. "
        "Panel C shows the descriptive composition of each regime "
        "across the UN M49 European subregions. "
        "Cluster membership: "
        f"{counts_text}. "
        "The figure reproduces the existing cluster assignments and "
        "standardized centroid coordinates. No clustering, city "
        "reassignment, standardization, trend estimation or inferential "
        "analysis was rerun during publication rendering."
    )


# =============================================================================
# QA
# =============================================================================

def build_qa(
    centroids: pd.DataFrame,
    cities: pd.DataFrame,
    profiles: pd.DataFrame,
    representatives: pd.DataFrame,
    composition: pd.DataFrame,
    city_schema: dict,
    centroid_cluster_col: str,
    cluster_order: list,
    cluster_counts: dict,
) -> dict:

    standardized_variables = [
        variable
        for variable, _ in CENTROID_VARIABLES
    ]

    low_confidence_count = None

    if city_schema["low_confidence"] is not None:

        low_confidence_count = int(
            cities[
                city_schema["low_confidence"]
            ]
            .fillna(False)
            .astype(bool)
            .sum()
        )

    regional_percent_sums = (
        composition
        .groupby("cluster_id")[
            "percent_within_cluster"
        ]
        .sum()
    )

    regional_composition_valid = bool(
        np.allclose(
            regional_percent_sums.values,
            100.0,
            atol=1e-8,
        )
    )

    centroid_range = {
        variable: {
            "minimum": float(
                centroids[variable].min()
            ),
            "maximum": float(
                centroids[variable].max()
            ),
        }
        for variable in standardized_variables
    }

    return {
        "step": "51F",
        "figure": "Figure 6",

        "status": (
            "PASS"
            if regional_composition_valid
            else "FAIL"
        ),

        "scientific_recalculation": False,
        "publication_rendering_only": True,

        "clustering_rerun": False,
        "city_reassignment": False,
        "standardization_rerun": False,
        "centroid_recalculation": False,
        "trend_refitting": False,
        "inferential_recalculation": False,

        "panel_b_source":
            "existing standardized centroid coordinates",

        "panel_c_operation":
            "descriptive aggregation of existing cluster assignments "
            "by existing UN M49 subregion",

        "input_sources": {
            "centroids": str(CENTROIDS_FILE),
            "city_clusters": str(CITIES_FILE),
            "cluster_profiles": str(PROFILES_FILE),
            "representative_cities": str(REPRESENTATIVES_FILE),
        },

        "rows": {
            "centroids": int(len(centroids)),
            "city_clusters": int(len(cities)),
            "cluster_profiles": int(len(profiles)),
            "representative_cities": int(len(representatives)),
            "regional_composition": int(len(composition)),
        },

        "coordinate_columns": {
            "longitude": city_schema["longitude"],
            "latitude": city_schema["latitude"],
        },

        "subregion_column": city_schema["subregion"],
        "cluster_column": city_schema["cluster"],

        "centroid_cluster_column":
            centroid_cluster_col,

        "cluster_order": [
            str(cluster)
            for cluster in cluster_order
        ],

        "cluster_counts": {
            str(cluster): int(cluster_counts[cluster])
            for cluster in cluster_order
        },

        "standardized_centroid_variables":
            standardized_variables,

        "standardized_centroid_ranges":
            centroid_range,

        "low_assignment_confidence_count":
            low_confidence_count,

        "regional_percent_sums": {
            str(cluster): float(value)
            for cluster, value
            in regional_percent_sums.items()
        },

        "regional_composition_valid":
            regional_composition_valid,

        "representative_cities_displayed": False,
        "representative_city_table_preserved": True,

        "boundary_file": (
            str(BOUNDARY_FILE)
            if BOUNDARY_FILE.exists()
            else None
        ),

        "outputs": {
            "png": str(PNG_FILE),
            "pdf": str(PDF_FILE),
            "centroids": str(PUB_CENTROIDS_FILE),
            "city_clusters": str(PUB_CITIES_FILE),
            "cluster_profiles": str(PUB_PROFILES_FILE),
            "representative_cities": str(PUB_REPRESENTATIVES_FILE),
            "regional_composition": str(REGIONAL_COMPOSITION_FILE),
            "caption": str(CAPTION_FILE),
        },
    }


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    banner(
        "ORBIDENSE / HEAT MODELING\n"
        "STEP 51F — PUBLICATION FIGURE 6"
    )

    ensure_directories()
    validate_files()
    configure_style()

    print("\nFigure-6 source tables:\n")
    print(f"Centroids             : {CENTROIDS_FILE}")
    print(f"City assignments      : {CITIES_FILE}")
    print(f"Cluster profiles      : {PROFILES_FILE}")
    print(f"Representative cities : {REPRESENTATIVES_FILE}")

    # ------------------------------------------------------------------
    # Load existing scientific products
    # ------------------------------------------------------------------

    centroids = pd.read_parquet(
        CENTROIDS_FILE
    )

    cities = pd.read_parquet(
        CITIES_FILE
    )

    profiles = pd.read_parquet(
        PROFILES_FILE
    )

    representatives = pd.read_parquet(
        REPRESENTATIVES_FILE
    )

    print("\nTABLES LOADED")
    print(f"Centroid rows        : {len(centroids)}")
    print(f"City rows            : {len(cities)}")
    print(f"Profile rows         : {len(profiles)}")
    print(f"Representative rows  : {len(representatives)}")

    # ------------------------------------------------------------------
    # Resolve schema
    # ------------------------------------------------------------------

    city_schema = resolve_city_schema(
        cities
    )

    centroid_cluster_col = resolve_cluster_column(
        centroids,
        "centroid cluster",
    )

    profile_cluster_col = resolve_cluster_column(
        profiles,
        "profile cluster",
    )

    representative_cluster_col = resolve_cluster_column(
        representatives,
        "representative-city cluster",
    )

    print("\nCITY SCHEMA")

    for key, value in city_schema.items():
        print(f"  {key:<24}: {value}")

    # ------------------------------------------------------------------
    # Validate
    # ------------------------------------------------------------------

    problems = validate_tables(
        centroids=centroids,
        cities=cities,
        profiles=profiles,
        representatives=representatives,
        city_schema=city_schema,
        centroid_cluster_col=centroid_cluster_col,
        profile_cluster_col=profile_cluster_col,
        representative_cluster_col=representative_cluster_col,
    )

    if problems:

        print("\nSCIENTIFIC INPUT QA: FAIL")

        for problem in problems:
            print(f"  [FAIL] {problem}")

        raise ValueError(
            "\nFigure-6 source products failed validation. "
            "Publication rendering stopped."
        )

    print("\nSCIENTIFIC INPUT QA: PASS")

    # ------------------------------------------------------------------
    # Cluster order
    # ------------------------------------------------------------------

    cluster_order = sorted(
        cities[
            city_schema["cluster"]
        ]
        .dropna()
        .unique()
        .tolist(),
        key=cluster_sort_key,
    )

    cluster_counts = {
        cluster: int(
            (
                cities[
                    city_schema["cluster"]
                ] == cluster
            ).sum()
        )
        for cluster in cluster_order
    }

    color_lookup = {
        cluster: CLUSTER_COLORS[
            index % len(CLUSTER_COLORS)
        ]
        for index, cluster
        in enumerate(cluster_order)
    }

    print("\nCLUSTER COUNTS")

    for cluster in cluster_order:
        print(
            f"  {clean_cluster_label(cluster):<18}"
            f"{cluster_counts[cluster]:>5}"
        )

    # ------------------------------------------------------------------
    # Regional composition
    # ------------------------------------------------------------------

    composition = build_regional_composition(
        cities=cities,
        city_schema=city_schema,
        cluster_order=cluster_order,
    )

    percent_sums = (
        composition
        .groupby("cluster_id")[
            "percent_within_cluster"
        ]
        .sum()
    )

    if not np.allclose(
        percent_sums.values,
        100.0,
        atol=1e-8,
    ):
        raise ValueError(
            "Regional composition percentages do not sum "
            "to 100% within every cluster."
        )

    print("\nREGIONAL COMPOSITION QA")

    for cluster, value in percent_sums.items():
        print(
            f"  {clean_cluster_label(cluster):<18}"
            f"{value:>8.3f}%"
        )

    # ==================================================================
    # FIGURE LAYOUT
    # ==================================================================
    #
    # IMPORTANT:
    #
    # The layout is deliberately built using manually separated axes.
    # This prevents Panel B tick labels, Panel C title and either legend
    # from sharing the same vertical space.
    #
    # ------------------------------------------------------------------

    fig = plt.figure(
        figsize=(
            FIG_WIDTH,
            FIG_HEIGHT,
        ),
        constrained_layout=False,
        facecolor="white",
    )

    # ------------------------------------------------------------------
    # Figure heading
    # ------------------------------------------------------------------

    fig.suptitle(
        "European urban heat regimes",
        x=0.055,
        y=0.972,
        ha="left",
        va="top",
        fontsize=16.5,
        fontweight="bold",
    )

    fig.text(
        0.055,
        0.935,
        (
            "Geographic distribution, standardized multivariate "
            "characteristics and regional composition"
        ),
        ha="left",
        va="top",
        fontsize=10.2,
        color="0.28",
    )

    # ------------------------------------------------------------------
    # Dedicated cluster legend row
    # ------------------------------------------------------------------

    cluster_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="-",
            linewidth=1.6,
            markersize=5,
            color=color_lookup[cluster],
            label=(
                f"{clean_cluster_label(cluster)} "
                f"(n={cluster_counts[cluster]:,})"
            ),
        )
        for cluster in cluster_order
    ]

    fig.legend(
        handles=cluster_handles,
        loc="upper center",
        bbox_to_anchor=(
            0.685,
            0.906,
        ),
        ncol=5,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.15,
        fontsize=8.1,
    )

    # ------------------------------------------------------------------
    # Explicit axes positions
    #
    # [left, bottom, width, height]
    # ------------------------------------------------------------------

    ax_map = fig.add_axes(
        [
            0.055,
            0.205,
            0.435,
            0.585,
        ]
    )

    ax_profile = fig.add_axes(
        [
            0.565,
            0.565,
            0.395,
            0.255,
        ]
    )

    ax_region = fig.add_axes(
        [
            0.565,
            0.185,
            0.395,
            0.225,
        ]
    )

    # ------------------------------------------------------------------
    # Draw panels
    # ------------------------------------------------------------------

    draw_map(
        ax=ax_map,
        cities=cities,
        city_schema=city_schema,
        cluster_order=cluster_order,
        color_lookup=color_lookup,
    )

    draw_standardized_profiles(
        ax=ax_profile,
        centroids=centroids,
        cluster_col=centroid_cluster_col,
        cluster_order=cluster_order,
        color_lookup=color_lookup,
    )

    draw_regional_composition(
        ax=ax_region,
        composition=composition,
        cluster_order=cluster_order,
        cluster_counts=cluster_counts,
    )

    # ------------------------------------------------------------------
    # Dedicated regional legend
    #
    # It sits BETWEEN panels B and C but in reserved whitespace,
    # not inside either plotting area.
    # ------------------------------------------------------------------

    region_handles = [
        Patch(
            facecolor=REGION_COLORS[region],
            edgecolor="none",
            label=region,
        )
        for region in REGION_ORDER
    ]

    fig.legend(
        handles=region_handles,
        loc="upper center",
        bbox_to_anchor=(
            0.762,
            0.475,
        ),
        ncol=3,
        frameon=False,
        columnspacing=1.3,
        handlelength=1.2,
        fontsize=7.9,
    )

    # ------------------------------------------------------------------
    # Figure note
    # ------------------------------------------------------------------

    fig.text(
        0.055,
        0.065,
        (
            "Panel B shows the standardized centroid coordinates of the "
            "five-regime solution; zero denotes the standardized overall "
            "reference. Panel C shows the share of cities in each regime "
            "across UN M49 European subregions."
        ),
        ha="left",
        va="bottom",
        fontsize=8.1,
        color="0.35",
    )

    # ------------------------------------------------------------------
    # Save figure
    #
    # Do NOT use bbox_inches='tight' here. The complete canvas was
    # deliberately constructed with dedicated whitespace.
    # ------------------------------------------------------------------

    fig.savefig(
        PNG_FILE,
        dpi=DPI,
        facecolor="white",
    )

    fig.savefig(
        PDF_FILE,
        facecolor="white",
    )

    plt.close(
        fig
    )

    # ------------------------------------------------------------------
    # Preserve publication source tables
    # ------------------------------------------------------------------

    shutil.copy2(
        CENTROIDS_FILE,
        PUB_CENTROIDS_FILE,
    )

    shutil.copy2(
        CITIES_FILE,
        PUB_CITIES_FILE,
    )

    shutil.copy2(
        PROFILES_FILE,
        PUB_PROFILES_FILE,
    )

    shutil.copy2(
        REPRESENTATIVES_FILE,
        PUB_REPRESENTATIVES_FILE,
    )

    composition.to_parquet(
        REGIONAL_COMPOSITION_FILE,
        index=False,
    )

    # ------------------------------------------------------------------
    # Caption
    # ------------------------------------------------------------------

    caption = build_caption(
        cluster_order=cluster_order,
        cluster_counts=cluster_counts,
    )

    CAPTION_FILE.write_text(
        caption,
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    qa = build_qa(
        centroids=centroids,
        cities=cities,
        profiles=profiles,
        representatives=representatives,
        composition=composition,
        city_schema=city_schema,
        centroid_cluster_col=centroid_cluster_col,
        cluster_order=cluster_order,
        cluster_counts=cluster_counts,
    )

    qa["caption"] = caption

    qa["layout_revision"] = {
        "panel_b_xaxis_label_removed": True,
        "panel_b_tick_rotation_degrees": 30,
        "cluster_legend_outside_axes": True,
        "regional_legend_outside_axes": True,
        "panel_b_panel_c_separated": True,
        "manual_axes_layout": True,
        "tight_bbox_disabled": True,
    }

    QA_FILE.write_text(
        json.dumps(
            qa,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Final report
    # ------------------------------------------------------------------

    print()

    banner(
        "STEP 51F COMPLETE"
    )

    print("\nOutputs:")

    print(f"PNG           : {PNG_FILE}")
    print(f"PDF           : {PDF_FILE}")
    print(f"CENTROIDS     : {PUB_CENTROIDS_FILE}")
    print(f"CITIES        : {PUB_CITIES_FILE}")
    print(f"PROFILES      : {PUB_PROFILES_FILE}")
    print(f"REPRESENTATIVE: {PUB_REPRESENTATIVES_FILE}")
    print(f"REGIONAL      : {REGIONAL_COMPOSITION_FILE}")
    print(f"CAPTION       : {CAPTION_FILE}")
    print(f"QA            : {QA_FILE}")

    print("\nScientific safeguards:")

    print(
        "  [PASS] Existing city-cluster assignments preserved."
    )

    print(
        "  [PASS] Existing standardized centroid coordinates used directly."
    )

    print(
        "  [PASS] No standardization performed."
    )

    print(
        "  [PASS] No clustering rerun."
    )

    print(
        "  [PASS] No city reassigned."
    )

    print(
        "  [PASS] No temporal trend refitted."
    )

    print(
        "  [PASS] No inferential statistics recalculated."
    )

    print(
        "  [PASS] Panel C uses descriptive aggregation only."
    )

    print("\nPublication-layout safeguards:")

    print(
        "  [PASS] Panel B and Panel C occupy separate vertical zones."
    )

    print(
        "  [PASS] Cluster legend has dedicated figure space."
    )

    print(
        "  [PASS] Regional legend has dedicated figure space."
    )

    print(
        "  [PASS] Panel B x-axis labels shortened for display only."
    )

    print(
        "  [PASS] Panel B redundant x-axis title removed."
    )

    print(
        "  [PASS] Bottom note has dedicated figure space."
    )

    print(
        "  [PASS] Workflow terminology absent from visible figure."
    )

    print(
        "\nREADY FOR VISUAL INSPECTION OF PUBLICATION FIGURE 6"
    )


if __name__ == "__main__":
    main()