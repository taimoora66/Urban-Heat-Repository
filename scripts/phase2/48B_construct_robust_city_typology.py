from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
)
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
)


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 48B
#
# CONTROLLED CONSTRUCTION OF ROBUST CITY HEAT TYPOLOGY
#
# STEP 48A RESULT:
#
#   Moderate clustering support
#
#   Hopkins       ~0.88
#   Best silhouette       K=5
#   Best DB                K=5
#   Best CH                K=6
#   Best stability         K=6
#
# PURPOSE:
#
#   Resolve the K=5 versus K=6 ambiguity using multiple
#   representations and clustering algorithms before
#   freezing a substantive city typology.
#
# IMPORTANT:
#
#   This script distinguishes:
#
#     CLUSTER ID
#       purely statistical cluster membership
#
#     TYPOLOGY LABEL
#       substantive interpretation
#
#   No scientific labels are invented automatically.
#
#   Step 48B first freezes the statistically defensible
#   cluster solution. Interpretation comes afterward.
# ============================================================


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[2]
)

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

FEATURE_FILE = (
    PHASE2_ROOT
    / "analysis"
    / "typology"
    / "phase2_typology_city_features.parquet"
)

STRUCTURE_SUMMARY_FILE = (
    PHASE2_ROOT
    / "validation"
    / "phase2_typology_structure_summary.json"
)

ANALYSIS_DIR = (
    PHASE2_ROOT
    / "analysis"
    / "typology"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


ROBUSTNESS_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_k5_k6_robustness.parquet"
)

ALGORITHM_AGREEMENT_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_algorithm_agreement.parquet"
)

CLUSTER_ASSIGNMENT_FILE = (
    ANALYSIS_DIR
    / "phase2_city_typology_clusters.parquet"
)

CLUSTER_PROFILE_FILE = (
    ANALYSIS_DIR
    / "phase2_city_typology_cluster_profiles.parquet"
)

CLUSTER_REGION_FILE = (
    ANALYSIS_DIR
    / "phase2_city_typology_cluster_regions.parquet"
)

CLUSTER_COUNTRY_FILE = (
    ANALYSIS_DIR
    / "phase2_city_typology_cluster_countries.parquet"
)

CENTROID_FILE = (
    ANALYSIS_DIR
    / "phase2_city_typology_standardized_centroids.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_typology_construction_qa.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_typology_construction_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_typology_construction_log.json"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100

CANDIDATE_K = [
    5,
    6,
]

RANDOM_SEED = 20260821

SEED_REPEATS = 100

SUBSAMPLE_REPEATS = 100

SUBSAMPLE_FRACTION = 0.80

PCA_VARIANCE_TARGET = 0.90


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 100
    )

    print(text)

    print(
        "=" * 100
    )


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def write_json_atomic(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix
        +
        ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            default=str,
        )

    temporary.replace(
        path
    )


# ============================================================
# LOAD STEP 48A FEATURE DEFINITION
# ============================================================

def load_step48a_summary():

    if not STRUCTURE_SUMMARY_FILE.exists():

        raise FileNotFoundError(
            STRUCTURE_SUMMARY_FILE
        )


    with STRUCTURE_SUMMARY_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        summary = json.load(
            file
        )


    retained = summary.get(
        "retained_features",
        []
    )


    if len(
        retained
    ) < 3:

        raise RuntimeError(
            "Step 48A summary does not contain "
            "a valid retained-feature set."
        )


    assessment = summary.get(
        "structure_assessment"
    )


    if assessment not in {

        "moderate_clustering_support",
        "strong_clustering_support",

    }:

        raise RuntimeError(
            "Step 48A did not support progression "
            "to typology construction."
        )


    return (
        summary,
        retained,
    )


# ============================================================
# LOAD FEATURES
# ============================================================

def load_features(
    retained,
):

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            FEATURE_FILE
        )


    df = pd.read_parquet(
        FEATURE_FILE
    )


    if "city_id" not in df.columns:

        raise RuntimeError(
            "Feature table missing city_id."
        )


    df = df.copy()


    df[
        "city_id"
    ] = (
        df[
            "city_id"
        ]
        .astype(str)
    )


    if len(
        df
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Feature rows {len(df)} != "
            f"{EXPECTED_CITIES}"
        )


    if (
        df[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "Feature table does not contain "
            "1,100 unique cities."
        )


    missing_columns = [

        column
        for column in retained
        if column not in df.columns

    ]


    if missing_columns:

        raise RuntimeError(
            "Retained Step-48A features missing: "
            f"{missing_columns}"
        )


    if (
        df[
            retained
        ]
        .isna()
        .any()
        .any()
    ):

        raise RuntimeError(
            "Typology feature table contains "
            "missing retained features."
        )


    return df


# ============================================================
# REPRESENTATIONS
# ============================================================

def build_representations(
    features,
    retained,
):

    raw = (
        features[
            retained
        ]
        .to_numpy(
            dtype=float
        )
    )


    scaler = StandardScaler()


    X_standardized = (
        scaler.fit_transform(
            raw
        )
    )


    pca = PCA()


    full_pca = (
        pca.fit_transform(
            X_standardized
        )
    )


    cumulative = np.cumsum(
        pca.explained_variance_ratio_
    )


    n_pcs = int(
        np.searchsorted(
            cumulative,
            PCA_VARIANCE_TARGET,
        )
        +
        1
    )


    X_pca = (
        full_pca[
            :,
            :n_pcs
        ]
    )


    return {

        "standardized":
            X_standardized,

        "pca90":
            X_pca,

    }, scaler, pca, n_pcs


# ============================================================
# BASIC MODEL DIAGNOSTICS
# ============================================================

def model_diagnostics(
    X,
    labels,
):

    counts = np.bincount(
        labels
    )


    return {

        "silhouette":
            float(
                silhouette_score(
                    X,
                    labels,
                )
            ),

        "calinski_harabasz":
            float(
                calinski_harabasz_score(
                    X,
                    labels,
                )
            ),

        "davies_bouldin":
            float(
                davies_bouldin_score(
                    X,
                    labels,
                )
            ),

        "minimum_cluster_size":
            int(
                counts.min()
            ),

        "maximum_cluster_size":
            int(
                counts.max()
            ),

        "minimum_cluster_percent":
            float(
                counts.min()
                /
                len(
                    X
                )
                *
                100.0
            ),

    }


# ============================================================
# RANDOM-SEED STABILITY
# ============================================================

def seed_stability(
    X,
    k,
):

    reference = KMeans(

        n_clusters=k,

        n_init=100,

        random_state=RANDOM_SEED,

    )


    reference_labels = (
        reference.fit_predict(
            X
        )
    )


    ari_values = []


    for repetition in range(
        SEED_REPEATS
    ):

        model = KMeans(

            n_clusters=k,

            n_init=20,

            random_state=(
                RANDOM_SEED
                +
                repetition
                +
                k * 1000
            ),

        )


        labels = model.fit_predict(
            X
        )


        ari_values.append(

            adjusted_rand_score(
                reference_labels,
                labels,
            )

        )


    ari_values = np.asarray(
        ari_values,
        dtype=float,
    )


    return {

        "seed_mean_ari":
            float(
                ari_values.mean()
            ),

        "seed_median_ari":
            float(
                np.median(
                    ari_values
                )
            ),

        "seed_p10_ari":
            float(
                np.quantile(
                    ari_values,
                    0.10,
                )
            ),

        "seed_minimum_ari":
            float(
                ari_values.min()
            ),

    }


# ============================================================
# SUBSAMPLE STABILITY
# ============================================================

def subsample_stability(
    X,
    k,
):

    rng = np.random.default_rng(
        RANDOM_SEED
        +
        k
    )


    n = len(
        X
    )


    sample_size = int(
        round(
            n
            *
            SUBSAMPLE_FRACTION
        )
    )


    reference = KMeans(

        n_clusters=k,

        n_init=100,

        random_state=RANDOM_SEED,

    )


    reference_labels = (
        reference.fit_predict(
            X
        )
    )


    aris = []


    for repetition in range(
        SUBSAMPLE_REPEATS
    ):

        indices = rng.choice(

            n,

            size=sample_size,

            replace=False,

        )


        sample_model = KMeans(

            n_clusters=k,

            n_init=30,

            random_state=(
                RANDOM_SEED
                +
                10000
                +
                k * 1000
                +
                repetition
            ),

        )


        labels = sample_model.fit_predict(
            X[
                indices
            ]
        )


        reference_subset = (
            reference_labels[
                indices
            ]
        )


        aris.append(

            adjusted_rand_score(
                reference_subset,
                labels,
            )

        )


    aris = np.asarray(
        aris,
        dtype=float,
    )


    return {

        "subsample_mean_ari":
            float(
                aris.mean()
            ),

        "subsample_median_ari":
            float(
                np.median(
                    aris
                )
            ),

        "subsample_p10_ari":
            float(
                np.quantile(
                    aris,
                    0.10,
                )
            ),

        "subsample_minimum_ari":
            float(
                aris.min()
            ),

    }


# ============================================================
# CROSS-ALGORITHM AGREEMENT
# ============================================================

def algorithm_agreement(
    X,
    k,
):

    kmeans = KMeans(

        n_clusters=k,

        n_init=100,

        random_state=RANDOM_SEED,

    )


    labels_kmeans = (
        kmeans.fit_predict(
            X
        )
    )


    ward = AgglomerativeClustering(

        n_clusters=k,

        linkage="ward",

    )


    labels_ward = (
        ward.fit_predict(
            X
        )
    )


    gmm = GaussianMixture(

        n_components=k,

        covariance_type="full",

        n_init=20,

        random_state=RANDOM_SEED,

    )


    labels_gmm = (
        gmm.fit_predict(
            X
        )
    )


    return {

        "kmeans_vs_ward_ari":
            float(
                adjusted_rand_score(
                    labels_kmeans,
                    labels_ward,
                )
            ),

        "kmeans_vs_gmm_ari":
            float(
                adjusted_rand_score(
                    labels_kmeans,
                    labels_gmm,
                )
            ),

        "ward_vs_gmm_ari":
            float(
                adjusted_rand_score(
                    labels_ward,
                    labels_gmm,
                )
            ),

        "gmm_bic":
            float(
                gmm.bic(
                    X
                )
            ),

        "gmm_aic":
            float(
                gmm.aic(
                    X
                )
            ),

    }


# ============================================================
# ROBUSTNESS TOURNAMENT
# ============================================================

def robustness_tournament(
    representations,
):

    records = []


    algorithm_records = []


    for representation_name, X in (
        representations.items()
    ):

        banner(
            f"REPRESENTATION — "
            f"{representation_name.upper()}"
        )


        for k in CANDIDATE_K:

            print(
                "TESTING K =",
                k
            )


            model = KMeans(

                n_clusters=k,

                n_init=100,

                random_state=RANDOM_SEED,

            )


            labels = model.fit_predict(
                X
            )


            basic = model_diagnostics(
                X,
                labels,
            )


            seed = seed_stability(
                X,
                k,
            )


            subsample = subsample_stability(
                X,
                k,
            )


            algorithm = algorithm_agreement(
                X,
                k,
            )


            records.append(
                {

                    "representation":
                        representation_name,

                    "k":
                        int(
                            k
                        ),

                    **basic,

                    **seed,

                    **subsample,

                }
            )


            algorithm_records.append(
                {

                    "representation":
                        representation_name,

                    "k":
                        int(
                            k
                        ),

                    **algorithm,

                }
            )


    return (
        pd.DataFrame(
            records
        ),
        pd.DataFrame(
            algorithm_records
        ),
    )


# ============================================================
# CONSERVATIVE K DECISION
# ============================================================

def choose_k(
    robustness,
    agreement,
):

    combined = robustness.merge(

        agreement,

        on=[
            "representation",
            "k",
        ],

        how="left",

        validate="one_to_one",

    )


    # --------------------------------------------------------
    # Convert diagnostics to comparable ranks.
    #
    # Higher better:
    #   silhouette
    #   CH
    #   seed ARI
    #   subsample ARI
    #   cross-algorithm ARI
    #
    # Lower better:
    #   DB
    #   GMM BIC
    #
    # This score is only a transparent decision aid.
    # It is not treated as a statistical test.
    # --------------------------------------------------------

    higher_better = [

        "silhouette",
        "calinski_harabasz",
        "seed_mean_ari",
        "subsample_mean_ari",
        "kmeans_vs_ward_ari",
        "kmeans_vs_gmm_ari",

    ]


    lower_better = [

        "davies_bouldin",
        "gmm_bic",

    ]


    for column in higher_better:

        combined[
            f"rank_{column}"
        ] = (
            combined[
                column
            ]
            .rank(
                ascending=False,
                method="average",
            )
        )


    for column in lower_better:

        combined[
            f"rank_{column}"
        ] = (
            combined[
                column
            ]
            .rank(
                ascending=True,
                method="average",
            )
        )


    rank_columns = [

        column
        for column in combined.columns
        if column.startswith(
            "rank_"
        )

    ]


    combined[
        "diagnostic_rank_score"
    ] = (
        combined[
            rank_columns
        ]
        .mean(
            axis=1
        )
    )


    by_k = (
        combined
        .groupby(
            "k",
            as_index=False,
        )
        .agg(

            mean_diagnostic_rank_score=(
                "diagnostic_rank_score",
                "mean",
            ),

            mean_silhouette=(
                "silhouette",
                "mean",
            ),

            mean_subsample_ari=(
                "subsample_mean_ari",
                "mean",
            ),

            minimum_subsample_p10_ari=(
                "subsample_p10_ari",
                "min",
            ),

            mean_kmeans_ward_ari=(
                "kmeans_vs_ward_ari",
                "mean",
            ),

            mean_kmeans_gmm_ari=(
                "kmeans_vs_gmm_ari",
                "mean",
            ),

            minimum_cluster_percent=(
                "minimum_cluster_percent",
                "min",
            ),

        )
    )


    selected_k = int(

        by_k.loc[

            by_k[
                "mean_diagnostic_rank_score"
            ].idxmin(),

            "k",

        ]

    )


    return (
        selected_k,
        combined,
        by_k,
    )


# ============================================================
# FINAL K-MEANS
# ============================================================

def fit_final_typology(
    X,
    k,
):

    model = KMeans(

        n_clusters=k,

        n_init=200,

        random_state=RANDOM_SEED,

    )


    labels = model.fit_predict(
        X
    )


    distances = model.transform(
        X
    )


    minimum_distance = distances[
        np.arange(
            len(
                X
            )
        ),
        labels,
    ]


    sorted_distance = np.sort(
        distances,
        axis=1,
    )


    nearest_margin = (
        sorted_distance[
            :,
            1
        ]
        -
        sorted_distance[
            :,
            0
        ]
    )


    return (
        model,
        labels,
        minimum_distance,
        nearest_margin,
    )


# ============================================================
# STABLE HUMAN-READABLE CLUSTER NUMBERING
# ============================================================

def stable_cluster_numbers(
    features,
    labels,
):

    temporary = features[
        [
            "city_id",
            "utci_trend",
            "t2m_trend",
            "night_trend",
        ]
    ].copy()


    temporary[
        "raw_cluster"
    ] = labels


    profile = (
        temporary
        .groupby(
            "raw_cluster",
            as_index=False,
        )
        .agg(

            mean_utci_trend=(
                "utci_trend",
                "mean",
            ),

            mean_t2m_trend=(
                "t2m_trend",
                "mean",
            ),

            mean_night_trend=(
                "night_trend",
                "mean",
            ),

        )
    )


    profile[
        "mean_three_metric_trend"
    ] = (
        profile[
            [
                "mean_utci_trend",
                "mean_t2m_trend",
                "mean_night_trend",
            ]
        ]
        .mean(
            axis=1
        )
    )


    # Cluster 1 = lowest mean three-metric trend,
    # then ascending.
    #
    # This creates deterministic numbering without
    # pretending the number itself is a scientific label.

    profile = profile.sort_values(
        [
            "mean_three_metric_trend",
            "raw_cluster",
        ]
    )


    mapping = {

        int(
            raw_cluster
        ):
            index + 1

        for index, raw_cluster in enumerate(
            profile[
                "raw_cluster"
            ]
        )

    }


    numbered = np.asarray(
        [
            mapping[
                int(
                    label
                )
            ]
            for label in labels
        ],
        dtype=int,
    )


    return (
        numbered,
        mapping,
    )


# ============================================================
# CLUSTER PROFILES
# ============================================================

def build_profiles(
    assignments,
    retained,
):

    records = []


    for cluster_id, group in assignments.groupby(
        "cluster_id",
        sort=True,
    ):

        record = {

            "cluster_id":
                int(
                    cluster_id
                ),

            "cities":
                int(
                    len(
                        group
                    )
                ),

            "cluster_percent":
                float(
                    len(
                        group
                    )
                    /
                    len(
                        assignments
                    )
                    *
                    100.0
                ),

        }


        for feature in retained:

            values = group[
                feature
            ].astype(float)


            record[
                f"mean_{feature}"
            ] = float(
                values.mean()
            )


            record[
                f"median_{feature}"
            ] = float(
                values.median()
            )


        records.append(
            record
        )


    return pd.DataFrame(
        records
    )


# ============================================================
# GEOGRAPHICAL COMPOSITION
# ============================================================

def regional_composition(
    assignments,
):

    if (
        "un_m49_subregion"
        not in assignments.columns
    ):

        return pd.DataFrame()


    table = (
        assignments
        .groupby(
            [
                "cluster_id",
                "un_m49_subregion",
            ],
            as_index=False,
        )
        .size()
        .rename(
            columns={
                "size":
                    "cities"
            }
        )
    )


    totals = (
        table
        .groupby(
            "cluster_id"
        )[
            "cities"
        ]
        .transform(
            "sum"
        )
    )


    table[
        "within_cluster_percent"
    ] = (
        table[
            "cities"
        ]
        /
        totals
        *
        100.0
    )


    return table


def country_composition(
    assignments,
):

    if (
        "country"
        not in assignments.columns
    ):

        return pd.DataFrame()


    return (
        assignments
        .groupby(
            [
                "cluster_id",
                "country",
            ],
            as_index=False,
        )
        .size()
        .rename(
            columns={
                "size":
                    "cities"
            }
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 48B — ROBUST CITY TYPOLOGY CONSTRUCTION"
    )


    ANALYSIS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # STEP 48A STATE
    # ========================================================

    (
        step48a_summary,
        retained,
    ) = load_step48a_summary()


    print(
        "\nSTEP 48A ASSESSMENT:",
        step48a_summary[
            "structure_assessment"
        ]
    )


    print(
        "RETAINED FEATURES:",
        len(
            retained
        )
    )


    # ========================================================
    # LOAD
    # ========================================================

    features = load_features(
        retained
    )


    # ========================================================
    # REPRESENTATIONS
    # ========================================================

    (
        representations,
        scaler,
        pca,
        n_pcs,
    ) = build_representations(
        features,
        retained,
    )


    print(
        "PCA COMPONENTS FOR >=90%:",
        n_pcs
    )


    # ========================================================
    # ROBUSTNESS TOURNAMENT
    # ========================================================

    banner(
        "K=5 VERSUS K=6 ROBUSTNESS TOURNAMENT"
    )


    (
        robustness,
        agreement,
    ) = robustness_tournament(
        representations
    )


    robustness.to_parquet(
        ROBUSTNESS_FILE,
        index=False,
    )


    agreement.to_parquet(
        ALGORITHM_AGREEMENT_FILE,
        index=False,
    )


    (
        selected_k,
        combined,
        by_k,
    ) = choose_k(
        robustness,
        agreement,
    )


    banner(
        "ROBUSTNESS RESULTS"
    )


    print(
        combined[
            [
                "representation",
                "k",
                "silhouette",
                "davies_bouldin",
                "calinski_harabasz",
                "seed_mean_ari",
                "subsample_mean_ari",
                "subsample_p10_ari",
                "kmeans_vs_ward_ari",
                "kmeans_vs_gmm_ari",
                "gmm_bic",
                "minimum_cluster_percent",
                "diagnostic_rank_score",
            ]
        ]
        .to_string(
            index=False
        )
    )


    banner(
        "K-LEVEL DECISION SUMMARY"
    )


    print(
        by_k.to_string(
            index=False
        )
    )


    print(
        "\nSELECTED K:",
        selected_k
    )


    # ========================================================
    # FINAL REPRESENTATION
    # ========================================================
    #
    # Freeze on standardized original retained features.
    #
    # PCA is a robustness representation, not the primary
    # representation, because original standardized features
    # retain clearer substantive interpretability.
    # ========================================================

    X_final = (
        representations[
            "standardized"
        ]
    )


    (
        final_model,
        raw_labels,
        centroid_distance,
        assignment_margin,
    ) = fit_final_typology(
        X_final,
        selected_k,
    )


    (
        cluster_numbers,
        cluster_mapping,
    ) = stable_cluster_numbers(
        features,
        raw_labels,
    )


    # ========================================================
    # ASSIGNMENT TABLE
    # ========================================================

    identity_columns = [

        column
        for column in [

            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "scope_latitude",
            "scope_longitude",

        ]
        if column in features.columns

    ]


    assignments = (
        features[
            identity_columns
            +
            retained
        ]
        .copy()
    )


    assignments[
        "cluster_id"
    ] = cluster_numbers


    assignments[
        "raw_kmeans_cluster"
    ] = raw_labels


    assignments[
        "distance_to_centroid"
    ] = centroid_distance


    assignments[
        "assignment_margin"
    ] = assignment_margin


    # Lower margin = more ambiguous assignment.

    assignments[
        "assignment_margin_percentile"
    ] = (
        assignments[
            "assignment_margin"
        ]
        .rank(
            pct=True,
            method="average",
        )
        *
        100.0
    )


    assignments[
        "low_assignment_confidence"
    ] = (
        assignments[
            "assignment_margin_percentile"
        ]
        <=
        10.0
    )


    assignments.to_parquet(
        CLUSTER_ASSIGNMENT_FILE,
        index=False,
    )


    # ========================================================
    # CLUSTER PROFILES
    # ========================================================

    profiles = build_profiles(
        assignments,
        retained,
    )


    profiles.to_parquet(
        CLUSTER_PROFILE_FILE,
        index=False,
    )


    # ========================================================
    # STANDARDIZED CENTROIDS
    # ========================================================

    centroid_records = []


    for raw_cluster in range(
        selected_k
    ):

        stable_id = (
            cluster_mapping[
                raw_cluster
            ]
        )


        record = {

            "cluster_id":
                int(
                    stable_id
                ),

            "raw_kmeans_cluster":
                int(
                    raw_cluster
                ),

        }


        for feature_index, feature in enumerate(
            retained
        ):

            record[
                f"z_{feature}"
            ] = float(
                final_model.cluster_centers_[
                    raw_cluster,
                    feature_index,
                ]
            )


        centroid_records.append(
            record
        )


    centroids = (
        pd.DataFrame(
            centroid_records
        )
        .sort_values(
            "cluster_id"
        )
    )


    centroids.to_parquet(
        CENTROID_FILE,
        index=False,
    )


    # ========================================================
    # REGION / COUNTRY COMPOSITION
    # ========================================================

    regions = regional_composition(
        assignments
    )


    if not regions.empty:

        regions.to_parquet(
            CLUSTER_REGION_FILE,
            index=False,
        )


    countries = country_composition(
        assignments
    )


    if not countries.empty:

        countries.to_parquet(
            CLUSTER_COUNTRY_FILE,
            index=False,
        )


    # ========================================================
    # FINAL DIAGNOSTICS
    # ========================================================

    final_diagnostics = model_diagnostics(
        X_final,
        raw_labels,
    )


    cluster_counts = (
        assignments[
            "cluster_id"
        ]
        .value_counts()
        .sort_index()
    )


    ambiguous_count = int(
        assignments[
            "low_assignment_confidence"
        ]
        .sum()
    )


    # ========================================================
    # QA
    # ========================================================

    qa = pd.DataFrame(
        [

            {
                "check":
                    "city_assignments",

                "observed":
                    int(
                        len(
                            assignments
                        )
                    ),

                "expected":
                    EXPECTED_CITIES,

                "pass":
                    bool(
                        len(
                            assignments
                        )
                        ==
                        EXPECTED_CITIES
                    ),
            },

            {
                "check":
                    "unique_cities",

                "observed":
                    int(
                        assignments[
                            "city_id"
                        ].nunique()
                    ),

                "expected":
                    EXPECTED_CITIES,

                "pass":
                    bool(
                        assignments[
                            "city_id"
                        ].nunique()
                        ==
                        EXPECTED_CITIES
                    ),
            },

            {
                "check":
                    "cluster_count",

                "observed":
                    int(
                        assignments[
                            "cluster_id"
                        ].nunique()
                    ),

                "expected":
                    int(
                        selected_k
                    ),

                "pass":
                    bool(
                        assignments[
                            "cluster_id"
                        ].nunique()
                        ==
                        selected_k
                    ),
            },

            {
                "check":
                    "missing_cluster_assignments",

                "observed":
                    int(
                        assignments[
                            "cluster_id"
                        ]
                        .isna()
                        .sum()
                    ),

                "expected":
                    0,

                "pass":
                    bool(
                        not assignments[
                            "cluster_id"
                        ]
                        .isna()
                        .any()
                    ),
            },

            {
                "check":
                    "minimum_cluster_size",

                "observed":
                    int(
                        cluster_counts.min()
                    ),

                "expected":
                    30,

                "pass":
                    bool(
                        cluster_counts.min()
                        >=
                        30
                    ),
            },

        ]
    )


    qa[
        "observed"
    ] = pd.to_numeric(
        qa[
            "observed"
        ],
        errors="raise",
    ).astype(
        "int64"
    )


    qa[
        "expected"
    ] = pd.to_numeric(
        qa[
            "expected"
        ],
        errors="raise",
    ).astype(
        "int64"
    )


    qa[
        "pass"
    ] = (
        qa[
            "pass"
        ]
        .astype(bool)
    )


    qa.to_parquet(
        QA_FILE,
        index=False,
    )


    overall_pass = bool(
        qa[
            "pass"
        ].all()
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {

        "created_utc":
            utc_now(),

        "study":
            "ORBIDENSE Phase 2",

        "step":
            "48B",

        "step48a_assessment":
            step48a_summary[
                "structure_assessment"
            ],

        "candidate_k":
            CANDIDATE_K,

        "representations_tested":
            list(
                representations.keys()
            ),

        "algorithms_tested":
            [
                "KMeans",
                "Ward hierarchical",
                "Gaussian mixture",
            ],

        "seed_repeats":
            SEED_REPEATS,

        "subsample_repeats":
            SUBSAMPLE_REPEATS,

        "subsample_fraction":
            SUBSAMPLE_FRACTION,

        "selected_k":
            selected_k,

        "final_representation":
            "standardized retained original features",

        "retained_features":
            retained,

        "pca90_components":
            n_pcs,

        "final_silhouette":
            final_diagnostics[
                "silhouette"
            ],

        "final_calinski_harabasz":
            final_diagnostics[
                "calinski_harabasz"
            ],

        "final_davies_bouldin":
            final_diagnostics[
                "davies_bouldin"
            ],

        "cluster_sizes":
            {
                str(
                    int(
                        cluster
                    )
                ):
                    int(
                        count
                    )

                for cluster, count
                in cluster_counts.items()
            },

        "low_assignment_confidence_cities":
            ambiguous_count,

        "low_assignment_confidence_percent":
            float(
                ambiguous_count
                /
                EXPECTED_CITIES
                *
                100.0
            ),

        "cluster_numbering_rule":
            (
                "ascending cluster mean of "
                "UTCI/T2M/night trend; "
                "numbers are identifiers, not labels"
            ),

        "substantive_labels_frozen":
            False,

        "overall_pass":
            overall_pass,

    }


    write_json_atomic(
        SUMMARY_JSON,
        summary,
    )


    write_json_atomic(
        RUN_LOG,
        {

            "finished_utc":
                utc_now(),

            "selected_k":
                selected_k,

            "cities":
                EXPECTED_CITIES,

            "overall_pass":
                overall_pass,

        }
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "FINAL TYPOLOGY SOLUTION"
    )


    print(
        "SELECTED K:",
        selected_k
    )


    print(
        "FINAL SILHOUETTE:",
        round(
            final_diagnostics[
                "silhouette"
            ],
            4,
        )
    )


    print(
        "FINAL DAVIES-BOULDIN:",
        round(
            final_diagnostics[
                "davies_bouldin"
            ],
            4,
        )
    )


    print(
        "FINAL CALINSKI-HARABASZ:",
        round(
            final_diagnostics[
                "calinski_harabasz"
            ],
            2,
        )
    )


    print(
        "\nCLUSTER SIZES"
    )

    print(
        "-" * 100
    )


    print(
        cluster_counts.to_string()
    )


    print(
        "\nLOW-CONFIDENCE ASSIGNMENTS:",
        ambiguous_count,
        "/",
        EXPECTED_CITIES,
    )


    banner(
        "CLUSTER PROFILES — RAW FEATURE MEANS"
    )


    profile_columns = [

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


    profile_columns = [

        column
        for column in profile_columns
        if column in profiles.columns

    ]


    print(
        profiles[
            profile_columns
        ]
        .to_string(
            index=False
        )
    )


    banner(
        "STANDARDIZED CENTROIDS"
    )


    print(
        centroids.to_string(
            index=False
        )
    )


    if not regions.empty:

        banner(
            "REGIONAL COMPOSITION"
        )


        print(
            regions.to_string(
                index=False
            )
        )


    print(
        "\nASSIGNMENT OUTPUT:"
    )

    print(
        CLUSTER_ASSIGNMENT_FILE
    )


    print(
        "\nPROFILE OUTPUT:"
    )

    print(
        CLUSTER_PROFILE_FILE
    )


    print(
        "\nCENTROID OUTPUT:"
    )

    print(
        CENTROID_FILE
    )


    print(
        "\nROBUSTNESS OUTPUT:"
    )

    print(
        ROBUSTNESS_FILE
    )


    print(
        "\nALGORITHM AGREEMENT:"
    )

    print(
        ALGORITHM_AGREEMENT_FILE
    )


    print(
        "\nQA:"
    )

    print(
        QA_FILE
    )


    print(
        "\nSUMMARY:"
    )

    print(
        SUMMARY_JSON
    )


    if overall_pass:

        banner(
            "STEP 48B — PASS"
        )


        print(
            "ROBUST STATISTICAL TYPOLOGY "
            "CONSTRUCTION COMPLETE."
        )


        print(
            "CLUSTER IDS ARE NOW FROZEN."
        )


        print(
            "SUBSTANTIVE TYPOLOGY LABELS "
            "ARE NOT YET FROZEN."
        )


    else:

        banner(
            "STEP 48B — FAIL"
        )


        print(
            qa.to_string(
                index=False
            )
        )


        raise RuntimeError(
            "Step 48B typology construction "
            "failed QA."
        )


if __name__ == "__main__":

    main()