from pathlib import Path
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
)
from sklearn.neighbors import NearestNeighbors


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 48A
#
# DIAGNOSE CITY-TYPOLOGY STRUCTURE
#
# PURPOSE
# ------------------------------------------------------------
# Test whether the 1,100 European cities genuinely contain
# reproducible multivariate group structure before creating
# any city typology.
#
# This step does NOT freeze or interpret final clusters.
#
# INPUTS
# ------------------------------------------------------------
# Step 44:
#   city-specific heat trends
#
# Step 45:
#   disagreement persistence
#
# Step 46:
#   rank mobility
#
# DIAGNOSTICS
# ------------------------------------------------------------
# 1. Build one city-level multivariate feature table
# 2. Remove highly redundant variables
# 3. Standardize retained variables
# 4. Hopkins clustering-tendency analysis
# 5. PCA dimensionality diagnostics
# 6. K-means diagnostics for K = 2..8
# 7. Repeated subsample cluster-stability analysis
#
# IMPORTANT
# ------------------------------------------------------------
# Clusters will only be constructed in Step 48B if the
# empirical structure supports doing so.
#
# No typology should be forced merely for visualization.
# ============================================================


# ============================================================
# PROJECT PATHS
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


# ============================================================
# INPUT FILES
# ============================================================

TREND_FILE = (
    PHASE2_ROOT
    / "analysis"
    / "trends"
    / "phase2_city_metric_trends_1991_2025.parquet"
)

PERSISTENCE_FILE = (
    PHASE2_ROOT
    / "analysis"
    / "divergence"
    / "phase2_city_disagreement_persistence.parquet"
)

MOBILITY_FILE = (
    PHASE2_ROOT
    / "analysis"
    / "rank_mobility"
    / "phase2_city_crossmetric_rank_mobility.parquet"
)

CITY_METRIC_MOBILITY_FILE = (
    PHASE2_ROOT
    / "analysis"
    / "rank_mobility"
    / "phase2_city_metric_rank_mobility.parquet"
)


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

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


# ============================================================
# OUTPUT FILES
# ============================================================

FEATURE_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_city_features.parquet"
)

CORRELATION_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_feature_correlations.parquet"
)

PCA_LOADINGS_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_pca_loadings.parquet"
)

PCA_SCORES_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_pca_scores.parquet"
)

PCA_VARIANCE_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_pca_variance.parquet"
)

CLUSTER_DIAGNOSTICS_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_cluster_diagnostics.parquet"
)

STABILITY_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_cluster_stability.parquet"
)

HOPKINS_FILE = (
    ANALYSIS_DIR
    / "phase2_typology_hopkins_repetitions.parquet"
)

QA_FILE = (
    VALIDATION_DIR
    / "phase2_typology_structure_qa.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_typology_structure_summary.json"
)

RUN_LOG = (
    METADATA_DIR
    / "phase2_typology_structure_log.json"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100

K_VALUES = list(
    range(
        2,
        9,
    )
)

RANDOM_SEED = 20260821

CORRELATION_THRESHOLD = 0.90

HOPKINS_REPEATS = 50

STABILITY_REPEATS = 50

STABILITY_SAMPLE_FRACTION = 0.80


# ============================================================
# DISPLAY HELPERS
# ============================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 100
    )

    print(
        text
    )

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
# INPUT EXISTENCE
# ============================================================

def validate_input_files():

    required_files = [

        TREND_FILE,
        PERSISTENCE_FILE,
        MOBILITY_FILE,
        CITY_METRIC_MOBILITY_FILE,

    ]

    missing = [

        path
        for path in required_files
        if not path.exists()

    ]

    if missing:

        raise FileNotFoundError(
            "Missing Step-48A input files:\n"
            +
            "\n".join(
                str(
                    path
                )
                for path in missing
            )
        )


# ============================================================
# TREND FEATURES
# ============================================================

def load_trend_features():

    df = pd.read_parquet(
        TREND_FILE
    )


    required = {

        "city_id",
        "dimension",
        "slope_c_per_decade",

    }


    missing = (
        required
        -
        set(
            df.columns
        )
    )


    if missing:

        raise RuntimeError(
            "Trend file missing columns: "
            f"{sorted(missing)}"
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


    if (
        df
        .duplicated(
            [
                "city_id",
                "dimension",
            ]
        )
        .any()
    ):

        raise RuntimeError(
            "Trend file contains duplicate "
            "city × dimension rows."
        )


    trend = (
        df[
            [
                "city_id",
                "dimension",
                "slope_c_per_decade",
            ]
        ]
        .pivot(
            index="city_id",
            columns="dimension",
            values="slope_c_per_decade",
        )
        .reset_index()
    )


    trend.columns.name = None


    trend = trend.rename(
        columns={

            "UTCI":
                "utci_trend",

            "T2M":
                "t2m_trend",

            "NIGHT":
                "night_trend",

        }
    )


    required_dimensions = {

        "utci_trend",
        "t2m_trend",
        "night_trend",

    }


    if not required_dimensions.issubset(
        trend.columns
    ):

        raise RuntimeError(
            "Could not construct all three "
            "trend dimensions."
        )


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
        if column in df.columns

    ]


    identity = (
        df[
            identity_columns
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .copy()
    )


    if (
        identity[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "Trend identity table does not contain "
            "exactly 1,100 cities."
        )


    trend = identity.merge(
        trend,
        on="city_id",
        how="left",
        validate="one_to_one",
    )


    trend[
        "trend_crossmetric_range"
    ] = (
        trend[
            [
                "utci_trend",
                "t2m_trend",
                "night_trend",
            ]
        ]
        .max(
            axis=1
        )
        -
        trend[
            [
                "utci_trend",
                "t2m_trend",
                "night_trend",
            ]
        ]
        .min(
            axis=1
        )
    )


    return trend


# ============================================================
# DISAGREEMENT FEATURES
# ============================================================

def load_disagreement_features():

    df = pd.read_parquet(
        PERSISTENCE_FILE
    )


    if "city_id" not in df.columns:

        raise RuntimeError(
            "Persistence file missing city_id."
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


    candidate_columns = [

        "city_id",

        "high_disagreement_years",
        "high_disagreement_percent",
        "longest_high_disagreement_run",

        "mean_percentile_range",
        "median_percentile_range",
        "maximum_percentile_range",

    ]


    keep = [

        column
        for column in candidate_columns
        if column in df.columns

    ]


    result = (
        df[
            keep
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .copy()
    )


    if len(
        result
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            "Disagreement feature table does not "
            "contain exactly 1,100 cities."
        )


    return result


# ============================================================
# RANK FEATURES
# ============================================================

def load_rank_features():

    cross = pd.read_parquet(
        MOBILITY_FILE
    )


    metric = pd.read_parquet(
        CITY_METRIC_MOBILITY_FILE
    )


    cross = cross.copy()

    metric = metric.copy()


    cross[
        "city_id"
    ] = (
        cross[
            "city_id"
        ]
        .astype(str)
    )


    metric[
        "city_id"
    ] = (
        metric[
            "city_id"
        ]
        .astype(str)
    )


    required_metric_columns = {

        "city_id",
        "dimension",
        "mean_rank",
        "rank_sd",
        "rank_range",
        "top_decile_years",

    }


    missing = (
        required_metric_columns
        -
        set(
            metric.columns
        )
    )


    if missing:

        raise RuntimeError(
            "City-metric mobility file missing: "
            f"{sorted(missing)}"
        )


    if (
        metric
        .duplicated(
            [
                "city_id",
                "dimension",
            ]
        )
        .any()
    ):

        raise RuntimeError(
            "Duplicate city × dimension rows "
            "in city-metric mobility file."
        )


    measures = [

        "mean_rank",
        "rank_sd",
        "rank_range",
        "top_decile_years",

    ]


    pieces = []


    for measure in measures:

        pivot = (
            metric[
                [
                    "city_id",
                    "dimension",
                    measure,
                ]
            ]
            .pivot(
                index="city_id",
                columns="dimension",
                values=measure,
            )
            .reset_index()
        )


        pivot.columns = [

            (
                column
                if column == "city_id"
                else
                f"{str(column).lower()}_{measure}"
            )

            for column in pivot.columns

        ]


        pieces.append(
            pivot
        )


    cross_candidates = [

        "city_id",

        "endpoint_change_range_across_metrics",
        "rank_sd_range_across_metrics",
        "mean_rank_range_across_metrics",
        "top_decile_year_range_across_metrics",

    ]


    cross_keep = [

        column
        for column in cross_candidates
        if column in cross.columns

    ]


    result = (
        cross[
            cross_keep
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .copy()
    )


    for piece in pieces:

        result = result.merge(
            piece,
            on="city_id",
            how="left",
            validate="one_to_one",
        )


    if len(
        result
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            "Rank-feature table does not contain "
            "exactly 1,100 cities."
        )


    return result


# ============================================================
# FINAL FEATURE TABLE
# ============================================================

def build_features():

    trend = (
        load_trend_features()
    )


    disagreement = (
        load_disagreement_features()
    )


    rank = (
        load_rank_features()
    )


    features = (
        trend
        .merge(
            disagreement,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            rank,
            on="city_id",
            how="left",
            validate="one_to_one",
        )
    )


    if len(
        features
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Final feature rows "
            f"{len(features)} != "
            f"{EXPECTED_CITIES}"
        )


    if (
        features[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            "Final feature table does not "
            "contain 1,100 unique cities."
        )


    return features


# ============================================================
# CANDIDATE TYPOLOGY FEATURES
# ============================================================

def candidate_features():

    return [

        # --------------------------------------------
        # Absolute warming rates
        # --------------------------------------------

        "utci_trend",
        "t2m_trend",
        "night_trend",

        # --------------------------------------------
        # Cross-metric trend difference
        # --------------------------------------------

        "trend_crossmetric_range",

        # --------------------------------------------
        # Long-term metric disagreement
        # --------------------------------------------

        "high_disagreement_percent",
        "longest_high_disagreement_run",
        "mean_percentile_range",

        # --------------------------------------------
        # Long-term relative heat position
        # --------------------------------------------

        "utci_mean_rank",
        "t2m_mean_rank",
        "night_mean_rank",

        # --------------------------------------------
        # Interannual rank volatility
        # --------------------------------------------

        "utci_rank_sd",
        "t2m_rank_sd",
        "night_rank_sd",

        # --------------------------------------------
        # Cross-metric rank disagreement
        # --------------------------------------------

        "mean_rank_range_across_metrics",

        # --------------------------------------------
        # Top-decile persistence
        # --------------------------------------------

        "utci_top_decile_years",
        "t2m_top_decile_years",
        "night_top_decile_years",

    ]


# ============================================================
# CORRELATION REDUNDANCY SCREEN
# ============================================================

def remove_highly_correlated(
    df,
    columns,
):

    correlation_signed = (
        df[
            columns
        ]
        .corr(
            method="spearman"
        )
    )


    correlation_abs = (
        correlation_signed
        .abs()
    )


    upper = correlation_abs.where(
        np.triu(
            np.ones(
                correlation_abs.shape,
                dtype=bool,
            ),
            k=1,
        )
    )


    removed = []


    for column in upper.columns:

        if (
            upper[
                column
            ]
            >
            CORRELATION_THRESHOLD
        ).any():

            removed.append(
                column
            )


    retained = [

        column
        for column in columns
        if column not in removed

    ]


    return (
        retained,
        removed,
        correlation_signed,
    )


# ============================================================
# CORRELATION TABLE
# ============================================================

def build_correlation_table(
    correlation,
):

    rows = []


    columns = list(
        correlation.columns
    )


    for i, feature_1 in enumerate(
        columns
    ):

        for j, feature_2 in enumerate(
            columns
        ):

            if j <= i:

                continue


            value = float(
                correlation.loc[
                    feature_1,
                    feature_2,
                ]
            )


            rows.append(
                {

                    "feature_1":
                        feature_1,

                    "feature_2":
                        feature_2,

                    "spearman":
                        value,

                    "absolute_spearman":
                        abs(
                            value
                        ),

                    "above_redundancy_threshold":
                        (
                            abs(
                                value
                            )
                            >
                            CORRELATION_THRESHOLD
                        ),
                }
            )


    return pd.DataFrame(
        rows
    )


# ============================================================
# HOPKINS STATISTIC
# ============================================================

def hopkins_statistic(
    X,
    rng,
):

    X = np.asarray(
        X,
        dtype=float,
    )


    n_rows, n_features = (
        X.shape
    )


    sample_size = max(
        10,
        int(
            0.10
            *
            n_rows
        ),
    )


    selected_indices = rng.choice(
        n_rows,
        size=sample_size,
        replace=False,
    )


    observed_points = (
        X[
            selected_indices
        ]
    )


    minimum = X.min(
        axis=0
    )


    maximum = X.max(
        axis=0
    )


    random_points = rng.uniform(
        minimum,
        maximum,
        size=(
            sample_size,
            n_features,
        ),
    )


    nearest = NearestNeighbors(
        n_neighbors=2
    )


    nearest.fit(
        X
    )


    observed_distances, _ = (
        nearest.kneighbors(
            observed_points,
            n_neighbors=2,
        )
    )


    # Point itself = first neighbour.
    # Second neighbour = nearest distinct point.

    w = (
        observed_distances[
            :,
            1
        ]
    )


    random_distances, _ = (
        nearest.kneighbors(
            random_points,
            n_neighbors=1,
        )
    )


    u = (
        random_distances[
            :,
            0
        ]
    )


    denominator = (
        np.sum(
            u
        )
        +
        np.sum(
            w
        )
    )


    if denominator <= 0:

        return np.nan


    return float(
        np.sum(
            u
        )
        /
        denominator
    )


def repeated_hopkins(
    X,
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )


    records = []


    for repetition in range(
        1,
        HOPKINS_REPEATS + 1,
    ):

        value = hopkins_statistic(
            X,
            rng,
        )


        records.append(
            {

                "repetition":
                    repetition,

                "hopkins":
                    float(
                        value
                    ),

            }
        )


    return pd.DataFrame(
        records
    )


# ============================================================
# PCA
# ============================================================

def run_pca(
    X,
    feature_names,
    city_ids,
):

    pca = PCA()


    scores = pca.fit_transform(
        X
    )


    component_names = [

        f"PC{i + 1}"

        for i in range(
            len(
                feature_names
            )
        )

    ]


    loadings = pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=component_names,
    ).reset_index()


    loadings = loadings.rename(
        columns={
            "index":
                "feature"
        }
    )


    scores_df = pd.DataFrame(
        scores,
        columns=component_names,
    )


    scores_df.insert(
        0,
        "city_id",
        city_ids,
    )


    explained = (
        pca.explained_variance_ratio_
    )


    cumulative = np.cumsum(
        explained
    )


    variance = pd.DataFrame(
        {

            "component":
                component_names,

            "explained_variance_ratio":
                explained,

            "explained_variance_percent":
                explained
                *
                100.0,

            "cumulative_variance_ratio":
                cumulative,

            "cumulative_variance_percent":
                cumulative
                *
                100.0,

        }
    )


    return (
        pca,
        loadings,
        scores_df,
        variance,
    )


# ============================================================
# K-MEANS DIAGNOSTICS
# ============================================================

def cluster_diagnostics(
    X,
):

    records = []


    for k in K_VALUES:

        model = KMeans(
            n_clusters=k,
            n_init=50,
            random_state=RANDOM_SEED,
        )


        labels = model.fit_predict(
            X
        )


        counts = np.bincount(
            labels,
            minlength=k,
        )


        records.append(
            {

                "k":
                    int(
                        k
                    ),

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

                "inertia":
                    float(
                        model.inertia_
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

                "maximum_cluster_percent":
                    float(
                        counts.max()
                        /
                        len(
                            X
                        )
                        *
                        100.0
                    ),

            }
        )


    return pd.DataFrame(
        records
    )


# ============================================================
# SUBSAMPLE CLUSTER STABILITY
# ============================================================

def cluster_stability(
    X,
):

    rng = np.random.default_rng(
        RANDOM_SEED
    )


    n_rows = len(
        X
    )


    sample_size = int(
        round(
            STABILITY_SAMPLE_FRACTION
            *
            n_rows
        )
    )


    records = []


    for k in K_VALUES:

        reference_model = KMeans(
            n_clusters=k,
            n_init=50,
            random_state=RANDOM_SEED,
        )


        reference_labels = (
            reference_model.fit_predict(
                X
            )
        )


        ari_values = []


        for repetition in range(
            1,
            STABILITY_REPEATS + 1,
        ):

            indices = rng.choice(
                n_rows,
                size=sample_size,
                replace=False,
            )


            X_sample = (
                X[
                    indices
                ]
            )


            model = KMeans(
                n_clusters=k,
                n_init=25,
                random_state=(
                    RANDOM_SEED
                    +
                    1000
                    *
                    k
                    +
                    repetition
                ),
            )


            sample_labels = (
                model.fit_predict(
                    X_sample
                )
            )


            reference_subset = (
                reference_labels[
                    indices
                ]
            )


            ari = adjusted_rand_score(
                reference_subset,
                sample_labels,
            )


            ari_values.append(
                float(
                    ari
                )
            )


        ari_values = np.asarray(
            ari_values,
            dtype=float,
        )


        records.append(
            {

                "k":
                    int(
                        k
                    ),

                "repeats":
                    int(
                        STABILITY_REPEATS
                    ),

                "sample_fraction":
                    float(
                        STABILITY_SAMPLE_FRACTION
                    ),

                "sample_size":
                    int(
                        sample_size
                    ),

                "mean_ari":
                    float(
                        ari_values.mean()
                    ),

                "median_ari":
                    float(
                        np.median(
                            ari_values
                        )
                    ),

                "p10_ari":
                    float(
                        np.quantile(
                            ari_values,
                            0.10,
                        )
                    ),

                "p90_ari":
                    float(
                        np.quantile(
                            ari_values,
                            0.90,
                        )
                    ),

                "minimum_ari":
                    float(
                        ari_values.min()
                    ),

                "maximum_ari":
                    float(
                        ari_values.max()
                    ),

            }
        )


    return pd.DataFrame(
        records
    )


# ============================================================
# STRUCTURE ASSESSMENT
# ============================================================

def classify_structure(
    diagnostics,
    stability,
):

    max_silhouette = float(
        diagnostics[
            "silhouette"
        ].max()
    )


    max_mean_ari = float(
        stability[
            "mean_ari"
        ].max()
    )


    # --------------------------------------------------------
    # Conservative diagnostic categories.
    #
    # These are project decision rules,
    # not universal clustering standards.
    # --------------------------------------------------------

    if (
        max_silhouette
        >=
        0.35
        and
        max_mean_ari
        >=
        0.80
    ):

        assessment = (
            "strong_clustering_support"
        )

    elif (
        max_silhouette
        >=
        0.25
        and
        max_mean_ari
        >=
        0.65
    ):

        assessment = (
            "moderate_clustering_support"
        )

    else:

        assessment = (
            "weak_clustering_support"
        )


    return (
        assessment,
        max_silhouette,
        max_mean_ari,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 48A — TYPOLOGY STRUCTURE DIAGNOSTICS"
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
    # INPUT CHECK
    # ========================================================

    validate_input_files()


    # ========================================================
    # BUILD FEATURE TABLE
    # ========================================================

    banner(
        "BUILDING CITY-LEVEL TYPOLOGY FEATURES"
    )


    features = (
        build_features()
    )


    proposed = [

        column
        for column in candidate_features()
        if column in features.columns

    ]


    if len(
        proposed
    ) < 3:

        raise RuntimeError(
            "Fewer than three candidate "
            "typology variables available."
        )


    missing_feature_rows = int(
        features[
            proposed
        ]
        .isna()
        .any(
            axis=1
        )
        .sum()
    )


    if missing_feature_rows != 0:

        missing_sample = (
            features.loc[
                features[
                    proposed
                ]
                .isna()
                .any(
                    axis=1
                ),
                [
                    "city_id"
                ]
                +
                proposed
            ]
            .head(
                20
            )
        )


        raise RuntimeError(
            "Cities with missing typology features: "
            f"{missing_feature_rows}\n\n"
            +
            missing_sample.to_string(
                index=False
            )
        )


    # ========================================================
    # CORRELATION SCREEN
    # ========================================================

    (
        retained,
        removed,
        correlation,
    ) = remove_highly_correlated(
        features,
        proposed,
    )


    if len(
        retained
    ) < 3:

        raise RuntimeError(
            "Correlation filtering retained fewer "
            "than three variables."
        )


    correlation_table = (
        build_correlation_table(
            correlation
        )
    )


    correlation_table.to_parquet(
        CORRELATION_FILE,
        index=False,
    )


    print(
        "\nCANDIDATE FEATURES:",
        len(
            proposed
        )
    )


    print(
        "REMOVED | |Spearman| >",
        CORRELATION_THRESHOLD,
        ":",
        len(
            removed
        )
    )


    print(
        "RETAINED FEATURES:",
        len(
            retained
        )
    )


    print(
        "\nRETAINED FEATURES"
    )

    print(
        "-" * 100
    )


    for feature in retained:

        print(
            feature
        )


    if removed:

        print(
            "\nREMOVED AS HIGHLY REDUNDANT"
        )

        print(
            "-" * 100
        )


        for feature in removed:

            print(
                feature
            )


    # ========================================================
    # STANDARDIZATION
    # ========================================================

    scaler = StandardScaler()


    X = scaler.fit_transform(
        features[
            retained
        ]
        .to_numpy(
            dtype=float
        )
    )


    if not np.isfinite(
        X
    ).all():

        raise RuntimeError(
            "Standardized feature matrix "
            "contains non-finite values."
        )


    # Add standardized variables to the audit table.

    for index, feature in enumerate(
        retained
    ):

        features[
            f"z_{feature}"
        ] = (
            X[
                :,
                index
            ]
        )


    features.to_parquet(
        FEATURE_FILE,
        index=False,
    )


    # ========================================================
    # HOPKINS
    # ========================================================

    banner(
        "CLUSTERING TENDENCY"
    )


    hopkins_df = (
        repeated_hopkins(
            X
        )
    )


    hopkins_df.to_parquet(
        HOPKINS_FILE,
        index=False,
    )


    hopkins_mean = float(
        hopkins_df[
            "hopkins"
        ].mean()
    )


    hopkins_median = float(
        hopkins_df[
            "hopkins"
        ].median()
    )


    hopkins_p10 = float(
        hopkins_df[
            "hopkins"
        ].quantile(
            0.10
        )
    )


    hopkins_p90 = float(
        hopkins_df[
            "hopkins"
        ].quantile(
            0.90
        )
    )


    print(
        "HOPKINS MEAN:",
        round(
            hopkins_mean,
            4,
        )
    )


    print(
        "HOPKINS MEDIAN:",
        round(
            hopkins_median,
            4,
        )
    )


    print(
        "HOPKINS P10-P90:",
        round(
            hopkins_p10,
            4,
        ),
        "to",
        round(
            hopkins_p90,
            4,
        )
    )


    # ========================================================
    # PCA
    # ========================================================

    banner(
        "PCA"
    )


    (
        pca,
        pca_loadings,
        pca_scores,
        pca_variance,
    ) = run_pca(
        X,
        retained,
        features[
            "city_id"
        ]
        .astype(str)
        .to_numpy(),
    )


    pca_loadings.to_parquet(
        PCA_LOADINGS_FILE,
        index=False,
    )


    pca_scores.to_parquet(
        PCA_SCORES_FILE,
        index=False,
    )


    pca_variance.to_parquet(
        PCA_VARIANCE_FILE,
        index=False,
    )


    cumulative = (
        pca_variance[
            "cumulative_variance_ratio"
        ]
        .to_numpy(
            dtype=float
        )
    )


    pcs_80 = int(
        np.searchsorted(
            cumulative,
            0.80,
        )
        +
        1
    )


    pcs_90 = int(
        np.searchsorted(
            cumulative,
            0.90,
        )
        +
        1
    )


    print(
        "PCS FOR >=80% VARIANCE:",
        pcs_80
    )


    print(
        "PCS FOR >=90% VARIANCE:",
        pcs_90
    )


    print(
        "\nFIRST COMPONENTS"
    )

    print(
        "-" * 100
    )


    print(
        pca_variance.head(
            10
        ).to_string(
            index=False
        )
    )


    # ========================================================
    # K-MEANS
    # ========================================================

    banner(
        "K-MEANS DIAGNOSTICS"
    )


    diagnostics = (
        cluster_diagnostics(
            X
        )
    )


    diagnostics.to_parquet(
        CLUSTER_DIAGNOSTICS_FILE,
        index=False,
    )


    # ========================================================
    # STABILITY
    # ========================================================

    stability = (
        cluster_stability(
            X
        )
    )


    stability.to_parquet(
        STABILITY_FILE,
        index=False,
    )


    combined = diagnostics.merge(
        stability,
        on="k",
        how="left",
        validate="one_to_one",
    )


    print(
        combined[
            [
                "k",
                "silhouette",
                "calinski_harabasz",
                "davies_bouldin",
                "minimum_cluster_size",
                "minimum_cluster_percent",
                "mean_ari",
                "median_ari",
                "p10_ari",
                "minimum_ari",
            ]
        ]
        .to_string(
            index=False
        )
    )


    # ========================================================
    # BEST K PER DIAGNOSTIC
    # ========================================================

    best_silhouette_k = int(
        diagnostics.loc[
            diagnostics[
                "silhouette"
            ].idxmax(),
            "k",
        ]
    )


    best_ch_k = int(
        diagnostics.loc[
            diagnostics[
                "calinski_harabasz"
            ].idxmax(),
            "k",
        ]
    )


    best_db_k = int(
        diagnostics.loc[
            diagnostics[
                "davies_bouldin"
            ].idxmin(),
            "k",
        ]
    )


    best_stability_k = int(
        stability.loc[
            stability[
                "mean_ari"
            ].idxmax(),
            "k",
        ]
    )


    (
        structure_assessment,
        max_silhouette,
        max_mean_ari,
    ) = classify_structure(
        diagnostics,
        stability,
    )


    # ========================================================
    # QA
    # ========================================================
    #
    # IMPORTANT:
    # All "observed" and "expected" values below are numeric.
    #
    # This avoids mixed integer/string object columns that
    # caused the previous PyArrow Parquet serialization error.
    # ========================================================

    qa_records = [

        {

            "check":
                "city_feature_rows",

            "observed":
                int(
                    len(
                        features
                    )
                ),

            "expected":
                int(
                    EXPECTED_CITIES
                ),

            "pass":
                bool(
                    len(
                        features
                    )
                    ==
                    EXPECTED_CITIES
                ),

        },

        {

            "check":
                "unique_city_ids",

            "observed":
                int(
                    features[
                        "city_id"
                    ].nunique()
                ),

            "expected":
                int(
                    EXPECTED_CITIES
                ),

            "pass":
                bool(
                    features[
                        "city_id"
                    ].nunique()
                    ==
                    EXPECTED_CITIES
                ),

        },

        {

            "check":
                "missing_feature_rows",

            "observed":
                int(
                    missing_feature_rows
                ),

            "expected":
                0,

            "pass":
                bool(
                    missing_feature_rows
                    ==
                    0
                ),

        },

        {

            "check":
                "minimum_retained_feature_count",

            "observed":
                int(
                    len(
                        retained
                    )
                ),

            "expected":
                3,

            "pass":
                bool(
                    len(
                        retained
                    )
                    >=
                    3
                ),

        },

        {

            "check":
                "cluster_diagnostic_k_rows",

            "observed":
                int(
                    len(
                        diagnostics
                    )
                ),

            "expected":
                int(
                    len(
                        K_VALUES
                    )
                ),

            "pass":
                bool(
                    len(
                        diagnostics
                    )
                    ==
                    len(
                        K_VALUES
                    )
                ),

        },

        {

            "check":
                "cluster_stability_k_rows",

            "observed":
                int(
                    len(
                        stability
                    )
                ),

            "expected":
                int(
                    len(
                        K_VALUES
                    )
                ),

            "pass":
                bool(
                    len(
                        stability
                    )
                    ==
                    len(
                        K_VALUES
                    )
                ),

        },

        {

            "check":
                "hopkins_repetitions",

            "observed":
                int(
                    len(
                        hopkins_df
                    )
                ),

            "expected":
                int(
                    HOPKINS_REPEATS
                ),

            "pass":
                bool(
                    len(
                        hopkins_df
                    )
                    ==
                    HOPKINS_REPEATS
                ),

        },

        {

            "check":
                "nonfinite_standardized_rows",

            "observed":
                int(
                    (
                        ~np.isfinite(
                            X
                        )
                    )
                    .any(
                        axis=1
                    )
                    .sum()
                ),

            "expected":
                0,

            "pass":
                bool(
                    np.isfinite(
                        X
                    ).all()
                ),

        },

    ]


    qa = pd.DataFrame(
        qa_records
    )


    # Explicit dtypes make this production-safe.

    qa[
        "check"
    ] = (
        qa[
            "check"
        ]
        .astype(str)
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
    # SUMMARY JSON
    # ========================================================

    summary = {

        "created_utc":
            utc_now(),

        "study":
            "ORBIDENSE Phase 2",

        "step":
            "48A",

        "purpose":
            (
                "diagnose empirical support for "
                "city-level heat typologies"
            ),

        "cities":
            EXPECTED_CITIES,

        "candidate_feature_count":
            int(
                len(
                    proposed
                )
            ),

        "candidate_features":
            proposed,

        "correlation_threshold":
            CORRELATION_THRESHOLD,

        "removed_highly_correlated_feature_count":
            int(
                len(
                    removed
                )
            ),

        "removed_highly_correlated_features":
            removed,

        "retained_feature_count":
            int(
                len(
                    retained
                )
            ),

        "retained_features":
            retained,

        "hopkins_repeats":
            HOPKINS_REPEATS,

        "hopkins_mean":
            hopkins_mean,

        "hopkins_median":
            hopkins_median,

        "hopkins_p10":
            hopkins_p10,

        "hopkins_p90":
            hopkins_p90,

        "pcs_for_80_percent_variance":
            pcs_80,

        "pcs_for_90_percent_variance":
            pcs_90,

        "pca_explained_variance_ratio":
            (
                pca.explained_variance_ratio_
                .tolist()
            ),

        "pca_cumulative_variance_ratio":
            (
                np.cumsum(
                    pca.explained_variance_ratio_
                )
                .tolist()
            ),

        "k_values_tested":
            K_VALUES,

        "stability_repeats":
            STABILITY_REPEATS,

        "stability_sample_fraction":
            STABILITY_SAMPLE_FRACTION,

        "best_silhouette_k":
            best_silhouette_k,

        "best_calinski_harabasz_k":
            best_ch_k,

        "best_davies_bouldin_k":
            best_db_k,

        "best_stability_k":
            best_stability_k,

        "maximum_silhouette":
            max_silhouette,

        "maximum_mean_ari":
            max_mean_ari,

        "structure_assessment":
            structure_assessment,

        "assessment_rule_note":
            (
                "Project-specific conservative diagnostic "
                "rule; not a universal clustering standard."
            ),

        "overall_pass":
            overall_pass,

    }


    write_json_atomic(
        SUMMARY_JSON,
        summary,
    )


    # ========================================================
    # RUN LOG
    # ========================================================

    write_json_atomic(
        RUN_LOG,
        {

            "finished_utc":
                utc_now(),

            "cities":
                EXPECTED_CITIES,

            "candidate_features":
                len(
                    proposed
                ),

            "retained_features":
                len(
                    retained
                ),

            "best_silhouette_k":
                best_silhouette_k,

            "best_stability_k":
                best_stability_k,

            "structure_assessment":
                structure_assessment,

            "overall_pass":
                overall_pass,

        }
    )


    # ========================================================
    # FINAL REPORT
    # ========================================================

    banner(
        "STRUCTURE ASSESSMENT"
    )


    print(
        "BEST SILHOUETTE K:",
        best_silhouette_k
    )


    print(
        "BEST CALINSKI-HARABASZ K:",
        best_ch_k
    )


    print(
        "BEST DAVIES-BOULDIN K:",
        best_db_k
    )


    print(
        "BEST STABILITY K:",
        best_stability_k
    )


    print(
        "MAX SILHOUETTE:",
        round(
            max_silhouette,
            4,
        )
    )


    print(
        "MAX MEAN ARI:",
        round(
            max_mean_ari,
            4,
        )
    )


    print(
        "ASSESSMENT:",
        structure_assessment
    )


    banner(
        "OUTPUT INVENTORY"
    )


    print(
        "CITY FEATURES:"
    )

    print(
        FEATURE_FILE
    )


    print(
        "\nFEATURE CORRELATIONS:"
    )

    print(
        CORRELATION_FILE
    )


    print(
        "\nPCA LOADINGS:"
    )

    print(
        PCA_LOADINGS_FILE
    )


    print(
        "\nPCA SCORES:"
    )

    print(
        PCA_SCORES_FILE
    )


    print(
        "\nPCA VARIANCE:"
    )

    print(
        PCA_VARIANCE_FILE
    )


    print(
        "\nHOPKINS:"
    )

    print(
        HOPKINS_FILE
    )


    print(
        "\nCLUSTER DIAGNOSTICS:"
    )

    print(
        CLUSTER_DIAGNOSTICS_FILE
    )


    print(
        "\nCLUSTER STABILITY:"
    )

    print(
        STABILITY_FILE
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
            "STEP 48A — PASS"
        )


        print(
            "TYPOLOGY STRUCTURE DIAGNOSTICS COMPLETE."
        )


        if (
            structure_assessment
            ==
            "weak_clustering_support"
        ):

            print(
                "CLUSTER TYPOLOGY NOT YET JUSTIFIED."
            )

            print(
                "DO NOT FREEZE CITY CLUSTERS."
            )


        elif (
            structure_assessment
            ==
            "moderate_clustering_support"
        ):

            print(
                "MODERATE EMPIRICAL SUPPORT "
                "FOR CLUSTERING."
            )

            print(
                "PROCEED TO STEP 48B WITH "
                "ADDITIONAL ROBUSTNESS TESTING."
            )


        else:

            print(
                "STRONG EMPIRICAL SUPPORT "
                "FOR CLUSTERING."
            )

            print(
                "PROCEED TO CONTROLLED "
                "TYPOLOGY CONSTRUCTION."
            )


    else:

        banner(
            "STEP 48A — FAIL"
        )


        print(
            qa.to_string(
                index=False
            )
        )


        raise RuntimeError(
            "Typology structure diagnostics "
            "failed QA."
        )


if __name__ == "__main__":

    main()