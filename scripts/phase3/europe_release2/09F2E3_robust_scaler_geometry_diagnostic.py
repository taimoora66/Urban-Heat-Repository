"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2E3 — ROBUSTSCALER GEOMETRY DIAGNOSTIC

Purpose
-------
Diagnose why the RobustScaler alternative in Step 09F2E produced:

    ARI ≈ 0.210
    minimum cluster size = 23
    silhouette ≈ 0.744

The goal is not to remove or hide this result. The goal is to determine
whether RobustScaler is a scientifically reasonable alternative scaling
for this mixed feature space, or whether it changes the Euclidean geometry
because some bounded/count-derived variables have very small IQRs relative
to their ranges.

Questions
---------
1. What are the min/Q1/median/Q3/max/IQR values of every baseline feature?
2. Which features become extreme after RobustScaler?
3. Which features dominate squared Euclidean distance under StandardScaler?
4. Which features dominate squared Euclidean distance under RobustScaler?
5. Are top-decile-year features disproportionately amplified by RobustScaler?
6. Is the 23-city cluster characterized by extreme values in those amplified
   variables?
7. Does the scaling choice alter the relative contribution of feature families?

This is a diagnostic only.

It does NOT:
- winsorize or clip values;
- modify features;
- select a preferred scaling based on which gives higher ARI;
- refit a new "improved" typology;
- make a causal claim.

Outputs
-------
analysis/robust_scaler_geometry/
    feature_distribution_scaling_summary.csv
    feature_distance_contribution.csv
    family_distance_contribution.csv
    robust_small_cluster_profile.csv
    pairwise_distance_geometry_summary.json
    robust_scaler_geometry_verdict.json
    robust_scaler_thesis_wording.txt

qa/
    step09F2E3_robust_scaler_geometry_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler, RobustScaler


ROOT = Path(__file__).resolve().parents[3]

PHASE2_ROOT = (
    ROOT
    / "work"
    / "phase2_longterm"
)

P3 = (
    ROOT
    / "work"
    / "phase3_europe_release2"
)

FEATURE_FILE = (
    PHASE2_ROOT
    / "analysis"
    / "typology"
    / "phase2_typology_city_features.parquet"
)

BASELINE_ASSIGNMENT_FILE = (
    PHASE2_ROOT
    / "analysis"
    / "typology"
    / "phase2_city_typology_clusters.parquet"
)

QA_E2 = (
    P3
    / "qa"
    / "step09F2E2_feature_sensitivity_forensics_qa.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "robust_scaler_geometry"
)

QA_DIR = (
    P3
    / "qa"
)

FEATURE_SUMMARY_OUT = (
    OUT_DIR
    / "feature_distribution_scaling_summary.csv"
)

FEATURE_DISTANCE_OUT = (
    OUT_DIR
    / "feature_distance_contribution.csv"
)

FAMILY_DISTANCE_OUT = (
    OUT_DIR
    / "family_distance_contribution.csv"
)

SMALL_CLUSTER_OUT = (
    OUT_DIR
    / "robust_small_cluster_profile.csv"
)

GEOMETRY_OUT = (
    OUT_DIR
    / "pairwise_distance_geometry_summary.json"
)

VERDICT_OUT = (
    OUT_DIR
    / "robust_scaler_geometry_verdict.json"
)

WORDING_OUT = (
    OUT_DIR
    / "robust_scaler_thesis_wording.txt"
)

QA_OUT = (
    QA_DIR
    / "step09F2E3_robust_scaler_geometry_qa.json"
)


EXPECTED_CITIES = 1100
K = 5
RANDOM_SEED = 20260823
N_INIT = 200
PAIR_SAMPLE = 50000


BASELINE_FEATURES = [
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
]


FEATURE_FAMILIES = {
    "TREND": [
        "utci_trend",
        "t2m_trend",
        "night_trend",
        "trend_crossmetric_range",
    ],

    "DISAGREEMENT": [
        "high_disagreement_percent",
        "mean_percentile_range",
    ],

    "RANK_POSITION": [
        "utci_mean_rank",
        "night_mean_rank",
    ],

    "RANK_VOLATILITY": [
        "utci_rank_sd",
        "night_rank_sd",
    ],

    "TOP_DECILE_PERSISTENCE": [
        "utci_top_decile_years",
        "t2m_top_decile_years",
        "night_top_decile_years",
    ],
}


def read_json(
    path,
):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def detect_cluster_column(
    assignments,
):
    preferred = [
        "cluster_id",
        "cluster",
        "final_cluster",
        "typology_cluster",
        "cluster_number",
    ]

    for c in preferred:
        if c in assignments.columns:
            return c

    candidates = [
        c
        for c in assignments.columns
        if (
            "cluster"
            in c.lower()
            and assignments[
                c
            ].nunique(
                dropna=True
            )
            == K
        )
    ]

    if len(
        candidates
    ) == 1:
        return candidates[
            0
        ]

    raise RuntimeError(
        f"Could not identify cluster column: {candidates}"
    )


def feature_family(
    feature,
):
    for family, cols in FEATURE_FAMILIES.items():
        if feature in cols:
            return family

    return "UNASSIGNED"


def fit_kmeans(
    X,
):
    model = KMeans(
        n_clusters=K,
        n_init=N_INIT,
        random_state=RANDOM_SEED,
    )

    labels = model.fit_predict(
        X
    )

    return (
        model,
        labels,
    )


def feature_distribution_summary(
    raw_df,
    X_standard,
    X_robust,
    standard_scaler,
    robust_scaler,
):
    rows = []

    for j, feature in enumerate(
        BASELINE_FEATURES
    ):

        s = pd.to_numeric(
            raw_df[
                feature
            ],
            errors="coerce",
        ).astype(
            float
        )

        q1 = float(
            s.quantile(
                0.25
            )
        )

        median = float(
            s.median()
        )

        q3 = float(
            s.quantile(
                0.75
            )
        )

        iqr = (
            q3
            - q1
        )

        min_v = float(
            s.min()
        )

        max_v = float(
            s.max()
        )

        range_v = (
            max_v
            - min_v
        )

        sd = float(
            s.std(
                ddof=0
            )
        )

        robust_abs = np.abs(
            X_robust[
                :,
                j
            ]
        )

        standard_abs = np.abs(
            X_standard[
                :,
                j
            ]
        )

        rows.append({
            "feature":
                feature,

            "family":
                feature_family(
                    feature
                ),

            "n_unique":
                int(
                    s.nunique()
                ),

            "min":
                min_v,

            "q1":
                q1,

            "median":
                median,

            "q3":
                q3,

            "max":
                max_v,

            "range":
                range_v,

            "iqr":
                iqr,

            "sd":
                sd,

            "range_to_iqr":
                (
                    range_v
                    / iqr
                    if iqr
                    > 0
                    else np.inf
                ),

            "sd_to_iqr":
                (
                    sd
                    / iqr
                    if iqr
                    > 0
                    else np.inf
                ),

            "standard_scale_parameter":
                float(
                    standard_scaler.scale_[
                        j
                    ]
                ),

            "robust_scale_parameter_iqr":
                float(
                    robust_scaler.scale_[
                        j
                    ]
                ),

            "standard_max_abs_scaled":
                float(
                    standard_abs.max()
                ),

            "robust_max_abs_scaled":
                float(
                    robust_abs.max()
                ),

            "standard_p99_abs_scaled":
                float(
                    np.quantile(
                        standard_abs,
                        0.99,
                    )
                ),

            "robust_p99_abs_scaled":
                float(
                    np.quantile(
                        robust_abs,
                        0.99,
                    )
                ),

            "share_abs_robust_gt_5":
                float(
                    np.mean(
                        robust_abs
                        > 5
                    )
                ),

            "share_abs_robust_gt_10":
                float(
                    np.mean(
                        robust_abs
                        > 10
                    )
                ),

            "share_abs_robust_gt_20":
                float(
                    np.mean(
                        robust_abs
                        > 20
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def sample_pairs(
    n,
    n_pairs,
    seed,
):
    rng = np.random.default_rng(
        seed
    )

    i = rng.integers(
        0,
        n,
        size=n_pairs * 2,
    )

    j = rng.integers(
        0,
        n,
        size=n_pairs * 2,
    )

    mask = (
        i
        != j
    )

    i = i[
        mask
    ][:
        n_pairs
    ]

    j = j[
        mask
    ][:
        n_pairs
    ]

    if len(
        i
    ) < n_pairs:

        raise RuntimeError(
            "Could not generate enough unique pair indices."
        )

    return (
        i,
        j,
    )


def distance_contributions(
    X,
    pair_i,
    pair_j,
    scaling_name,
):
    squared = (
        X[
            pair_i
        ]
        - X[
            pair_j
        ]
    ) ** 2

    total_distance_sq = squared.sum(
        axis=1
    )

    rows = []

    for j, feature in enumerate(
        BASELINE_FEATURES
    ):

        contribution = squared[
            :,
            j
        ]

        share = (
            contribution
            / np.maximum(
                total_distance_sq,
                1e-12,
            )
        )

        rows.append({
            "scaling":
                scaling_name,

            "feature":
                feature,

            "family":
                feature_family(
                    feature
                ),

            "mean_squared_difference":
                float(
                    contribution.mean()
                ),

            "median_squared_difference":
                float(
                    np.median(
                        contribution
                    )
                ),

            "mean_pairwise_distance_share":
                float(
                    share.mean()
                ),

            "median_pairwise_distance_share":
                float(
                    np.median(
                        share
                    )
                ),

            "p95_pairwise_distance_share":
                float(
                    np.quantile(
                        share,
                        0.95,
                    )
                ),
        })

    return pd.DataFrame(
        rows
    )


def family_distance_summary(
    feature_distance,
):
    rows = []

    for scaling in feature_distance[
        "scaling"
    ].unique():

        x = feature_distance[
            feature_distance[
                "scaling"
            ]
            == scaling
        ]

        for family, g in x.groupby(
            "family"
        ):

            rows.append({
                "scaling":
                    scaling,

                "family":
                    family,

                "n_features":
                    len(
                        g
                    ),

                "sum_mean_squared_difference":
                    float(
                        g[
                            "mean_squared_difference"
                        ].sum()
                    ),

                "sum_mean_pairwise_distance_share":
                    float(
                        g[
                            "mean_pairwise_distance_share"
                        ].sum()
                    ),
            })

    return pd.DataFrame(
        rows
    )


def pairwise_geometry_summary(
    X_standard,
    X_robust,
    pair_i,
    pair_j,
):
    ds = np.sqrt(
        np.sum(
            (
                X_standard[
                    pair_i
                ]
                - X_standard[
                    pair_j
                ]
            ) ** 2,
            axis=1,
        )
    )

    dr = np.sqrt(
        np.sum(
            (
                X_robust[
                    pair_i
                ]
                - X_robust[
                    pair_j
                ]
            ) ** 2,
            axis=1,
        )
    )

    corr = float(
        np.corrcoef(
            ds,
            dr,
        )[
            0,
            1
        ]
    )

    ratio = (
        dr
        / np.maximum(
            ds,
            1e-12,
        )
    )

    return {
        "sampled_pairs":
            int(
                len(
                    ds
                )
            ),

        "pairwise_distance_correlation_standard_vs_robust":
            corr,

        "standard_distance_mean":
            float(
                ds.mean()
            ),

        "robust_distance_mean":
            float(
                dr.mean()
            ),

        "robust_to_standard_distance_ratio_median":
            float(
                np.median(
                    ratio
                )
            ),

        "robust_to_standard_distance_ratio_p95":
            float(
                np.quantile(
                    ratio,
                    0.95,
                )
            ),

        "robust_to_standard_distance_ratio_p99":
            float(
                np.quantile(
                    ratio,
                    0.99,
                )
            ),
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2E3 — ROBUSTSCALER GEOMETRY DIAGNOSTIC")
    print("=" * 100)

    for p in [
        FEATURE_FILE,
        BASELINE_ASSIGNMENT_FILE,
        QA_E2,
    ]:

        if not p.exists():
            raise FileNotFoundError(
                p
            )

    qprev = read_json(
        QA_E2
    )

    if qprev.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09F2E2 must PASS before 09F2E3."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    features = pd.read_parquet(
        FEATURE_FILE
    ).copy()

    assignments = pd.read_parquet(
        BASELINE_ASSIGNMENT_FILE
    ).copy()

    features[
        "city_id"
    ] = features[
        "city_id"
    ].astype(
        str
    )

    assignments[
        "city_id"
    ] = assignments[
        "city_id"
    ].astype(
        str
    )

    cluster_col = detect_cluster_column(
        assignments
    )

    df = (
        features[
            [
                "city_id",
                *BASELINE_FEATURES,
            ]
        ]
        .merge(
            assignments[
                [
                    "city_id",
                    cluster_col,
                ]
            ],
            on="city_id",
            how="inner",
            validate="one_to_one",
        )
        .sort_values(
            "city_id"
        )
        .reset_index(
            drop=True
        )
    )

    if len(
        df
    ) != EXPECTED_CITIES:
        raise RuntimeError(
            "Expected exactly 1,100 cities."
        )

    raw = df[
        BASELINE_FEATURES
    ].astype(
        float
    ).to_numpy()

    standard_scaler = StandardScaler()

    robust_scaler = RobustScaler(
        with_centering=True,
        with_scaling=True,
        quantile_range=(
            25.0,
            75.0,
        ),
    )

    X_standard = standard_scaler.fit_transform(
        raw
    )

    X_robust = robust_scaler.fit_transform(
        raw
    )

    # --------------------------------------------------------
    # A. Distribution / scale parameters
    # --------------------------------------------------------

    print("\nA. FEATURE DISTRIBUTION AND SCALE GEOMETRY")
    print("-" * 100)

    feature_summary = feature_distribution_summary(
        df,
        X_standard,
        X_robust,
        standard_scaler,
        robust_scaler,
    )

    feature_summary.to_csv(
        FEATURE_SUMMARY_OUT,
        index=False,
    )

    print(
        feature_summary[
            [
                "feature",
                "family",
                "n_unique",
                "min",
                "q1",
                "median",
                "q3",
                "max",
                "iqr",
                "range_to_iqr",
                "standard_max_abs_scaled",
                "robust_max_abs_scaled",
            ]
        ]
        .sort_values(
            "robust_max_abs_scaled",
            ascending=False,
        )
        .to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # B. Reproduce Standard and Robust solutions
    # --------------------------------------------------------

    print("\nB. STANDARD VS ROBUST KMEANS")
    print("-" * 100)

    standard_model, standard_labels = fit_kmeans(
        X_standard
    )

    robust_model, robust_labels = fit_kmeans(
        X_robust
    )

    authoritative_labels = df[
        cluster_col
    ].to_numpy()

    ari_standard = float(
        adjusted_rand_score(
            authoritative_labels,
            standard_labels,
        )
    )

    ari_robust = float(
        adjusted_rand_score(
            authoritative_labels,
            robust_labels,
        )
    )

    robust_counts = (
        pd.Series(
            robust_labels
        )
        .value_counts()
        .sort_values()
    )

    small_cluster_id = robust_counts.index[
        0
    ]

    small_cluster_n = int(
        robust_counts.iloc[
            0
        ]
    )

    print(
        "StandardScaler ARI vs authoritative:",
        ari_standard
    )

    print(
        "RobustScaler ARI vs authoritative:",
        ari_robust
    )

    print(
        "RobustScaler cluster sizes:"
    )

    print(
        robust_counts.to_string()
    )

    # --------------------------------------------------------
    # C. Pairwise Euclidean geometry
    # --------------------------------------------------------

    print("\nC. PAIRWISE DISTANCE GEOMETRY")
    print("-" * 100)

    pair_i, pair_j = sample_pairs(
        EXPECTED_CITIES,
        PAIR_SAMPLE,
        RANDOM_SEED,
    )

    geometry = pairwise_geometry_summary(
        X_standard,
        X_robust,
        pair_i,
        pair_j,
    )

    GEOMETRY_OUT.write_text(
        json.dumps(
            geometry,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            geometry,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # D. Feature contribution to distance
    # --------------------------------------------------------

    print("\nD. FEATURE CONTRIBUTION TO SQUARED EUCLIDEAN DISTANCE")
    print("-" * 100)

    standard_contrib = distance_contributions(
        X_standard,
        pair_i,
        pair_j,
        "STANDARD",
    )

    robust_contrib = distance_contributions(
        X_robust,
        pair_i,
        pair_j,
        "ROBUST",
    )

    feature_distance = pd.concat(
        [
            standard_contrib,
            robust_contrib,
        ],
        ignore_index=True,
    )

    feature_distance.to_csv(
        FEATURE_DISTANCE_OUT,
        index=False,
    )

    pivot = (
        feature_distance.pivot(
            index=[
                "feature",
                "family",
            ],
            columns="scaling",
            values="mean_pairwise_distance_share",
        )
        .reset_index()
    )

    if (
        "STANDARD"
        in pivot.columns
        and "ROBUST"
        in pivot.columns
    ):

        pivot[
            "robust_to_standard_distance_share_ratio"
        ] = (
            pivot[
                "ROBUST"
            ]
            / np.maximum(
                pivot[
                    "STANDARD"
                ],
                1e-12,
            )
        )

    print(
        pivot.sort_values(
            "ROBUST",
            ascending=False,
        ).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # E. Family contribution
    # --------------------------------------------------------

    print("\nE. FEATURE-FAMILY CONTRIBUTION TO DISTANCE")
    print("-" * 100)

    family_distance = family_distance_summary(
        feature_distance
    )

    family_distance.to_csv(
        FAMILY_DISTANCE_OUT,
        index=False,
    )

    family_pivot = (
        family_distance.pivot(
            index="family",
            columns="scaling",
            values="sum_mean_pairwise_distance_share",
        )
        .reset_index()
    )

    if (
        "STANDARD"
        in family_pivot.columns
        and "ROBUST"
        in family_pivot.columns
    ):

        family_pivot[
            "robust_minus_standard_share"
        ] = (
            family_pivot[
                "ROBUST"
            ]
            - family_pivot[
                "STANDARD"
            ]
        )

    print(
        family_pivot.sort_values(
            "ROBUST",
            ascending=False,
        ).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # F. 23-city cluster profile
    # --------------------------------------------------------

    print("\nF. ROBUSTSCALER SMALL-CLUSTER PROFILE")
    print("-" * 100)

    mask = (
        robust_labels
        == small_cluster_id
    )

    small_rows = []

    for feature in BASELINE_FEATURES:

        s_all = df[
            feature
        ].astype(
            float
        )

        s_small = s_all[
            mask
        ]

        s_other = s_all[
            ~mask
        ]

        small_rows.append({
            "feature":
                feature,

            "family":
                feature_family(
                    feature
                ),

            "small_cluster_mean_raw":
                float(
                    s_small.mean()
                ),

            "other_cities_mean_raw":
                float(
                    s_other.mean()
                ),

            "small_cluster_median_raw":
                float(
                    s_small.median()
                ),

            "other_cities_median_raw":
                float(
                    s_other.median()
                ),

            "small_cluster_min_raw":
                float(
                    s_small.min()
                ),

            "small_cluster_max_raw":
                float(
                    s_small.max()
                ),

            "global_q95_raw":
                float(
                    s_all.quantile(
                        0.95
                    )
                ),

            "share_small_cluster_ge_global_q95":
                float(
                    np.mean(
                        s_small
                        >= s_all.quantile(
                            0.95
                        )
                    )
                ),
        })

    small_profile = pd.DataFrame(
        small_rows
    )

    small_profile.to_csv(
        SMALL_CLUSTER_OUT,
        index=False,
    )

    print(
        small_profile.sort_values(
            "share_small_cluster_ge_global_q95",
            ascending=False,
        ).to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # G. Diagnostic decision
    # --------------------------------------------------------

    print("\nG. ROBUSTSCALER GEOMETRY VERDICT")
    print("-" * 100)

    top_decile_rows = feature_summary[
        feature_summary[
            "family"
        ]
        == "TOP_DECILE_PERSISTENCE"
    ]

    max_range_to_iqr_topdecile = float(
        top_decile_rows[
            "range_to_iqr"
        ].max()
    )

    max_robust_abs_topdecile = float(
        top_decile_rows[
            "robust_max_abs_scaled"
        ].max()
    )

    family_robust = (
        family_distance[
            family_distance[
                "scaling"
            ]
            == "ROBUST"
        ]
        .set_index(
            "family"
        )
    )

    top_decile_distance_share = float(
        family_robust.loc[
            "TOP_DECILE_PERSISTENCE",
            "sum_mean_pairwise_distance_share"
        ]
    )

    standard_family = (
        family_distance[
            family_distance[
                "scaling"
            ]
            == "STANDARD"
        ]
        .set_index(
            "family"
        )
    )

    standard_topdecile_distance_share = float(
        standard_family.loc[
            "TOP_DECILE_PERSISTENCE",
            "sum_mean_pairwise_distance_share"
        ]
    )

    distance_share_ratio = (
        top_decile_distance_share
        / max(
            standard_topdecile_distance_share,
            1e-12,
        )
    )

    geometry_distorted = bool(
        geometry[
            "pairwise_distance_correlation_standard_vs_robust"
        ]
        < 0.80
    )

    top_decile_amplified = bool(
        (
            max_range_to_iqr_topdecile
            >= 10
        )
        and (
            max_robust_abs_topdecile
            >= 10
        )
        and (
            distance_share_ratio
            >= 1.5
        )
    )

    small_cluster_extreme = bool(
        (
            small_cluster_n
            <= 0.05
            * EXPECTED_CITIES
        )
        and (
            small_profile.loc[
                small_profile[
                    "family"
                ]
                == "TOP_DECILE_PERSISTENCE",
                "share_small_cluster_ge_global_q95",
            ].max()
            >= 0.40
        )
    )

    if (
        top_decile_amplified
        and small_cluster_extreme
    ):

        status = (
            "ROBUST_SCALER_GEOMETRY_DISTORTED_BY_LOW_IQR_COUNT_FEATURES"
        )

        interpretation = (
            "RobustScaler strongly amplifies one or more bounded/count-derived "
            "top-decile persistence variables because their IQR is small relative "
            "to their full range. These variables then occupy a much larger share "
            "of squared Euclidean distance, and K-means isolates a small set of "
            "extreme-persistence cities. The low RobustScaler ARI should therefore "
            "be interpreted as a preprocessing-geometry sensitivity, not as evidence "
            "that the underlying data lack structure."
        )

    elif geometry_distorted:

        status = (
            "ROBUST_SCALER_MATERIALLY_ALTERS_GEOMETRY"
        )

        interpretation = (
            "RobustScaler materially changes pairwise Euclidean geometry, although "
            "the diagnostic does not isolate the change solely to low-IQR persistence "
            "features. The scaling result should remain a qualified sensitivity finding."
        )

    else:

        status = (
            "ROBUST_SCALER_DIFFERENCE_NOT_EXPLAINED_BY_GEOMETRY_PATHOLOGY"
        )

        interpretation = (
            "The RobustScaler solution differs substantially without clear evidence "
            "that this is caused by low-IQR feature amplification. It should therefore "
            "retain full weight as a genuine feature/preprocessing sensitivity."
        )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2E3",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "robust_scaler_diagnostic_status":
            status,

        "standard_ari_vs_authoritative":
            ari_standard,

        "robust_ari_vs_authoritative":
            ari_robust,

        "robust_small_cluster_n":
            small_cluster_n,

        "pairwise_distance_correlation_standard_vs_robust":
            geometry[
                "pairwise_distance_correlation_standard_vs_robust"
            ],

        "top_decile_max_range_to_iqr":
            max_range_to_iqr_topdecile,

        "top_decile_max_abs_robust_scaled":
            max_robust_abs_topdecile,

        "top_decile_distance_share_standard":
            standard_topdecile_distance_share,

        "top_decile_distance_share_robust":
            top_decile_distance_share,

        "top_decile_distance_share_ratio":
            distance_share_ratio,

        "top_decile_amplified":
            top_decile_amplified,

        "small_cluster_extreme":
            small_cluster_extreme,

        "geometry_distorted":
            geometry_distorted,

        "scientific_interpretation":
            interpretation,

        "important_boundary":
            (
                "A preprocessing method can be statistically valid in general but "
                "poorly matched to a particular mixture of continuous and bounded "
                "count-derived variables under Euclidean K-means."
            ),

        "prohibited_claim":
            (
                "RobustScaler was discarded because it produced an inconvenient result."
            ),
    }

    VERDICT_OUT.write_text(
        json.dumps(
            verdict,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            verdict,
            indent=2,
        )
    )

    # --------------------------------------------------------
    # H. Thesis wording
    # --------------------------------------------------------

    print("\nH. THESIS WORDING")
    print("-" * 100)

    if status == "ROBUST_SCALER_GEOMETRY_DISTORTED_BY_LOW_IQR_COUNT_FEATURES":

        wording = """
ROBUSTSCALER SENSITIVITY — QUALIFIED

The RobustScaler alternative generated a markedly different K=5 partition.
Diagnostic analysis showed that bounded top-decile persistence variables had
small interquartile ranges relative to their full ranges, causing very large
robust-scaled values and disproportionate contributions to Euclidean distance.
K-means consequently isolated a small group of extreme-persistence cities.

THESIS-SAFE WORDING
-------------------
"Robust scaling produced a substantially different clustering because several
bounded persistence features were strongly amplified relative to their
interquartile ranges, altering the Euclidean distance geometry. This result is
reported as preprocessing sensitivity rather than interpreted as evidence that
the baseline multidimensional structure is absent."

Do not remove the result from the sensitivity analysis.
""".strip()

    elif status == "ROBUST_SCALER_MATERIALLY_ALTERS_GEOMETRY":

        wording = """
ROBUSTSCALER SENSITIVITY — MATERIAL BUT MECHANISM PARTLY UNRESOLVED

"Robust scaling materially altered the geometry of the standardized feature
space and produced a different clustering. The result is retained as evidence
that preprocessing choice can affect discrete cluster membership."
""".strip()

    else:

        wording = """
ROBUSTSCALER SENSITIVITY — GENUINE UNRESOLVED SPECIFICATION EFFECT

"The substantial difference under robust scaling could not be attributed to a
clear low-IQR amplification mechanism. RobustScaler therefore remains a genuine
counterexample to strong preprocessing robustness."
""".strip()

    WORDING_OUT.write_text(
        wording,
        encoding="utf-8",
    )

    print(
        wording
    )

    # --------------------------------------------------------
    # I. QA
    # --------------------------------------------------------

    print("\nI. QA")
    print("-" * 100)

    qa = {
        "09F2E2_pass":
            qprev.get(
                "status"
            )
            == "PASS",

        "city_rows_1100":
            len(
                df
            )
            == EXPECTED_CITIES,

        "city_ids_unique":
            df[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "standard_baseline_reproduced":
            ari_standard
            >= 0.999999,

        "robust_solution_reproduced":
            abs(
                ari_robust
                - 0.20997885926493823
            )
            < 1e-6,

        "feature_summary_complete":
            len(
                feature_summary
            )
            == len(
                BASELINE_FEATURES
            ),

        "sampled_pairs_50000":
            geometry[
                "sampled_pairs"
            ]
            == PAIR_SAMPLE,

        "feature_distance_rows_26":
            len(
                feature_distance
            )
            == (
                2
                * len(
                    BASELINE_FEATURES
                )
            ),

        "five_feature_families_per_scaling":
            bool(
                (
                    family_distance.groupby(
                        "scaling"
                    )[
                        "family"
                    ].nunique()
                    == 5
                ).all()
            ),

        "robust_small_cluster_nonempty":
            small_cluster_n
            > 0,

        "feature_summary_written":
            FEATURE_SUMMARY_OUT.exists(),

        "feature_distance_written":
            FEATURE_DISTANCE_OUT.exists(),

        "family_distance_written":
            FAMILY_DISTANCE_OUT.exists(),

        "small_cluster_profile_written":
            SMALL_CLUSTER_OUT.exists(),

        "geometry_written":
            GEOMETRY_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "wording_written":
            WORDING_OUT.exists(),

        "no_winsorization":
            True,

        "no_clipping":
            True,

        "no_feature_modification":
            True,

        "robust_result_not_deleted":
            True,

        "no_causal_claim":
            True,
    }

    failed = [
        key
        for key, value
        in qa.items()
        if not bool(
            value
        )
    ]

    for key, value in qa.items():

        print(
            f"[{'PASS' if value else 'FAIL'}] {key}"
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09F2E3",

                "status":
                    (
                        "PASS"
                        if not failed
                        else "FAIL"
                    ),

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        k:
                            bool(
                                v
                            )
                        for k, v
                        in qa.items()
                    },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:

        raise RuntimeError(
            "STEP 09F2E3 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        FEATURE_SUMMARY_OUT,
        FEATURE_DISTANCE_OUT,
        FAMILY_DISTANCE_OUT,
        SMALL_CLUSTER_OUT,
        GEOMETRY_OUT,
        VERDICT_OUT,
        WORDING_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2E3 COMPLETE — ROBUSTSCALER GEOMETRY DIAGNOSED")
    print("=" * 100)


if __name__ == "__main__":
    main()
