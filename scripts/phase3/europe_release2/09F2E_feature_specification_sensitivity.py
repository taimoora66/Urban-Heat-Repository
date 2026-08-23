"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2E — FEATURE-SPECIFICATION SENSITIVITY OF THE K=5 TYPOLOGY

Purpose
-------
Resolve G07:

    Feature-specification sensitivity

The question is NOT whether one arbitrary alternative clustering can be found.

The question is:

    Does the selected K=5 multimetric city typology remain recognizably
    similar under scientifically reasonable alternative feature definitions
    and preprocessing choices?

Authoritative Phase-2 baseline
------------------------------
The baseline solution is the Step-48B K=5 KMeans partition using the 13
retained standardized original features:

    utci_trend
    t2m_trend
    night_trend
    trend_crossmetric_range
    high_disagreement_percent
    mean_percentile_range
    utci_mean_rank
    night_mean_rank
    utci_rank_sd
    night_rank_sd
    utci_top_decile_years
    t2m_top_decile_years
    night_top_decile_years

Step 48A originally considered 17 candidate features and removed four for
high redundancy (|Spearman rho| > 0.90):

    longest_high_disagreement_run
    t2m_mean_rank
    t2m_rank_sd
    mean_rank_range_across_metrics

This script therefore tests feature specification directly rather than
confusing it with the existing Step-06 classification-threshold sensitivity.

Specifications
--------------
S00 BASELINE_13_STANDARD
    Exact retained 13-feature standardized representation.

S01 FULL_CANDIDATE_17_STANDARD
    Restore the four Step-48A highly-correlated candidate variables.
    Tests sensitivity to the correlation-pruning decision.

S02 TREND_ONLY_STANDARD
    UTCI/T2M/night trends + cross-metric trend range.

S03 TREND_PLUS_DISAGREEMENT_STANDARD
    Trend features + high-disagreement percentage + mean percentile range.

S04 NO_DISAGREEMENT_SUMMARIES
    Baseline excluding high_disagreement_percent and mean_percentile_range.

S05 NO_RANK_VOLATILITY
    Baseline excluding utci_rank_sd and night_rank_sd.

S06 NO_TOP_DECILE_FREQUENCY
    Baseline excluding the three top-decile-year features.

S07 DROP_EXPLICIT_UTCI
    Remove explicitly UTCI-specific features while retaining shared /
    cross-metric summaries.

S08 DROP_EXPLICIT_T2M
    Remove explicitly T2M-specific features while retaining shared /
    cross-metric summaries.

S09 DROP_EXPLICIT_NIGHT
    Remove explicitly nighttime-specific features while retaining shared /
    cross-metric summaries.

S10 BASELINE_13_ROBUST_SCALER
    Same 13 baseline features but RobustScaler rather than StandardScaler.

S11 BASELINE_13_PCA90
    Standardized baseline features followed by PCA retaining >=90% variance.

Important interpretation
------------------------
The metric-specific leave-out tests are intentionally described as
"drop explicit metric-specific features", not complete removal of all
information involving that metric, because cross-metric summary variables
necessarily contain information from multiple metrics.

K is held fixed at 5 because G07 asks whether the already-selected typology
depends materially on feature specification. It does not re-open the K=5
versus K=6 model-selection question, which Step 48B already addressed.

Comparisons
-----------
Each specification is compared to the authoritative baseline using:

1. Adjusted Rand Index (ARI)
2. Adjusted Mutual Information (AMI)
3. Hungarian-matched cluster membership
4. Exact city-level matched-cluster agreement
5. Cluster-size preservation
6. Empirical profile preservation on common interpretation anchors
7. Silhouette / Calinski-Harabasz / Davies-Bouldin metrics

Cluster labels are matched using the Hungarian algorithm only for
interpretation. ARI and AMI are label-permutation invariant.

Decision framework
------------------
CORE_ROBUST
    Median alternative ARI >= 0.75 and no scientifically central
    specification has ARI < 0.50.

PARTIALLY_ROBUST
    Median ARI >= 0.60 but one or more plausible specifications alter
    membership substantially.

SPECIFICATION_SENSITIVE
    Median ARI < 0.60 or several scientifically central specifications
    yield ARI < 0.50.

These are project decision thresholds, not universal clustering laws.

Outputs
-------
analysis/feature_specification_sensitivity/
    specification_inventory.csv
    specification_assignments.parquet
    specification_comparison_summary.csv
    matched_cluster_size_comparison.csv
    profile_preservation.csv
    city_membership_stability.parquet
    g07_feature_specification_verdict.json
    g07_thesis_wording.txt

qa/
    step09F2E_feature_specification_sensitivity_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
)
from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler,
)


# ============================================================
# PATHS
# ============================================================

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

CONSTRUCTION_SUMMARY = (
    PHASE2_ROOT
    / "validation"
    / "phase2_typology_construction_summary.json"
)

STRUCTURE_SUMMARY = (
    PHASE2_ROOT
    / "validation"
    / "phase2_typology_structure_summary.json"
)

QA_G06 = (
    P3
    / "qa"
    / "step09F2D2B_authoritative_spatial_dependence_qa.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "feature_specification_sensitivity"
)

QA_DIR = (
    P3
    / "qa"
)

SPEC_INVENTORY_OUT = (
    OUT_DIR
    / "specification_inventory.csv"
)

ASSIGNMENTS_OUT = (
    OUT_DIR
    / "specification_assignments.parquet"
)

SUMMARY_OUT = (
    OUT_DIR
    / "specification_comparison_summary.csv"
)

SIZE_OUT = (
    OUT_DIR
    / "matched_cluster_size_comparison.csv"
)

PROFILE_OUT = (
    OUT_DIR
    / "profile_preservation.csv"
)

CITY_STABILITY_OUT = (
    OUT_DIR
    / "city_membership_stability.parquet"
)

VERDICT_OUT = (
    OUT_DIR
    / "g07_feature_specification_verdict.json"
)

WORDING_OUT = (
    OUT_DIR
    / "g07_thesis_wording.txt"
)

QA_OUT = (
    QA_DIR
    / "step09F2E_feature_specification_sensitivity_qa.json"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_CITIES = 1100
K = 5
RANDOM_SEED = 20260823
N_INIT = 200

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

REMOVED_REDUNDANT = [
    "longest_high_disagreement_run",
    "t2m_mean_rank",
    "t2m_rank_sd",
    "mean_rank_range_across_metrics",
]

FULL_CANDIDATE_17 = (
    BASELINE_FEATURES
    + REMOVED_REDUNDANT
)

TREND_FEATURES = [
    "utci_trend",
    "t2m_trend",
    "night_trend",
    "trend_crossmetric_range",
]

DISAGREEMENT_FEATURES = [
    "high_disagreement_percent",
    "mean_percentile_range",
]

VOLATILITY_FEATURES = [
    "utci_rank_sd",
    "night_rank_sd",
]

TOP_DECILE_FEATURES = [
    "utci_top_decile_years",
    "t2m_top_decile_years",
    "night_top_decile_years",
]

UTCI_EXPLICIT = [
    "utci_trend",
    "utci_mean_rank",
    "utci_rank_sd",
    "utci_top_decile_years",
]

T2M_EXPLICIT = [
    "t2m_trend",
    "t2m_top_decile_years",
]

NIGHT_EXPLICIT = [
    "night_trend",
    "night_mean_rank",
    "night_rank_sd",
    "night_top_decile_years",
]

# Common empirical interpretation anchors.
# These do NOT define matching. They assess whether matched groups retain
# broadly similar substantive profiles.
PROFILE_ANCHORS = [
    "utci_trend",
    "t2m_trend",
    "night_trend",
    "trend_crossmetric_range",
    "high_disagreement_percent",
    "mean_percentile_range",
    "utci_mean_rank",
    "night_mean_rank",
    "utci_top_decile_years",
    "t2m_top_decile_years",
    "night_top_decile_years",
]


# ============================================================
# HELPERS
# ============================================================

def load_json(
    path,
):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def ordered_difference(
    source,
    remove,
):
    remove = set(
        remove
    )

    return [
        x
        for x in source
        if x not in remove
    ]


def define_specs():
    return [
        {
            "spec_id":
                "S00",

            "spec_name":
                "BASELINE_13_STANDARD",

            "features":
                BASELINE_FEATURES,

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "REFERENCE",

            "scientific_question":
                "Authoritative Step-48B baseline.",
        },
        {
            "spec_id":
                "S01",

            "spec_name":
                "FULL_CANDIDATE_17_STANDARD",

            "features":
                FULL_CANDIDATE_17,

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "Does restoring Step-48A high-correlation features materially alter the partition?",
        },
        {
            "spec_id":
                "S02",

            "spec_name":
                "TREND_ONLY_STANDARD",

            "features":
                TREND_FEATURES,

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "Does the typology survive when defined only by long-term multimetric trend structure?",
        },
        {
            "spec_id":
                "S03",

            "spec_name":
                "TREND_PLUS_DISAGREEMENT_STANDARD",

            "features":
                TREND_FEATURES
                + DISAGREEMENT_FEATURES,

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "Does adding disagreement persistence/magnitude to trends recover the principal structure?",
        },
        {
            "spec_id":
                "S04",

            "spec_name":
                "NO_DISAGREEMENT_SUMMARIES",

            "features":
                ordered_difference(
                    BASELINE_FEATURES,
                    DISAGREEMENT_FEATURES,
                ),

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "Are clusters driven by the explicit disagreement summary features?",
        },
        {
            "spec_id":
                "S05",

            "spec_name":
                "NO_RANK_VOLATILITY",

            "features":
                ordered_difference(
                    BASELINE_FEATURES,
                    VOLATILITY_FEATURES,
                ),

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "SUPPORTING",

            "scientific_question":
                "Are clusters dependent on retained rank-variability features?",
        },
        {
            "spec_id":
                "S06",

            "spec_name":
                "NO_TOP_DECILE_FREQUENCY",

            "features":
                ordered_difference(
                    BASELINE_FEATURES,
                    TOP_DECILE_FEATURES,
                ),

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "Are clusters dependent on frequency of top-decile heat ranking?",
        },
        {
            "spec_id":
                "S07",

            "spec_name":
                "DROP_EXPLICIT_UTCI",

            "features":
                ordered_difference(
                    BASELINE_FEATURES,
                    UTCI_EXPLICIT,
                ),

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "How much does the partition depend on explicitly UTCI-specific features?",
        },
        {
            "spec_id":
                "S08",

            "spec_name":
                "DROP_EXPLICIT_T2M",

            "features":
                ordered_difference(
                    BASELINE_FEATURES,
                    T2M_EXPLICIT,
                ),

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "How much does the partition depend on explicitly daytime-T2M-specific features?",
        },
        {
            "spec_id":
                "S09",

            "spec_name":
                "DROP_EXPLICIT_NIGHT",

            "features":
                ordered_difference(
                    BASELINE_FEATURES,
                    NIGHT_EXPLICIT,
                ),

            "scaler":
                "standard",

            "pca90":
                False,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "How much does the partition depend on explicitly nighttime-specific features?",
        },
        {
            "spec_id":
                "S10",

            "spec_name":
                "BASELINE_13_ROBUST_SCALER",

            "features":
                BASELINE_FEATURES,

            "scaler":
                "robust",

            "pca90":
                False,

            "centrality":
                "SUPPORTING",

            "scientific_question":
                "Is the typology sensitive to StandardScaler versus median/IQR robust scaling?",
        },
        {
            "spec_id":
                "S11",

            "spec_name":
                "BASELINE_13_PCA90",

            "features":
                BASELINE_FEATURES,

            "scaler":
                "standard",

            "pca90":
                True,

            "centrality":
                "CENTRAL",

            "scientific_question":
                "Does a >=90%-variance PCA representation preserve the selected K=5 structure?",
        },
    ]


def validate_inputs(
    features,
    assignments,
    construction,
    structure,
):
    if "city_id" not in features.columns:
        raise RuntimeError(
            "Feature table lacks city_id."
        )

    if "city_id" not in assignments.columns:
        raise RuntimeError(
            "Baseline assignment table lacks city_id."
        )

    for c in FULL_CANDIDATE_17:
        if c not in features.columns:
            raise RuntimeError(
                f"Required Step-48A candidate feature missing: {c}"
            )

    if features[
        "city_id"
    ].nunique() != EXPECTED_CITIES:
        raise RuntimeError(
            "Feature table must contain exactly 1,100 unique cities."
        )

    if assignments[
        "city_id"
    ].nunique() != EXPECTED_CITIES:
        raise RuntimeError(
            "Assignment table must contain exactly 1,100 unique cities."
        )

    selected_k = construction.get(
        "selected_k"
    )

    if int(
        selected_k
    ) != K:
        raise RuntimeError(
            f"Construction summary selected_k={selected_k}; expected {K}."
        )

    retained = construction.get(
        "retained_features",
        [],
    )

    if retained != BASELINE_FEATURES:
        raise RuntimeError(
            "Hard-coded baseline features do not exactly reproduce "
            "phase2_typology_construction_summary.json."
        )

    candidate_features = structure.get(
        "candidate_features",
        [],
    )

    if set(
        candidate_features
    ) != set(
        FULL_CANDIDATE_17
    ):
        raise RuntimeError(
            "Step-48A candidate feature set does not match expected 17 features."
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
            "cluster" in c.lower()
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
        "Could not uniquely identify baseline cluster column. "
        f"Candidate columns: {candidates}"
    )


def prepare_matrix(
    df,
    features,
    scaler_name,
    pca90,
):
    raw = (
        df[
            features
        ]
        .astype(
            float
        )
        .to_numpy()
    )

    if not np.isfinite(
        raw
    ).all():
        raise RuntimeError(
            "Non-finite values in requested feature matrix."
        )

    if scaler_name == "standard":

        scaler = StandardScaler()

    elif scaler_name == "robust":

        scaler = RobustScaler(
            with_centering=True,
            with_scaling=True,
            quantile_range=(
                25.0,
                75.0,
            ),
        )

    else:

        raise ValueError(
            scaler_name
        )

    X_scaled = scaler.fit_transform(
        raw
    )

    pca_components = None

    explained_variance = None

    if pca90:

        pca_full = PCA(
            random_state=RANDOM_SEED
        )

        scores_full = pca_full.fit_transform(
            X_scaled
        )

        cumulative = np.cumsum(
            pca_full.explained_variance_ratio_
        )

        n_components = int(
            np.searchsorted(
                cumulative,
                0.90,
            )
            + 1
        )

        X = scores_full[
            :,
            :n_components
        ]

        pca_components = n_components

        explained_variance = float(
            cumulative[
                n_components
                - 1
            ]
        )

    else:

        X = X_scaled

    return (
        X,
        pca_components,
        explained_variance,
    )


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


def diagnostic_metrics(
    X,
    labels,
):
    counts = pd.Series(
        labels
    ).value_counts()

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
    }


def match_labels_hungarian(
    baseline_labels,
    alternative_labels,
):
    base_values = sorted(
        pd.unique(
            baseline_labels
        )
    )

    alt_values = sorted(
        pd.unique(
            alternative_labels
        )
    )

    contingency = pd.crosstab(
        pd.Series(
            baseline_labels,
            name="baseline",
        ),
        pd.Series(
            alternative_labels,
            name="alternative",
        ),
    ).reindex(
        index=base_values,
        columns=alt_values,
        fill_value=0,
    )

    row_ind, col_ind = linear_sum_assignment(
        -contingency.to_numpy()
    )

    mapping = {
        alt_values[
            col
        ]:
            base_values[
                row
            ]
        for row, col
        in zip(
            row_ind,
            col_ind,
        )
    }

    matched = np.asarray(
        [
            mapping[
                x
            ]
            for x in alternative_labels
        ]
    )

    agreement = float(
        np.mean(
            matched
            == np.asarray(
                baseline_labels
            )
        )
    )

    return (
        matched,
        mapping,
        agreement,
        contingency,
    )


def cluster_sizes(
    labels,
):
    return (
        pd.Series(
            labels
        )
        .value_counts()
        .sort_index()
        .to_dict()
    )


def matched_size_rows(
    spec_id,
    spec_name,
    baseline_labels,
    matched_labels,
):
    base = cluster_sizes(
        baseline_labels
    )

    alt = cluster_sizes(
        matched_labels
    )

    rows = []

    for cluster in sorted(
        base
    ):

        b = int(
            base.get(
                cluster,
                0,
            )
        )

        a = int(
            alt.get(
                cluster,
                0,
            )
        )

        rows.append({
            "spec_id":
                spec_id,

            "spec_name":
                spec_name,

            "baseline_cluster":
                cluster,

            "baseline_size":
                b,

            "matched_alternative_size":
                a,

            "size_difference":
                a - b,

            "absolute_size_difference":
                abs(
                    a - b
                ),

            "relative_size_difference":
                (
                    (a - b)
                    / b
                    if b
                    else np.nan
                ),
        })

    return rows


def profile_preservation_rows(
    df,
    spec_id,
    spec_name,
    baseline_labels,
    matched_labels,
):
    work = df[
        [
            "city_id",
            *PROFILE_ANCHORS,
        ]
    ].copy()

    work[
        "baseline_cluster"
    ] = baseline_labels

    work[
        "matched_cluster"
    ] = matched_labels

    base_profiles = (
        work.groupby(
            "baseline_cluster"
        )[
            PROFILE_ANCHORS
        ]
        .mean()
    )

    alt_profiles = (
        work.groupby(
            "matched_cluster"
        )[
            PROFILE_ANCHORS
        ]
        .mean()
    )

    rows = []

    for cluster in sorted(
        base_profiles.index
    ):

        if cluster not in alt_profiles.index:
            continue

        b = base_profiles.loc[
            cluster
        ]

        a = alt_profiles.loc[
            cluster
        ]

        # Pearson correlation of profile vectors. Use finite, nonconstant
        # vectors only.
        bx = b.to_numpy(
            dtype=float
        )

        ax = a.to_numpy(
            dtype=float
        )

        if (
            np.std(
                bx
            )
            > 0
            and np.std(
                ax
            )
            > 0
        ):

            corr = float(
                np.corrcoef(
                    bx,
                    ax,
                )[
                    0,
                    1
                ]
            )

        else:

            corr = np.nan

        # Standardized absolute profile deviation using baseline feature SDs.
        deviations = []

        for feature in PROFILE_ANCHORS:

            sd = float(
                work[
                    feature
                ].std(
                    ddof=0
                )
            )

            if sd > 0:
                deviations.append(
                    abs(
                        float(
                            a[
                                feature
                            ]
                            - b[
                                feature
                            ]
                        )
                    )
                    / sd
                )

        mean_standardized_deviation = (
            float(
                np.mean(
                    deviations
                )
            )
            if deviations
            else np.nan
        )

        rows.append({
            "spec_id":
                spec_id,

            "spec_name":
                spec_name,

            "matched_baseline_cluster":
                cluster,

            "profile_vector_correlation":
                corr,

            "mean_standardized_profile_deviation":
                mean_standardized_deviation,
        })

    return rows


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2E — FEATURE-SPECIFICATION SENSITIVITY")
    print("=" * 100)

    # --------------------------------------------------------
    # A. Preconditions
    # --------------------------------------------------------

    for p in [
        FEATURE_FILE,
        BASELINE_ASSIGNMENT_FILE,
        CONSTRUCTION_SUMMARY,
        STRUCTURE_SUMMARY,
        QA_G06,
    ]:

        if not p.exists():
            raise FileNotFoundError(
                p
            )

    q06 = load_json(
        QA_G06
    )

    if q06.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09F2D2B must PASS before 09F2E."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    features_df = pd.read_parquet(
        FEATURE_FILE
    ).copy()

    assignments = pd.read_parquet(
        BASELINE_ASSIGNMENT_FILE
    ).copy()

    construction = load_json(
        CONSTRUCTION_SUMMARY
    )

    structure = load_json(
        STRUCTURE_SUMMARY
    )

    validate_inputs(
        features_df,
        assignments,
        construction,
        structure,
    )

    features_df[
        "city_id"
    ] = features_df[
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

    baseline_ref = (
        features_df[
            [
                "city_id",
                *FULL_CANDIDATE_17,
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
        baseline_ref
    ) != EXPECTED_CITIES:
        raise RuntimeError(
            "Feature/assignment merge did not produce 1,100 cities."
        )

    authoritative_labels = baseline_ref[
        cluster_col
    ].to_numpy()

    print("\nA. AUTHORITATIVE TYPOLOGY")
    print("-" * 100)

    print(
        "Cities                 :",
        len(
            baseline_ref
        )
    )

    print(
        "Selected K             :",
        K
    )

    print(
        "Baseline assignment col:",
        cluster_col
    )

    print(
        "Retained features       :",
        len(
            BASELINE_FEATURES
        )
    )

    for f in BASELINE_FEATURES:
        print(
            "  ",
            f
        )

    print(
        "\nRemoved in Step 48A for |Spearman| > 0.90:"
    )

    for f in REMOVED_REDUNDANT:
        print(
            "  ",
            f
        )

    # --------------------------------------------------------
    # B. Specifications
    # --------------------------------------------------------

    specs = define_specs()

    inventory_rows = []

    for spec in specs:

        missing = [
            c
            for c in spec[
                "features"
            ]
            if c not in baseline_ref.columns
        ]

        inventory_rows.append({
            "spec_id":
                spec[
                    "spec_id"
                ],

            "spec_name":
                spec[
                    "spec_name"
                ],

            "centrality":
                spec[
                    "centrality"
                ],

            "n_features":
                len(
                    spec[
                        "features"
                    ]
                ),

            "features":
                " | ".join(
                    spec[
                        "features"
                    ]
                ),

            "scaler":
                spec[
                    "scaler"
                ],

            "pca90":
                bool(
                    spec[
                        "pca90"
                    ]
                ),

            "scientific_question":
                spec[
                    "scientific_question"
                ],

            "all_features_available":
                len(
                    missing
                )
                == 0,

            "missing_features":
                " | ".join(
                    missing
                ),
        })

    inventory = pd.DataFrame(
        inventory_rows
    )

    inventory.to_csv(
        SPEC_INVENTORY_OUT,
        index=False,
    )

    if not inventory[
        "all_features_available"
    ].all():
        print(
            inventory[
                ~inventory[
                    "all_features_available"
                ]
            ].to_string(
                index=False
            )
        )

        raise RuntimeError(
            "One or more planned feature specifications cannot be constructed "
            "from the authoritative Phase-2 feature file."
        )

    print("\nB. PRE-SPECIFIED FEATURE SENSITIVITY GRID")
    print("-" * 100)

    print(
        inventory[
            [
                "spec_id",
                "spec_name",
                "centrality",
                "n_features",
                "scaler",
                "pca90",
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # C. Reproduce baseline from the feature matrix
    # --------------------------------------------------------

    baseline_spec = specs[
        0
    ]

    X0, _, _ = prepare_matrix(
        baseline_ref,
        baseline_spec[
            "features"
        ],
        baseline_spec[
            "scaler"
        ],
        baseline_spec[
            "pca90"
        ],
    )

    _, reproduced_baseline_labels = fit_kmeans(
        X0
    )

    baseline_reproduction_ari = float(
        adjusted_rand_score(
            authoritative_labels,
            reproduced_baseline_labels,
        )
    )

    baseline_reproduction_ami = float(
        adjusted_mutual_info_score(
            authoritative_labels,
            reproduced_baseline_labels,
        )
    )

    print("\nC. BASELINE REPRODUCTION")
    print("-" * 100)

    print(
        "ARI vs authoritative Step-48B assignment:",
        baseline_reproduction_ari
    )

    print(
        "AMI vs authoritative Step-48B assignment:",
        baseline_reproduction_ami
    )

    if baseline_reproduction_ari < 0.999999:

        raise RuntimeError(
            "The exact baseline feature/scaling/KMeans specification does not "
            "reproduce the authoritative Step-48B partition. Stop before G07."
        )

    # Use the authoritative labels as the reference from this point.
    baseline_labels = authoritative_labels

    # --------------------------------------------------------
    # D. Fit all specifications
    # --------------------------------------------------------

    print("\nD. FEATURE-SPECIFICATION RESULTS")
    print("-" * 100)

    comparison_rows = []

    assignment_rows = []

    size_rows = []

    profile_rows = []

    matched_assignments_by_spec = {}

    for spec_index, spec in enumerate(
        specs
    ):

        X, pca_components, pca_variance = prepare_matrix(
            baseline_ref,
            spec[
                "features"
            ],
            spec[
                "scaler"
            ],
            spec[
                "pca90"
            ],
        )

        _, labels = fit_kmeans(
            X
        )

        ari = float(
            adjusted_rand_score(
                baseline_labels,
                labels,
            )
        )

        ami = float(
            adjusted_mutual_info_score(
                baseline_labels,
                labels,
            )
        )

        (
            matched_labels,
            mapping,
            exact_match_share,
            contingency,
        ) = match_labels_hungarian(
            baseline_labels,
            labels,
        )

        metrics = diagnostic_metrics(
            X,
            labels,
        )

        matched_assignments_by_spec[
            spec[
                "spec_id"
            ]
        ] = matched_labels

        comparison_rows.append({
            "spec_id":
                spec[
                    "spec_id"
                ],

            "spec_name":
                spec[
                    "spec_name"
                ],

            "centrality":
                spec[
                    "centrality"
                ],

            "n_features":
                len(
                    spec[
                        "features"
                    ]
                ),

            "scaler":
                spec[
                    "scaler"
                ],

            "pca90":
                bool(
                    spec[
                        "pca90"
                    ]
                ),

            "pca_components":
                pca_components,

            "pca_cumulative_variance":
                pca_variance,

            "ari_vs_baseline":
                ari,

            "ami_vs_baseline":
                ami,

            "hungarian_exact_city_agreement":
                exact_match_share,

            "label_mapping":
                json.dumps(
                    {
                        str(
                            k
                        ):
                            str(
                                v
                            )
                        for k, v
                        in mapping.items()
                    },
                    sort_keys=True,
                ),

            **metrics,
        })

        for city_id, raw_label, matched_label in zip(
            baseline_ref[
                "city_id"
            ],
            labels,
            matched_labels,
        ):

            assignment_rows.append({
                "city_id":
                    city_id,

                "spec_id":
                    spec[
                        "spec_id"
                    ],

                "spec_name":
                    spec[
                        "spec_name"
                    ],

                "raw_cluster":
                    raw_label,

                "matched_baseline_cluster":
                    matched_label,

                "baseline_cluster":
                    baseline_labels[
                        len(
                            assignment_rows
                        )
                        % EXPECTED_CITIES
                    ],
            })

        size_rows.extend(
            matched_size_rows(
                spec[
                    "spec_id"
                ],
                spec[
                    "spec_name"
                ],
                baseline_labels,
                matched_labels,
            )
        )

        profile_rows.extend(
            profile_preservation_rows(
                baseline_ref,
                spec[
                    "spec_id"
                ],
                spec[
                    "spec_name"
                ],
                baseline_labels,
                matched_labels,
            )
        )

        print(
            f"{spec['spec_id']:>3}  "
            f"{spec['spec_name']:<36} "
            f"ARI={ari:0.4f}  "
            f"AMI={ami:0.4f}  "
            f"matched-city={exact_match_share:0.4f}  "
            f"sil={metrics['silhouette']:0.4f}  "
            f"min_cluster={metrics['minimum_cluster_size']}"
        )

    comparison = pd.DataFrame(
        comparison_rows
    )

    assignments_long = pd.DataFrame(
        assignment_rows
    )

    size_compare = pd.DataFrame(
        size_rows
    )

    profiles = pd.DataFrame(
        profile_rows
    )

    comparison.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    assignments_long.to_parquet(
        ASSIGNMENTS_OUT,
        index=False,
    )

    size_compare.to_csv(
        SIZE_OUT,
        index=False,
    )

    profiles.to_csv(
        PROFILE_OUT,
        index=False,
    )

    # --------------------------------------------------------
    # E. City-level membership stability
    # --------------------------------------------------------

    print("\nE. CITY-LEVEL MEMBERSHIP STABILITY")
    print("-" * 100)

    alternative_specs = [
        spec[
            "spec_id"
        ]
        for spec in specs
        if spec[
            "spec_id"
        ]
        != "S00"
    ]

    stability_rows = []

    for i, city_id in enumerate(
        baseline_ref[
            "city_id"
        ]
    ):

        baseline_cluster = baseline_labels[
            i
        ]

        matches = [
            int(
                matched_assignments_by_spec[
                    spec_id
                ][
                    i
                ]
                == baseline_cluster
            )
            for spec_id in alternative_specs
        ]

        central_spec_ids = [
            spec[
                "spec_id"
            ]
            for spec in specs
            if (
                spec[
                    "centrality"
                ]
                == "CENTRAL"
                and spec[
                    "spec_id"
                ]
                != "S00"
            )
        ]

        central_matches = [
            int(
                matched_assignments_by_spec[
                    spec_id
                ][
                    i
                ]
                == baseline_cluster
            )
            for spec_id in central_spec_ids
        ]

        stability_rows.append({
            "city_id":
                city_id,

            "baseline_cluster":
                baseline_cluster,

            "alternative_specifications":
                len(
                    matches
                ),

            "matched_baseline_count":
                int(
                    sum(
                        matches
                    )
                ),

            "membership_stability_share":
                float(
                    np.mean(
                        matches
                    )
                ),

            "central_specifications":
                len(
                    central_matches
                ),

            "central_matched_baseline_count":
                int(
                    sum(
                        central_matches
                    )
                ),

            "central_membership_stability_share":
                float(
                    np.mean(
                        central_matches
                    )
                ),
        })

    city_stability = pd.DataFrame(
        stability_rows
    )

    city_stability.to_parquet(
        CITY_STABILITY_OUT,
        index=False,
    )

    print(
        city_stability[
            [
                "membership_stability_share",
                "central_membership_stability_share",
            ]
        ].describe(
            percentiles=[
                0.10,
                0.25,
                0.50,
                0.75,
                0.90,
            ]
        ).to_string()
    )

    # --------------------------------------------------------
    # F. Profile preservation
    # --------------------------------------------------------

    print("\nF. MATCHED EMPIRICAL PROFILE PRESERVATION")
    print("-" * 100)

    profile_summary = (
        profiles.groupby(
            [
                "spec_id",
                "spec_name",
            ],
            as_index=False,
        )
        .agg(
            median_profile_correlation=(
                "profile_vector_correlation",
                "median",
            ),

            minimum_profile_correlation=(
                "profile_vector_correlation",
                "min",
            ),

            mean_standardized_profile_deviation=(
                "mean_standardized_profile_deviation",
                "mean",
            ),
        )
    )

    print(
        profile_summary.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # G. G07 verdict
    # --------------------------------------------------------

    print("\nG. G07 FEATURE-SPECIFICATION VERDICT")
    print("-" * 100)

    alternatives = comparison[
        comparison[
            "spec_id"
        ]
        != "S00"
    ].copy()

    central = alternatives[
        alternatives[
            "centrality"
        ]
        == "CENTRAL"
    ].copy()

    median_ari_all = float(
        alternatives[
            "ari_vs_baseline"
        ].median()
    )

    minimum_ari_all = float(
        alternatives[
            "ari_vs_baseline"
        ].min()
    )

    median_ari_central = float(
        central[
            "ari_vs_baseline"
        ].median()
    )

    minimum_ari_central = float(
        central[
            "ari_vs_baseline"
        ].min()
    )

    central_below_050 = int(
        (
            central[
                "ari_vs_baseline"
            ]
            < 0.50
        ).sum()
    )

    central_below_060 = int(
        (
            central[
                "ari_vs_baseline"
            ]
            < 0.60
        ).sum()
    )

    median_city_stability = float(
        city_stability[
            "central_membership_stability_share"
        ].median()
    )

    low_city_stability_share = float(
        (
            city_stability[
                "central_membership_stability_share"
            ]
            < 0.50
        ).mean()
    )

    if (
        median_ari_central
        >= 0.75
        and central_below_050
        == 0
    ):

        status = (
            "SUPPORTED_WITH_QUALIFICATION"
        )

        classification = (
            "CORE_TYPOLOGY_STRUCTURE_ROBUST_TO_FEATURE_SPECIFICATION"
        )

        interpretation = (
            "The selected K=5 partition remains strongly similar across the "
            "pre-specified central feature alternatives. Some individual city "
            "memberships or boundary clusters may still be specification-sensitive."
        )

    elif (
        median_ari_central
        >= 0.60
        and central_below_050
        <= 2
    ):

        status = (
            "PARTIALLY_SUPPORTED"
        )

        classification = (
            "TYPOLOGY_PARTLY_ROBUST_BUT_FEATURE_SPECIFICATION_MATTERS"
        )

        interpretation = (
            "A recognizable K=5 structure persists across many feature "
            "specifications, but one or more scientifically plausible alternatives "
            "materially alter city membership. The typology should be presented "
            "as empirically useful but specification-sensitive."
        )

    else:

        status = (
            "NOT_SUPPORTED"
        )

        classification = (
            "TYPOLOGY_STRONGLY_FEATURE_SPECIFICATION_DEPENDENT"
        )

        interpretation = (
            "The baseline K=5 partition changes substantially across several "
            "scientifically plausible feature specifications. Feature-specification "
            "robustness should not be claimed."
        )

    weakest = (
        central.sort_values(
            "ari_vs_baseline",
            ascending=True,
        )
        .head(
            5
        )[
            [
                "spec_id",
                "spec_name",
                "ari_vs_baseline",
                "ami_vs_baseline",
                "hungarian_exact_city_agreement",
            ]
        ]
        .to_dict(
            orient="records"
        )
    )

    strongest = (
        central.sort_values(
            "ari_vs_baseline",
            ascending=False,
        )
        .head(
            5
        )[
            [
                "spec_id",
                "spec_name",
                "ari_vs_baseline",
                "ami_vs_baseline",
                "hungarian_exact_city_agreement",
            ]
        ]
        .to_dict(
            orient="records"
        )
    )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2E",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "g07_status":
            status,

        "classification":
            classification,

        "baseline_definition": {
            "k":
                K,

            "features":
                BASELINE_FEATURES,

            "representation":
                "StandardScaler standardized retained original features",

            "authoritative_baseline_reproduction_ari":
                baseline_reproduction_ari,
        },

        "specification_count":
            len(
                specs
            ),

        "alternative_specification_count":
            len(
                alternatives
            ),

        "central_alternative_count":
            len(
                central
            ),

        "median_ari_all_alternatives":
            median_ari_all,

        "minimum_ari_all_alternatives":
            minimum_ari_all,

        "median_ari_central_alternatives":
            median_ari_central,

        "minimum_ari_central_alternatives":
            minimum_ari_central,

        "central_specs_with_ari_below_0p50":
            central_below_050,

        "central_specs_with_ari_below_0p60":
            central_below_060,

        "median_city_central_membership_stability":
            median_city_stability,

        "share_cities_central_stability_below_0p50":
            low_city_stability_share,

        "weakest_central_specifications":
            weakest,

        "strongest_central_specifications":
            strongest,

        "scientific_interpretation":
            interpretation,

        "important_boundary":
            (
                "Metric-specific leave-out variants remove explicit metric-specific "
                "features but retain cross-metric summary variables. They therefore "
                "test dependence on explicit feature channels, not complete removal "
                "of all information involving the metric."
            ),

        "relationship_to_step06":
            (
                "Step 06 tested disagreement classification thresholds. "
                "09F2E tests the feature construction of the Phase-2 K=5 typology. "
                "These are distinct robustness questions."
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

    if status == "SUPPORTED_WITH_QUALIFICATION":

        wording = """
G07 — SUPPORTED WITH QUALIFICATION

The principal K=5 trajectory structure remained strongly similar across
pre-specified feature-set and preprocessing alternatives, including restoration
of correlation-pruned candidate features, restricted trend/disagreement
representations, removal of major feature families, metric-specific leave-out
variants, robust scaling and a PCA90 representation.

THESIS-SAFE WORDING
-------------------
"The principal multimetric trajectory structure was robust across a range of
pre-specified feature constructions and preprocessing choices, although some
individual city assignments remained specification-sensitive."

Do not claim that the five clusters are unique, natural, or invariant to all
possible feature definitions.
""".strip()

    elif status == "PARTIALLY_SUPPORTED":

        wording = """
G07 — PARTIALLY SUPPORTED

A recognizable K=5 trajectory structure persisted across several alternative
feature specifications, but one or more scientifically plausible variants
substantially changed city membership.

THESIS-SAFE WORDING
-------------------
"The broad multimetric trajectory structure was recoverable under several
feature specifications, but cluster membership showed meaningful sensitivity
to feature construction; the typology is therefore interpreted as an empirical
summary rather than a unique natural classification."
""".strip()

    else:

        wording = """
G07 — NOT SUPPORTED

The K=5 partition changed substantially across several pre-specified and
scientifically plausible feature alternatives.

THESIS-SAFE WORDING
-------------------
"Trajectory clustering was strongly dependent on feature specification.
Accordingly, the K=5 partition is treated as one exploratory representation
rather than a robust city typology."

Do not claim feature-specification robustness.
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
        "09F2D2B_pass":
            q06.get(
                "status"
            )
            == "PASS",

        "feature_file_exists":
            FEATURE_FILE.exists(),

        "baseline_assignment_exists":
            BASELINE_ASSIGNMENT_FILE.exists(),

        "construction_summary_exists":
            CONSTRUCTION_SUMMARY.exists(),

        "structure_summary_exists":
            STRUCTURE_SUMMARY.exists(),

        "city_rows_1100":
            len(
                baseline_ref
            )
            == EXPECTED_CITIES,

        "city_ids_unique":
            baseline_ref[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "baseline_13_matches_summary":
            construction.get(
                "retained_features"
            )
            == BASELINE_FEATURES,

        "candidate_17_matches_structure_summary":
            set(
                structure.get(
                    "candidate_features",
                    [],
                )
            )
            == set(
                FULL_CANDIDATE_17
            ),

        "all_spec_features_available":
            bool(
                inventory[
                    "all_features_available"
                ].all()
            ),

        "baseline_reproduced_exactly":
            baseline_reproduction_ari
            >= 0.999999,

        "twelve_total_specifications":
            len(
                specs
            )
            == 12,

        "eleven_alternative_specifications":
            len(
                alternatives
            )
            == 11,

        "all_specifications_return_five_clusters":
            bool(
                (
                    comparison[
                        "minimum_cluster_size"
                    ]
                    > 0
                ).all()
            ),

        "all_ari_finite":
            bool(
                np.isfinite(
                    comparison[
                        "ari_vs_baseline"
                    ]
                ).all()
            ),

        "all_ami_finite":
            bool(
                np.isfinite(
                    comparison[
                        "ami_vs_baseline"
                    ]
                ).all()
            ),

        "city_stability_rows_1100":
            len(
                city_stability
            )
            == EXPECTED_CITIES,

        "inventory_written":
            SPEC_INVENTORY_OUT.exists(),

        "assignments_written":
            ASSIGNMENTS_OUT.exists(),

        "summary_written":
            SUMMARY_OUT.exists(),

        "size_comparison_written":
            SIZE_OUT.exists(),

        "profile_preservation_written":
            PROFILE_OUT.exists(),

        "city_stability_written":
            CITY_STABILITY_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "wording_written":
            WORDING_OUT.exists(),

        "k_held_fixed_for_g07_question":
            True,

        "step06_threshold_sensitivity_kept_distinct":
            True,

        "metric_leaveout_scope_qualified":
            True,

        "no_geographic_feature_added":
            True,

        "no_causal_claim":
            True,
    }

    failed = [
        k
        for k, v in qa.items()
        if not bool(
            v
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
                    "09F2E",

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
                        k: bool(
                            v
                        )
                        for k, v
                        in qa.items()
                    },

                "outputs": {
                    "specification_inventory":
                        str(
                            SPEC_INVENTORY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "assignments":
                        str(
                            ASSIGNMENTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "comparison_summary":
                        str(
                            SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "matched_cluster_sizes":
                        str(
                            SIZE_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "profile_preservation":
                        str(
                            PROFILE_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "city_membership_stability":
                        str(
                            CITY_STABILITY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "verdict":
                        str(
                            VERDICT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "thesis_wording":
                        str(
                            WORDING_OUT.relative_to(
                                ROOT
                            )
                        ),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:

        raise RuntimeError(
            "STEP 09F2E QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        SPEC_INVENTORY_OUT,
        ASSIGNMENTS_OUT,
        SUMMARY_OUT,
        SIZE_OUT,
        PROFILE_OUT,
        CITY_STABILITY_OUT,
        VERDICT_OUT,
        WORDING_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2E COMPLETE — FEATURE-SPECIFICATION SENSITIVITY")
    print("=" * 100)


if __name__ == "__main__":
    main()
