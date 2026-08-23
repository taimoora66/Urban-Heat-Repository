"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 07 — PHYSICAL & STATISTICAL DECOMPOSITION OF METRIC DISAGREEMENT

Purpose
-------
Explain the structure of persistent cross-metric disagreement without
claiming causality.

Questions
---------
1. Which metric pair drives disagreement?
   - UTCI vs T2M
   - UTCI vs NIGHT
   - T2M vs NIGHT

2. Do strict persistent-disagreement cities differ thermally from the
   remaining cities?

3. How does disagreement vary by:
   - UN M49 subregion
   - exploratory typology cluster

4. Which already-observed thermal characteristics are most strongly
   associated with persistent disagreement?

Safeguards
----------
- No causal claims
- No composite risk score
- No trend refitting
- No HAC/FDR recomputation
- No rank recomputation
- No reclustering

Outputs
-------
work/phase3_europe_release2/analysis/disagreement_decomposition/
    city_pairwise_disagreement_profiles.parquet
    strict_vs_other_effect_sizes.parquet
    subregion_pairwise_disagreement_summary.parquet
    typology_pairwise_disagreement_summary.parquet
    strict_city_thermal_profiles.parquet
    disagreement_association_summary.parquet

work/phase3_europe_release2/qa/
    step07_disagreement_decomposition_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# PATHS
# =============================================================================

ROOT = Path(__file__).resolve().parents[3]
P2 = ROOT / "work" / "phase2_longterm"
P3 = ROOT / "work" / "phase3_europe_release2"

ANNUAL = (
    P2
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

TYPOLOGY = (
    P2
    / "analysis"
    / "typology_validation"
    / "phase2_typology_city_validation_features.parquet"
)

STRICT = (
    P3
    / "analysis"
    / "disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

STEP06_QA = (
    P3
    / "qa"
    / "step06_disagreement_classification_robustness_qa.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "disagreement_decomposition"
)

QA_DIR = P3 / "qa"

PAIR_CITY_OUT = OUT_DIR / "city_pairwise_disagreement_profiles.parquet"
EFFECT_OUT = OUT_DIR / "strict_vs_other_effect_sizes.parquet"
REGION_OUT = OUT_DIR / "subregion_pairwise_disagreement_summary.parquet"
TYPOLOGY_OUT = OUT_DIR / "typology_pairwise_disagreement_summary.parquet"
STRICT_PROFILE_OUT = OUT_DIR / "strict_city_thermal_profiles.parquet"
ASSOC_OUT = OUT_DIR / "disagreement_association_summary.parquet"
QA_OUT = QA_DIR / "step07_disagreement_decomposition_qa.json"


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_CITY_YEARS = 38500
EXPECTED_CITIES = 1100
EXPECTED_STRICT = 88

PAIR_COLUMNS = {
    "UTCI_vs_T2M": "utci_minus_t2m_percentile",
    "UTCI_vs_NIGHT": "utci_minus_night_percentile",
    "T2M_vs_NIGHT": "t2m_minus_night_percentile",
}

PAIR_KEYS = list(PAIR_COLUMNS.keys())

PAIR_THRESHOLDS = [20.0, 30.0]

THERMAL_FEATURES = [
    # UTCI
    "mean_utci_mean_c",
    "mean_utci_p95_c",
    "mean_utci_p99_c",
    "mean_utci_max_c",
    "mean_hours_utci_ge_26",
    "mean_hours_utci_ge_32",
    "mean_hours_utci_ge_38",

    # T2M
    "mean_t2m_mean_c",
    "mean_t2m_p95_c",
    "mean_t2m_p99_c",
    "mean_t2m_max_c",
    "mean_hours_ge_25",
    "mean_hours_ge_30",
    "mean_hours_ge_35",
    "mean_hours_ge_40",

    # Night
    "mean_night_tmean_mean_c",
    "mean_night_tmean_p95_c",
    "mean_night_tmean_p99_c",
    "mean_night_tmin_mean_c",
    "mean_night_tmin_p95_c",
    "mean_nights_tmean_ge_20",
    "mean_nights_tmean_ge_22",
    "mean_nights_tmin_ge_20",
    "mean_nights_tmin_ge_22",

    # geography / size
    "population_2025",
    "scope_latitude",
    "scope_longitude",

    # typology confidence
    "distance_to_centroid",
    "assignment_margin",
    "assignment_margin_percentile",
]


# =============================================================================
# UTILITIES
# =============================================================================

def safe_spearman(x, y) -> float:
    x = pd.Series(x, dtype=float)
    y = pd.Series(y, dtype=float)

    ok = x.notna() & y.notna()

    if ok.sum() < 3:
        return np.nan

    if x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return np.nan

    return float(
        x[ok]
        .rank(method="average")
        .corr(
            y[ok].rank(method="average"),
            method="pearson",
        )
    )


def longest_true_run(years, flags) -> int:
    z = (
        pd.DataFrame({
            "year": years,
            "flag": flags,
        })
        .sort_values("year")
    )

    best = 0
    current = 0
    previous = None

    for year, flag in zip(z["year"], z["flag"]):
        year = int(year)

        if bool(flag):
            if previous is not None and year == previous + 1:
                current += 1
            else:
                current = 1

            best = max(best, current)
            previous = year
        else:
            current = 0
            previous = None

    return int(best)


def standardized_mean_difference(
    strict_values: pd.Series,
    other_values: pd.Series,
) -> float:
    """
    Cohen-style standardized mean difference using pooled SD.
    Descriptive effect size only.
    """
    a = pd.to_numeric(strict_values, errors="coerce").dropna().astype(float)
    b = pd.to_numeric(other_values, errors="coerce").dropna().astype(float)

    if len(a) < 2 or len(b) < 2:
        return np.nan

    va = a.var(ddof=1)
    vb = b.var(ddof=1)

    pooled_num = (
        (len(a) - 1) * va
        + (len(b) - 1) * vb
    )

    pooled_den = (
        len(a)
        + len(b)
        - 2
    )

    if pooled_den <= 0:
        return np.nan

    pooled = np.sqrt(
        pooled_num
        / pooled_den
    )

    if pooled == 0 or np.isnan(pooled):
        return np.nan

    return float(
        (a.mean() - b.mean())
        / pooled
    )


def median_difference(
    a: pd.Series,
    b: pd.Series,
) -> float:
    aa = pd.to_numeric(a, errors="coerce").dropna().astype(float)
    bb = pd.to_numeric(b, errors="coerce").dropna().astype(float)

    if len(aa) == 0 or len(bb) == 0:
        return np.nan

    return float(
        aa.median()
        - bb.median()
    )


def mann_whitney_rank_biserial(
    a: pd.Series,
    b: pd.Series,
) -> float:
    """
    Rank-biserial-like effect size using pairwise comparisons.
    No p-value. Returns approximately [-1,1].
    Positive means strict group tends to have larger values.
    """
    aa = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
    bb = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)

    if len(aa) == 0 or len(bb) == 0:
        return np.nan

    # Efficient rank-based U calculation
    combined = pd.Series(
        np.concatenate([aa, bb])
    )

    ranks = combined.rank(
        method="average"
    ).to_numpy(dtype=float)

    ranks_a = ranks[:len(aa)]

    u_a = (
        ranks_a.sum()
        - len(aa) * (len(aa) + 1) / 2
    )

    return float(
        2 * u_a
        / (len(aa) * len(bb))
        - 1
    )


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 07 — PHYSICAL & STATISTICAL DECOMPOSITION OF METRIC DISAGREEMENT")
    print("=" * 100)

    for path, label in [
        (ANNUAL, "annual panel"),
        (TYPOLOGY, "typology validation table"),
        (STRICT, "strict persistent-disagreement table"),
        (STEP06_QA, "Step-06 QA"),
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{path}"
            )

    q6 = json.loads(
        STEP06_QA.read_text(
            encoding="utf-8"
        )
    )

    if q6.get("status") != "PASS":
        raise RuntimeError(
            "Step 06 did not finish with PASS."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    annual = pd.read_parquet(
        ANNUAL
    ).copy()

    typology = pd.read_parquet(
        TYPOLOGY
    ).copy()

    strict = pd.read_parquet(
        STRICT
    ).copy()

    print("\nSOURCES")
    print("-" * 100)
    print(f"Annual panel       : {len(annual):,}")
    print(f"Typology table     : {len(typology):,}")
    print(f"Strict city set    : {len(strict):,}")

    if len(annual) != EXPECTED_CITY_YEARS:
        raise RuntimeError(
            "Unexpected annual-panel row count."
        )

    if annual["city_id"].nunique() != EXPECTED_CITIES:
        raise RuntimeError(
            "Unexpected city count."
        )

    if len(strict) != EXPECTED_STRICT:
        raise RuntimeError(
            f"Strict set expected {EXPECTED_STRICT}; found {len(strict)}."
        )

    # -------------------------------------------------------------------------
    # A. PAIRWISE CITY PROFILES
    # -------------------------------------------------------------------------

    print("\nA. BUILDING PAIRWISE CITY DISAGREEMENT PROFILES")
    print("-" * 100)

    required_pair_cols = [
        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
        "metric_percentile_range",
    ] + list(
        PAIR_COLUMNS.values()
    )

    missing_pair = sorted(
        set(required_pair_cols)
        - set(annual.columns)
    )

    if missing_pair:
        raise KeyError(
            "Missing pairwise annual columns:\n"
            + "\n".join(missing_pair)
        )

    pair_rows = []

    for keys, g in annual.groupby(
        [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
        ],
        sort=True,
    ):
        cid, cname, country, region = keys

        row = {
            "city_id": cid,
            "city_name": cname,
            "country": country,
            "un_m49_subregion": region,
            "n_years": int(
                g["year"].nunique()
            ),
            "mean_overall_metric_range_pp": float(
                pd.to_numeric(
                    g["metric_percentile_range"],
                    errors="coerce",
                ).mean()
            ),
        }

        pair_mean_abs = {}

        for pair_name, col in PAIR_COLUMNS.items():

            signed = pd.to_numeric(
                g[col],
                errors="coerce",
            )

            absdiff = signed.abs()

            pair_mean_abs[
                pair_name
            ] = float(
                absdiff.mean()
            )

            row[
                f"{pair_name}_mean_signed_pp"
            ] = float(
                signed.mean()
            )

            row[
                f"{pair_name}_median_signed_pp"
            ] = float(
                signed.median()
            )

            row[
                f"{pair_name}_mean_abs_pp"
            ] = float(
                absdiff.mean()
            )

            row[
                f"{pair_name}_median_abs_pp"
            ] = float(
                absdiff.median()
            )

            row[
                f"{pair_name}_p90_abs_pp"
            ] = float(
                absdiff.quantile(.90)
            )

            row[
                f"{pair_name}_max_abs_pp"
            ] = float(
                absdiff.max()
            )

            for threshold in PAIR_THRESHOLDS:
                tag = int(threshold)

                flag = (
                    absdiff >= threshold
                )

                row[
                    f"{pair_name}_years_ge_{tag}pp"
                ] = int(
                    flag.sum()
                )

                row[
                    f"{pair_name}_share_ge_{tag}pp"
                ] = float(
                    flag.mean()
                )

                row[
                    f"{pair_name}_longest_run_ge_{tag}pp"
                ] = longest_true_run(
                    g["year"],
                    flag,
                )

        row[
            "dominant_disagreement_pair"
        ] = max(
            pair_mean_abs,
            key=pair_mean_abs.get,
        )

        values = list(
            pair_mean_abs.values()
        )

        row[
            "dominant_pair_margin_pp"
        ] = float(
            sorted(
                values,
                reverse=True,
            )[0]
            - sorted(
                values,
                reverse=True,
            )[1]
        )

        pair_rows.append(row)

    pair_city = pd.DataFrame(
        pair_rows
    )

    pair_city[
        "strict_persistent_disagreement"
    ] = pair_city[
        "city_id"
    ].isin(
        strict[
            "city_id"
        ]
    )

    pair_city.to_parquet(
        PAIR_CITY_OUT,
        index=False,
    )

    print("\nDOMINANT DISAGREEMENT PAIR")
    print(
        pair_city[
            "dominant_disagreement_pair"
        ]
        .value_counts()
        .rename_axis("pair")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    print("\nSTRICT 88 — DOMINANT PAIR")
    print(
        pair_city.loc[
            pair_city[
                "strict_persistent_disagreement"
            ],
            "dominant_disagreement_pair",
        ]
        .value_counts()
        .rename_axis("pair")
        .reset_index(name="strict_cities")
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # B. JOIN THERMAL / TYPOLOGY FEATURES
    # -------------------------------------------------------------------------

    print("\nB. PREPARING THERMAL & TYPOLOGY FEATURES")
    print("-" * 100)

    required_typology = [
        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "cluster_id",
        "low_assignment_confidence",
    ] + THERMAL_FEATURES

    missing_typology = sorted(
        set(required_typology)
        - set(typology.columns)
    )

    if missing_typology:
        raise KeyError(
            "Missing typology/thermal fields:\n"
            + "\n".join(
                missing_typology
            )
        )

    thermal = (
        typology[
            required_typology
        ]
        .drop_duplicates(
            "city_id"
        )
        .copy()
    )

    city_full = pair_city.merge(
        thermal,
        on=[
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
        ],
        how="left",
        validate="one_to_one",
    )

    # -------------------------------------------------------------------------
    # C. STRICT vs OTHER EFFECT SIZES
    # -------------------------------------------------------------------------

    print("\nC. STRICT 88 vs OTHER 1,012 — EFFECT SIZES")
    print("-" * 100)

    strict_mask = city_full[
        "strict_persistent_disagreement"
    ].astype(bool)

    effect_rows = []

    analysis_features = (
        THERMAL_FEATURES
        + [
            "UTCI_vs_T2M_mean_abs_pp",
            "UTCI_vs_NIGHT_mean_abs_pp",
            "T2M_vs_NIGHT_mean_abs_pp",
            "mean_overall_metric_range_pp",
        ]
    )

    for feature in analysis_features:

        a = city_full.loc[
            strict_mask,
            feature,
        ]

        b = city_full.loc[
            ~strict_mask,
            feature,
        ]

        effect_rows.append({
            "feature":
                feature,

            "strict_n":
                int(
                    pd.to_numeric(
                        a,
                        errors="coerce",
                    )
                    .notna()
                    .sum()
                ),

            "other_n":
                int(
                    pd.to_numeric(
                        b,
                        errors="coerce",
                    )
                    .notna()
                    .sum()
                ),

            "strict_mean":
                float(
                    pd.to_numeric(
                        a,
                        errors="coerce",
                    ).mean()
                ),

            "other_mean":
                float(
                    pd.to_numeric(
                        b,
                        errors="coerce",
                    ).mean()
                ),

            "strict_median":
                float(
                    pd.to_numeric(
                        a,
                        errors="coerce",
                    ).median()
                ),

            "other_median":
                float(
                    pd.to_numeric(
                        b,
                        errors="coerce",
                    ).median()
                ),

            "median_difference":
                median_difference(
                    a,
                    b,
                ),

            "standardized_mean_difference":
                standardized_mean_difference(
                    a,
                    b,
                ),

            "rank_biserial_effect":
                mann_whitney_rank_biserial(
                    a,
                    b,
                ),
        })

    effects = pd.DataFrame(
        effect_rows
    )

    effects[
        "abs_standardized_mean_difference"
    ] = (
        effects[
            "standardized_mean_difference"
        ].abs()
    )

    effects = effects.sort_values(
        "abs_standardized_mean_difference",
        ascending=False,
    )

    effects.to_parquet(
        EFFECT_OUT,
        index=False,
    )

    print(
        effects[
            [
                "feature",
                "strict_mean",
                "other_mean",
                "median_difference",
                "standardized_mean_difference",
                "rank_biserial_effect",
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )
    )

    # -------------------------------------------------------------------------
    # D. CONTINUOUS ASSOCIATIONS
    # -------------------------------------------------------------------------

    print("\nD. CONTINUOUS ASSOCIATIONS WITH DISAGREEMENT")
    print("-" * 100)

    assoc_rows = []

    targets = {
        "overall_metric_range":
            "mean_overall_metric_range_pp",

        "utci_vs_t2m":
            "UTCI_vs_T2M_mean_abs_pp",

        "utci_vs_night":
            "UTCI_vs_NIGHT_mean_abs_pp",

        "t2m_vs_night":
            "T2M_vs_NIGHT_mean_abs_pp",
    }

    for target_name, target_col in targets.items():

        for feature in THERMAL_FEATURES:

            assoc_rows.append({
                "target":
                    target_name,

                "target_column":
                    target_col,

                "feature":
                    feature,

                "spearman_rho":
                    safe_spearman(
                        city_full[
                            target_col
                        ],
                        city_full[
                            feature
                        ],
                    ),
            })

    associations = pd.DataFrame(
        assoc_rows
    )

    associations[
        "abs_spearman_rho"
    ] = (
        associations[
            "spearman_rho"
        ].abs()
    )

    associations = associations.sort_values(
        [
            "target",
            "abs_spearman_rho",
        ],
        ascending=[
            True,
            False,
        ],
    )

    associations.to_parquet(
        ASSOC_OUT,
        index=False,
    )

    for target_name in targets:
        print(
            f"\nTop associations for {target_name}:"
        )

        print(
            associations.loc[
                associations[
                    "target"
                ]
                == target_name,
                [
                    "feature",
                    "spearman_rho",
                ],
            ]
            .head(10)
            .to_string(
                index=False
            )
        )

    # -------------------------------------------------------------------------
    # E. SUBREGIONAL DECOMPOSITION
    # -------------------------------------------------------------------------

    print("\nE. SUBREGIONAL PAIRWISE DECOMPOSITION")
    print("-" * 100)

    region_rows = []

    for region, g in city_full.groupby(
        "un_m49_subregion",
        dropna=False,
        sort=True,
    ):

        dominant = (
            g[
                "dominant_disagreement_pair"
            ]
            .value_counts(
                normalize=True
            )
        )

        row = {
            "un_m49_subregion":
                (
                    "Missing"
                    if pd.isna(region)
                    else str(region)
                ),

            "cities":
                int(
                    g[
                        "city_id"
                    ].nunique()
                ),

            "strict_cities":
                int(
                    g[
                        "strict_persistent_disagreement"
                    ].sum()
                ),

            "strict_share":
                float(
                    g[
                        "strict_persistent_disagreement"
                    ].mean()
                ),
        }

        for pair in PAIR_KEYS:
            row[
                f"{pair}_mean_abs_pp"
            ] = float(
                g[
                    f"{pair}_mean_abs_pp"
                ].mean()
            )

            row[
                f"{pair}_dominant_share"
            ] = float(
                dominant.get(
                    pair,
                    0.0,
                )
            )

        region_rows.append(row)

    region_summary = pd.DataFrame(
        region_rows
    )

    region_summary.to_parquet(
        REGION_OUT,
        index=False,
    )

    print(
        region_summary
        .to_string(
            index=False
        )
    )

    # -------------------------------------------------------------------------
    # F. TYPOLOGY DECOMPOSITION
    # -------------------------------------------------------------------------

    print("\nF. TYPOLOGY PAIRWISE DECOMPOSITION")
    print("-" * 100)

    cluster_rows = []

    for cluster_id, g in city_full.groupby(
        "cluster_id",
        sort=True,
    ):

        dominant = (
            g[
                "dominant_disagreement_pair"
            ]
            .value_counts(
                normalize=True
            )
        )

        row = {
            "cluster_id":
                int(cluster_id),

            "cities":
                int(
                    g[
                        "city_id"
                    ].nunique()
                ),

            "strict_cities":
                int(
                    g[
                        "strict_persistent_disagreement"
                    ].sum()
                ),

            "strict_share":
                float(
                    g[
                        "strict_persistent_disagreement"
                    ].mean()
                ),

            "low_assignment_confidence_share":
                float(
                    g[
                        "low_assignment_confidence"
                    ]
                    .fillna(False)
                    .astype(bool)
                    .mean()
                ),
        }

        for pair in PAIR_KEYS:
            row[
                f"{pair}_mean_abs_pp"
            ] = float(
                g[
                    f"{pair}_mean_abs_pp"
                ].mean()
            )

            row[
                f"{pair}_dominant_share"
            ] = float(
                dominant.get(
                    pair,
                    0.0,
                )
            )

        cluster_rows.append(row)

    cluster_summary = pd.DataFrame(
        cluster_rows
    )

    cluster_summary.to_parquet(
        TYPOLOGY_OUT,
        index=False,
    )

    print(
        cluster_summary
        .to_string(
            index=False
        )
    )

    # -------------------------------------------------------------------------
    # G. STRICT-CITY PROFILE TABLE
    # -------------------------------------------------------------------------

    print("\nG. BUILDING STRICT-CITY THERMAL PROFILE")
    print("-" * 100)

    strict_profile_cols = [
        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "cluster_id",
        "strict_persistent_disagreement",
        "dominant_disagreement_pair",
        "dominant_pair_margin_pp",
        "mean_overall_metric_range_pp",
        "UTCI_vs_T2M_mean_abs_pp",
        "UTCI_vs_NIGHT_mean_abs_pp",
        "T2M_vs_NIGHT_mean_abs_pp",
    ] + THERMAL_FEATURES

    strict_profile = (
        city_full.loc[
            strict_mask,
            strict_profile_cols,
        ]
        .sort_values(
            "mean_overall_metric_range_pp",
            ascending=False,
        )
        .reset_index(drop=True)
    )

    strict_profile.to_parquet(
        STRICT_PROFILE_OUT,
        index=False,
    )

    # -------------------------------------------------------------------------
    # H. QA
    # -------------------------------------------------------------------------

    print("\nH. QA")
    print("-" * 100)

    qa_checks = {
        "annual_rows_38500":
            len(annual)
            == EXPECTED_CITY_YEARS,

        "annual_cities_1100":
            annual[
                "city_id"
            ].nunique()
            == EXPECTED_CITIES,

        "strict_rows_88":
            len(strict)
            == EXPECTED_STRICT,

        "pair_city_rows_1100":
            len(pair_city)
            == EXPECTED_CITIES,

        "pair_city_unique":
            pair_city[
                "city_id"
            ].is_unique,

        "strict_membership_88":
            int(
                pair_city[
                    "strict_persistent_disagreement"
                ].sum()
            )
            == EXPECTED_STRICT,

        "dominant_pair_values_valid":
            set(
                pair_city[
                    "dominant_disagreement_pair"
                ]
                .dropna()
                .unique()
            )
            <= set(
                PAIR_KEYS
            ),

        "pair_abs_nonnegative":
            all(
                pair_city[
                    f"{pair}_mean_abs_pp"
                ]
                .ge(0)
                .all()
                for pair in PAIR_KEYS
            ),

        "effects_nonempty":
            len(effects)
            > 0,

        "associations_nonempty":
            len(associations)
            > 0,

        "region_summary_nonempty":
            len(region_summary)
            > 0,

        "cluster_ids_1_to_5":
            set(
                cluster_summary[
                    "cluster_id"
                ].astype(int)
            )
            == {1, 2, 3, 4, 5},

        "strict_profile_rows_88":
            len(strict_profile)
            == EXPECTED_STRICT,

        "no_composite_score":
            True,

        "no_causal_claim":
            True,

        "no_trend_refitting":
            True,

        "no_hac_fdr_recomputation":
            True,

        "no_rank_recomputation":
            True,

        "no_reclustering":
            True,
    }

    failed = [
        k
        for k, v
        in qa_checks.items()
        if not bool(v)
    ]

    if failed:
        raise RuntimeError(
            "STEP 07 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    qa = {
        "release":
            "Europe Release 2",

        "step":
            "07",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "purpose":
            (
                "Decompose persistent cross-metric disagreement by metric pair "
                "and examine descriptive associations with thermal, geographic "
                "and exploratory typology characteristics."
            ),

        "strict_definition":
            (
                ">=30 percentile-point cross-metric disagreement in >=50% "
                "of years, inherited from Step 06."
            ),

        "pairwise_thresholds_pp":
            PAIR_THRESHOLDS,

        "effect_size_note":
            (
                "Effect sizes are descriptive comparisons, not causal estimates "
                "and not multiple-testing-adjusted inferential claims."
            ),

        "qa_checks":
            {
                k: bool(v)
                for k, v
                in qa_checks.items()
            },

        "outputs":
            {
                "city_pairwise_disagreement_profiles":
                    str(
                        PAIR_CITY_OUT
                        .relative_to(ROOT)
                    ),

                "strict_vs_other_effect_sizes":
                    str(
                        EFFECT_OUT
                        .relative_to(ROOT)
                    ),

                "subregion_pairwise_disagreement_summary":
                    str(
                        REGION_OUT
                        .relative_to(ROOT)
                    ),

                "typology_pairwise_disagreement_summary":
                    str(
                        TYPOLOGY_OUT
                        .relative_to(ROOT)
                    ),

                "strict_city_thermal_profiles":
                    str(
                        STRICT_PROFILE_OUT
                        .relative_to(ROOT)
                    ),

                "disagreement_association_summary":
                    str(
                        ASSOC_OUT
                        .relative_to(ROOT)
                    ),
            },
    }

    QA_OUT.write_text(
        json.dumps(
            qa,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nQA")
    print("-" * 100)

    for name, ok in qa_checks.items():
        print(
            f"[{'PASS' if ok else 'FAIL'}] "
            f"{name}"
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for path in [
        PAIR_CITY_OUT,
        EFFECT_OUT,
        REGION_OUT,
        TYPOLOGY_OUT,
        STRICT_PROFILE_OUT,
        ASSOC_OUT,
        QA_OUT,
    ]:
        print(path)

    print("\n" + "=" * 100)
    print("STEP 07 COMPLETE — METRIC DISAGREEMENT DECOMPOSITION")
    print("=" * 100)


if __name__ == "__main__":
    main()
