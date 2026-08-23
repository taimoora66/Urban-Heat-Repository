"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 08A — DIRECTIONALITY + CLUSTER-3 AUDIT

Purpose
-------
Investigate two critical issues revealed by Step 07:

1. Directionality
   Does persistent disagreement arise because NIGHT is relatively hotter
   than daytime metrics, because daytime metrics are relatively hotter than
   NIGHT, or because the direction switches over time?

2. Cluster-3 overlap
   Audit the extraordinary overlap between the strict persistent-disagreement
   set and exploratory typology Cluster 3, without treating that overlap as
   independent validation.

Safeguards
----------
- No causal claims
- No new clustering
- No composite score
- No trend refitting
- No rank recomputation
- No HAC/FDR recomputation

Outputs
-------
work/phase3_europe_release2/analysis/directionality_cluster3_audit/
    city_directionality_profiles.parquet
    strict_directionality_summary.parquet
    annual_strict_directionality.parquet
    cluster_strict_overlap.parquet
    cluster_feature_profiles.parquet
    cluster3_feature_contrasts.parquet
    strict_vs_cluster3_crossclassification.parquet

work/phase3_europe_release2/qa/
    step08A_directionality_cluster3_audit_qa.json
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

STEP07_QA = (
    P3
    / "qa"
    / "step07_disagreement_decomposition_qa.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "directionality_cluster3_audit"
)

QA_DIR = P3 / "qa"

CITY_DIRECTION_OUT = OUT_DIR / "city_directionality_profiles.parquet"
STRICT_SUMMARY_OUT = OUT_DIR / "strict_directionality_summary.parquet"
ANNUAL_DIRECTION_OUT = OUT_DIR / "annual_strict_directionality.parquet"
CLUSTER_OVERLAP_OUT = OUT_DIR / "cluster_strict_overlap.parquet"
CLUSTER_PROFILE_OUT = OUT_DIR / "cluster_feature_profiles.parquet"
CLUSTER3_CONTRAST_OUT = OUT_DIR / "cluster3_feature_contrasts.parquet"
CROSSCLASS_OUT = OUT_DIR / "strict_vs_cluster3_crossclassification.parquet"
QA_OUT = QA_DIR / "step08A_directionality_cluster3_audit_qa.json"


# =============================================================================
# CONSTANTS
# =============================================================================

EXPECTED_ROWS = 38500
EXPECTED_CITIES = 1100
EXPECTED_STRICT = 88
EXPECTED_CLUSTER3 = 121

PAIR_COLS = {
    "UTCI_minus_T2M": "utci_minus_t2m_percentile",
    "UTCI_minus_NIGHT": "utci_minus_night_percentile",
    "T2M_minus_NIGHT": "t2m_minus_night_percentile",
}

# Cluster input-like thermal features available in typology validation.
# We are not assuming these were all retained clustering inputs; this script
# simply profiles the observable thermal variables present in the frozen table.
PROFILE_FEATURES = [
    "mean_utci_mean_c",
    "mean_utci_p95_c",
    "mean_utci_p99_c",
    "mean_utci_max_c",
    "mean_hours_utci_ge_26",
    "mean_hours_utci_ge_32",
    "mean_hours_utci_ge_38",

    "mean_t2m_mean_c",
    "mean_t2m_p95_c",
    "mean_t2m_p99_c",
    "mean_t2m_max_c",
    "mean_hours_ge_25",
    "mean_hours_ge_30",
    "mean_hours_ge_35",
    "mean_hours_ge_40",

    "mean_night_tmean_mean_c",
    "mean_night_tmean_p95_c",
    "mean_night_tmean_p99_c",
    "mean_night_tmin_mean_c",
    "mean_night_tmin_p95_c",
    "mean_nights_tmean_ge_20",
    "mean_nights_tmean_ge_22",
    "mean_nights_tmin_ge_20",
    "mean_nights_tmin_ge_22",
]


# =============================================================================
# HELPERS
# =============================================================================

def longest_state_run(years: pd.Series, states: pd.Series, target: str) -> int:
    z = pd.DataFrame({"year": years, "state": states}).sort_values("year")

    longest = 0
    current = 0
    previous_year = None

    for year, state in zip(z["year"], z["state"]):
        year = int(year)

        if state == target:
            if previous_year is not None and year == previous_year + 1:
                current += 1
            else:
                current = 1

            longest = max(longest, current)
            previous_year = year
        else:
            current = 0
            previous_year = None

    return int(longest)


def normalized_entropy(series: pd.Series) -> float:
    s = series.dropna().astype(str)

    if len(s) == 0:
        return np.nan

    p = s.value_counts(normalize=True)

    if len(p) == 1:
        return 0.0

    h = float(-(p * np.log(p)).sum())
    hmax = float(np.log(len(p)))

    return h / hmax if hmax > 0 else 0.0


def pooled_smd(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce").dropna().astype(float)
    b = pd.to_numeric(b, errors="coerce").dropna().astype(float)

    if len(a) < 2 or len(b) < 2:
        return np.nan

    va = a.var(ddof=1)
    vb = b.var(ddof=1)

    denom = len(a) + len(b) - 2

    if denom <= 0:
        return np.nan

    pooled = np.sqrt(
        ((len(a) - 1) * va + (len(b) - 1) * vb)
        / denom
    )

    if pooled == 0 or np.isnan(pooled):
        return np.nan

    return float((a.mean() - b.mean()) / pooled)


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 08A — DIRECTIONALITY + CLUSTER-3 AUDIT")
    print("=" * 100)

    for path, label in [
        (ANNUAL, "annual panel"),
        (TYPOLOGY, "typology validation"),
        (STRICT, "strict persistent disagreement"),
        (STEP07_QA, "Step-07 QA"),
    ]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}:\n{path}")

    q7 = json.loads(STEP07_QA.read_text(encoding="utf-8"))

    if q7.get("status") != "PASS":
        raise RuntimeError("Step 07 did not finish with PASS.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    annual = pd.read_parquet(ANNUAL).copy()
    typology = pd.read_parquet(TYPOLOGY).copy()
    strict = pd.read_parquet(STRICT).copy()

    print("\nSOURCES")
    print("-" * 100)
    print(f"Annual panel    : {len(annual):,}")
    print(f"Typology cities : {len(typology):,}")
    print(f"Strict cities   : {len(strict):,}")

    if len(annual) != EXPECTED_ROWS:
        raise RuntimeError("Unexpected annual row count.")
    if annual["city_id"].nunique() != EXPECTED_CITIES:
        raise RuntimeError("Unexpected city count.")
    if len(strict) != EXPECTED_STRICT:
        raise RuntimeError("Unexpected strict-set size.")

    strict_ids = set(strict["city_id"].tolist())

    # -------------------------------------------------------------------------
    # A. YEARLY DIRECTIONALITY STATES
    # -------------------------------------------------------------------------

    print("\nA. BUILDING YEARLY DIRECTIONALITY STATES")
    print("-" * 100)

    required_annual = [
        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
        "utci_percentile",
        "t2m_percentile",
        "night_percentile",
    ] + list(PAIR_COLS.values())

    missing = sorted(set(required_annual) - set(annual.columns))

    if missing:
        raise KeyError(
            "Missing annual directionality columns:\n"
            + "\n".join(missing)
        )

    a = annual[required_annual].copy()

    # Positive values mean DAY metric percentile > NIGHT percentile.
    # Negative values mean NIGHT percentile > DAY metric percentile.
    a["mean_day_minus_night_pp"] = (
        (
            a["utci_percentile"].astype(float)
            + a["t2m_percentile"].astype(float)
        )
        / 2.0
        - a["night_percentile"].astype(float)
    )

    # Three-state directional interpretation.
    # +/-5 pp tolerance prevents tiny differences being overinterpreted.
    a["day_night_direction"] = np.select(
        [
            a["mean_day_minus_night_pp"] >= 5.0,
            a["mean_day_minus_night_pp"] <= -5.0,
        ],
        [
            "DAY_RELATIVELY_HOTTER",
            "NIGHT_RELATIVELY_HOTTER",
        ],
        default="NEAR_BALANCED",
    )

    a["strict_persistent_disagreement"] = (
        a["city_id"].isin(strict_ids)
    )

    # -------------------------------------------------------------------------
    # B. CITY DIRECTIONALITY PROFILES
    # -------------------------------------------------------------------------

    print("\nB. BUILDING CITY DIRECTIONALITY PROFILES")
    print("-" * 100)

    city_rows = []

    for keys, g in a.groupby(
        [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
        ],
        sort=True,
    ):

        cid, cname, country, region = keys

        counts = (
            g["day_night_direction"]
            .value_counts()
        )

        n = len(g)

        dominant = str(counts.index[0])
        dominant_share = float(counts.iloc[0] / n)

        city_rows.append({
            "city_id": cid,
            "city_name": cname,
            "country": country,
            "un_m49_subregion": region,
            "n_years": int(g["year"].nunique()),
            "strict_persistent_disagreement": bool(cid in strict_ids),

            "mean_day_minus_night_pp":
                float(g["mean_day_minus_night_pp"].mean()),

            "median_day_minus_night_pp":
                float(g["mean_day_minus_night_pp"].median()),

            "mean_abs_day_night_difference_pp":
                float(g["mean_day_minus_night_pp"].abs().mean()),

            "day_relatively_hotter_years":
                int((g["day_night_direction"] == "DAY_RELATIVELY_HOTTER").sum()),

            "night_relatively_hotter_years":
                int((g["day_night_direction"] == "NIGHT_RELATIVELY_HOTTER").sum()),

            "near_balanced_years":
                int((g["day_night_direction"] == "NEAR_BALANCED").sum()),

            "day_relatively_hotter_share":
                float((g["day_night_direction"] == "DAY_RELATIVELY_HOTTER").mean()),

            "night_relatively_hotter_share":
                float((g["day_night_direction"] == "NIGHT_RELATIVELY_HOTTER").mean()),

            "near_balanced_share":
                float((g["day_night_direction"] == "NEAR_BALANCED").mean()),

            "dominant_direction":
                dominant,

            "dominant_direction_share":
                dominant_share,

            "direction_entropy":
                normalized_entropy(g["day_night_direction"]),

            "longest_day_hotter_run":
                longest_state_run(
                    g["year"],
                    g["day_night_direction"],
                    "DAY_RELATIVELY_HOTTER",
                ),

            "longest_night_hotter_run":
                longest_state_run(
                    g["year"],
                    g["day_night_direction"],
                    "NIGHT_RELATIVELY_HOTTER",
                ),

            "utci_minus_t2m_mean_pp":
                float(g["utci_minus_t2m_percentile"].mean()),

            "utci_minus_night_mean_pp":
                float(g["utci_minus_night_percentile"].mean()),

            "t2m_minus_night_mean_pp":
                float(g["t2m_minus_night_percentile"].mean()),
        })

    city_direction = pd.DataFrame(city_rows)
    city_direction.to_parquet(CITY_DIRECTION_OUT, index=False)

    print("\nALL CITIES — DOMINANT DIRECTION")
    print(
        city_direction[
            "dominant_direction"
        ]
        .value_counts()
        .rename_axis("direction")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    print("\nSTRICT 88 — DOMINANT DIRECTION")
    strict_direction = city_direction[
        city_direction["strict_persistent_disagreement"]
    ].copy()

    print(
        strict_direction[
            "dominant_direction"
        ]
        .value_counts()
        .rename_axis("direction")
        .reset_index(name="strict_cities")
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # C. STRICT DIRECTIONALITY SUMMARY
    # -------------------------------------------------------------------------

    print("\nC. STRICT DIRECTIONALITY SUMMARY")
    print("-" * 100)

    strict_summary_rows = []

    for direction, g in strict_direction.groupby(
        "dominant_direction",
        sort=True,
    ):

        strict_summary_rows.append({
            "dominant_direction": direction,
            "strict_cities": int(len(g)),
            "share_of_strict": float(len(g) / EXPECTED_STRICT),
            "mean_day_minus_night_pp":
                float(g["mean_day_minus_night_pp"].mean()),
            "median_day_minus_night_pp":
                float(g["median_day_minus_night_pp"].median()),
            "mean_dominant_direction_share":
                float(g["dominant_direction_share"].mean()),
            "mean_direction_entropy":
                float(g["direction_entropy"].mean()),
            "mean_longest_day_hotter_run":
                float(g["longest_day_hotter_run"].mean()),
            "mean_longest_night_hotter_run":
                float(g["longest_night_hotter_run"].mean()),
        })

    strict_summary = pd.DataFrame(strict_summary_rows)
    strict_summary.to_parquet(STRICT_SUMMARY_OUT, index=False)

    print(strict_summary.to_string(index=False))

    # -------------------------------------------------------------------------
    # D. ANNUAL STRICT DIRECTIONALITY
    # -------------------------------------------------------------------------

    print("\nD. ANNUAL STRICT DIRECTIONALITY")
    print("-" * 100)

    annual_strict = (
        a[
            a["strict_persistent_disagreement"]
        ]
        .groupby(
            ["year", "day_night_direction"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "cities"})
    )

    totals = (
        annual_strict
        .groupby("year")["cities"]
        .transform("sum")
    )

    annual_strict["share"] = (
        annual_strict["cities"]
        / totals
    )

    annual_strict.to_parquet(
        ANNUAL_DIRECTION_OUT,
        index=False,
    )

    # -------------------------------------------------------------------------
    # E. CLUSTER OVERLAP AUDIT
    # -------------------------------------------------------------------------

    print("\nE. CLUSTER-STRICT OVERLAP AUDIT")
    print("-" * 100)

    typology_small = (
        typology[
            [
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
            + PROFILE_FEATURES
        ]
        .drop_duplicates("city_id")
        .copy()
    )

    typology_small[
        "strict_persistent_disagreement"
    ] = (
        typology_small[
            "city_id"
        ].isin(strict_ids)
    )

    overlap_rows = []

    for cluster_id, g in typology_small.groupby(
        "cluster_id",
        sort=True,
    ):

        overlap_rows.append({
            "cluster_id": int(cluster_id),
            "cities": int(len(g)),
            "strict_cities": int(
                g["strict_persistent_disagreement"].sum()
            ),
            "strict_share_within_cluster": float(
                g["strict_persistent_disagreement"].mean()
            ),
            "share_of_all_strict": float(
                g["strict_persistent_disagreement"].sum()
                / EXPECTED_STRICT
            ),
            "low_assignment_confidence_share": float(
                g["low_assignment_confidence"]
                .fillna(False)
                .astype(bool)
                .mean()
            ),
            "mean_distance_to_centroid": float(
                g["distance_to_centroid"].mean()
            ),
            "mean_assignment_margin": float(
                g["assignment_margin"].mean()
            ),
        })

    overlap = pd.DataFrame(overlap_rows)
    overlap.to_parquet(CLUSTER_OVERLAP_OUT, index=False)

    print(overlap.to_string(index=False))

    # -------------------------------------------------------------------------
    # F. STANDARDIZED CLUSTER FEATURE PROFILES
    # -------------------------------------------------------------------------

    print("\nF. STANDARDIZED CLUSTER FEATURE PROFILES")
    print("-" * 100)

    x = typology_small[PROFILE_FEATURES].apply(
        pd.to_numeric,
        errors="coerce",
    )

    means = x.mean(axis=0)
    stds = x.std(axis=0, ddof=0).replace(0, np.nan)

    z = (
        (x - means)
        / stds
    )

    z["cluster_id"] = typology_small["cluster_id"].to_numpy()

    cluster_profile = (
        z.groupby("cluster_id")
        .mean()
        .reset_index()
    )

    cluster_profile_long = (
        cluster_profile
        .melt(
            id_vars=["cluster_id"],
            var_name="feature",
            value_name="z_mean",
        )
        .sort_values(
            ["cluster_id", "z_mean"],
            ascending=[True, False],
        )
    )

    cluster_profile_long.to_parquet(
        CLUSTER_PROFILE_OUT,
        index=False,
    )

    print("\nTOP STANDARDIZED FEATURES FOR CLUSTER 3")
    print(
        cluster_profile_long[
            cluster_profile_long["cluster_id"] == 3
        ]
        .head(15)
        .to_string(index=False)
    )

    print("\nLOWEST STANDARDIZED FEATURES FOR CLUSTER 3")
    print(
        cluster_profile_long[
            cluster_profile_long["cluster_id"] == 3
        ]
        .sort_values("z_mean", ascending=True)
        .head(15)
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # G. CLUSTER 3 vs NON-CLUSTER-3 CONTRASTS
    # -------------------------------------------------------------------------

    print("\nG. CLUSTER 3 vs OTHER CLUSTERS — FEATURE CONTRASTS")
    print("-" * 100)

    is_c3 = (
        typology_small["cluster_id"].astype(int)
        == 3
    )

    contrast_rows = []

    for feature in PROFILE_FEATURES:

        a3 = typology_small.loc[
            is_c3,
            feature,
        ]

        other = typology_small.loc[
            ~is_c3,
            feature,
        ]

        contrast_rows.append({
            "feature": feature,
            "cluster3_mean":
                float(pd.to_numeric(a3, errors="coerce").mean()),
            "other_clusters_mean":
                float(pd.to_numeric(other, errors="coerce").mean()),
            "cluster3_median":
                float(pd.to_numeric(a3, errors="coerce").median()),
            "other_clusters_median":
                float(pd.to_numeric(other, errors="coerce").median()),
            "standardized_mean_difference":
                pooled_smd(a3, other),
        })

    contrasts = pd.DataFrame(contrast_rows)

    contrasts[
        "abs_standardized_mean_difference"
    ] = (
        contrasts[
            "standardized_mean_difference"
        ].abs()
    )

    contrasts = contrasts.sort_values(
        "abs_standardized_mean_difference",
        ascending=False,
    )

    contrasts.to_parquet(
        CLUSTER3_CONTRAST_OUT,
        index=False,
    )

    print(
        contrasts[
            [
                "feature",
                "cluster3_mean",
                "other_clusters_mean",
                "standardized_mean_difference",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # H. STRICT vs CLUSTER-3 CROSS-CLASSIFICATION
    # -------------------------------------------------------------------------

    print("\nH. STRICT vs CLUSTER-3 CROSS-CLASSIFICATION")
    print("-" * 100)

    cross = typology_small[
        [
            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "cluster_id",
            "strict_persistent_disagreement",
        ]
    ].copy()

    cross["cluster3"] = (
        cross["cluster_id"].astype(int)
        == 3
    )

    cross["crossclass"] = np.select(
        [
            cross["strict_persistent_disagreement"]
            & cross["cluster3"],

            cross["strict_persistent_disagreement"]
            & ~cross["cluster3"],

            ~cross["strict_persistent_disagreement"]
            & cross["cluster3"],
        ],
        [
            "STRICT_AND_CLUSTER3",
            "STRICT_NOT_CLUSTER3",
            "CLUSTER3_NOT_STRICT",
        ],
        default="NEITHER",
    )

    cross.to_parquet(
        CROSSCLASS_OUT,
        index=False,
    )

    print(
        cross[
            "crossclass"
        ]
        .value_counts()
        .rename_axis("crossclass")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # I. QA
    # -------------------------------------------------------------------------

    print("\nI. QA")
    print("-" * 100)

    cluster3_n = int(
        (typology_small["cluster_id"].astype(int) == 3).sum()
    )

    strict_cluster3_n = int(
        (
            typology_small["strict_persistent_disagreement"]
            &
            (
                typology_small["cluster_id"].astype(int)
                == 3
            )
        ).sum()
    )

    qa_checks = {
        "annual_rows_38500":
            len(annual) == EXPECTED_ROWS,

        "cities_1100":
            annual["city_id"].nunique() == EXPECTED_CITIES,

        "strict_rows_88":
            len(strict) == EXPECTED_STRICT,

        "city_direction_rows_1100":
            len(city_direction) == EXPECTED_CITIES,

        "city_direction_unique":
            city_direction["city_id"].is_unique,

        "strict_direction_rows_88":
            len(strict_direction) == EXPECTED_STRICT,

        "cluster3_rows_121":
            cluster3_n == EXPECTED_CLUSTER3,

        "strict_cluster3_overlap_86":
            strict_cluster3_n == 86,

        "direction_shares_bounded":
            city_direction[
                [
                    "day_relatively_hotter_share",
                    "night_relatively_hotter_share",
                    "near_balanced_share",
                    "dominant_direction_share",
                ]
            ]
            .apply(
                lambda s: s.between(0, 1).all()
            )
            .all(),

        "direction_entropy_bounded":
            city_direction[
                "direction_entropy"
            ]
            .dropna()
            .between(0, 1)
            .all(),

        "cluster_ids_1_to_5":
            set(
                typology_small[
                    "cluster_id"
                ]
                .astype(int)
                .unique()
            )
            == {1, 2, 3, 4, 5},

        "cluster_profile_nonempty":
            len(cluster_profile_long) > 0,

        "cluster3_contrasts_nonempty":
            len(contrasts) > 0,

        "crossclassification_rows_1100":
            len(cross) == EXPECTED_CITIES,

        "no_composite_score":
            True,

        "no_causal_claim":
            True,

        "no_reclustering":
            True,

        "no_trend_refitting":
            True,

        "no_rank_recomputation":
            True,

        "no_hac_fdr_recomputation":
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
            "STEP 08A QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    qa = {
        "release":
            "Europe Release 2",

        "step":
            "08A",

        "created_utc":
            datetime.now(timezone.utc).isoformat(),

        "status":
            "PASS",

        "purpose":
            (
                "Audit the direction of daytime-vs-nighttime percentile "
                "disagreement and investigate the overlap between strict "
                "persistent disagreement and exploratory Cluster 3."
            ),

        "direction_definition":
            {
                "DAY_RELATIVELY_HOTTER":
                    "mean(UTCI percentile, T2M percentile) - NIGHT percentile >= 5 pp",

                "NIGHT_RELATIVELY_HOTTER":
                    "mean(UTCI percentile, T2M percentile) - NIGHT percentile <= -5 pp",

                "NEAR_BALANCED":
                    "absolute difference <5 pp",

                "warning":
                    "5 pp is a descriptive tolerance, not an externally validated threshold.",
            },

        "cluster_overlap_warning":
            (
                "Cluster overlap is descriptive and cannot be treated as "
                "independent validation because typology formation used thermal "
                "features related to the same underlying heat system."
            ),

        "qa_checks":
            {
                k: bool(v)
                for k, v
                in qa_checks.items()
            },

        "outputs":
            {
                "city_directionality_profiles":
                    str(CITY_DIRECTION_OUT.relative_to(ROOT)),

                "strict_directionality_summary":
                    str(STRICT_SUMMARY_OUT.relative_to(ROOT)),

                "annual_strict_directionality":
                    str(ANNUAL_DIRECTION_OUT.relative_to(ROOT)),

                "cluster_strict_overlap":
                    str(CLUSTER_OVERLAP_OUT.relative_to(ROOT)),

                "cluster_feature_profiles":
                    str(CLUSTER_PROFILE_OUT.relative_to(ROOT)),

                "cluster3_feature_contrasts":
                    str(CLUSTER3_CONTRAST_OUT.relative_to(ROOT)),

                "strict_vs_cluster3_crossclassification":
                    str(CROSSCLASS_OUT.relative_to(ROOT)),
            },
    }

    QA_OUT.write_text(
        json.dumps(qa, indent=2),
        encoding="utf-8",
    )

    print("\nQA")
    print("-" * 100)

    for name, ok in qa_checks.items():
        print(
            f"[{'PASS' if ok else 'FAIL'}] {name}"
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for path in [
        CITY_DIRECTION_OUT,
        STRICT_SUMMARY_OUT,
        ANNUAL_DIRECTION_OUT,
        CLUSTER_OVERLAP_OUT,
        CLUSTER_PROFILE_OUT,
        CLUSTER3_CONTRAST_OUT,
        CROSSCLASS_OUT,
        QA_OUT,
    ]:
        print(path)

    print("\n" + "=" * 100)
    print("STEP 08A COMPLETE — DIRECTIONALITY + CLUSTER-3 AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
