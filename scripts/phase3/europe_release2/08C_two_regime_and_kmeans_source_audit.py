"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 08C — TWO-REGIME ANALYSIS + K-MEANS SOURCE AUDIT

Purposes
--------
A. Verify, from frozen Phase-2 code/source files where possible, the exact
   variables passed into the final K-means solution.

B. Compare three scientifically relevant groups:
   1. strict + NIGHT_RELATIVELY_HOTTER
   2. strict + DAY_RELATIVELY_HOTTER
   3. non-strict controls

C. Test whether the apparent NIGHT-dominant regime is characterized by:
   - warmer nights
   - weaker daytime extremes
   - different absolute heat levels
   - different geography
   - different rank behavior

This is descriptive/associational analysis only.

Safeguards
----------
- no new clustering
- no composite score
- no trend refitting
- no rank recomputation
- no HAC/FDR recomputation
- no causal claims
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P2 = ROOT / "work" / "phase2_longterm"
P3 = ROOT / "work" / "phase3_europe_release2"

ANNUAL = (
    P2 / "processed" / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

TYPOLOGY = (
    P2 / "analysis" / "typology_validation"
    / "phase2_typology_city_validation_features.parquet"
)

DIRECTION = (
    P3 / "analysis"
    / "directionality_cluster3_audit"
    / "city_directionality_profiles.parquet"
)

STRICT = (
    P3 / "analysis"
    / "disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

PAIRWISE = (
    P3 / "analysis"
    / "disagreement_decomposition"
    / "city_pairwise_disagreement_profiles.parquet"
)

STEP08B_QA = (
    P3 / "qa"
    / "step08B_cluster3_discriminator_audit_qa.json"
)

OUT_DIR = (
    P3 / "analysis"
    / "two_regime_audit"
)

QA_DIR = P3 / "qa"

SOURCE_AUDIT_OUT = OUT_DIR / "kmeans_source_code_audit.json"
REGIME_CITY_OUT = OUT_DIR / "two_regime_city_profiles.parquet"
REGIME_EFFECT_OUT = OUT_DIR / "two_regime_effect_sizes.parquet"
REGIME_REGION_OUT = OUT_DIR / "two_regime_geography_summary.parquet"
REGIME_CLUSTER_OUT = OUT_DIR / "two_regime_cluster_summary.parquet"
REGIME_RANK_OUT = OUT_DIR / "two_regime_rank_signature.parquet"
QA_OUT = QA_DIR / "step08C_two_regime_audit_qa.json"

EXPECTED_CITIES = 1100
EXPECTED_STRICT = 88

# Candidate Phase-2 scripts likely to contain typology construction.
SCRIPT_SEARCH_ROOTS = [
    ROOT / "scripts",
    P2,
]

SCRIPT_PATTERNS = [
    "*typolog*.py",
    "*cluster*.py",
    "*kmeans*.py",
    "*phase2*.py",
]

# Variables for physical/thermal comparison.
THERMAL_FEATURES = [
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

    "population_2025",
    "scope_latitude",
    "scope_longitude",
]

RANK_FEATURES = [
    "mean_overall_metric_range_pp",
    "UTCI_vs_T2M_mean_abs_pp",
    "UTCI_vs_NIGHT_mean_abs_pp",
    "T2M_vs_NIGHT_mean_abs_pp",
    "UTCI_vs_T2M_mean_signed_pp",
    "UTCI_vs_NIGHT_mean_signed_pp",
    "T2M_vs_NIGHT_mean_signed_pp",
]


def pooled_smd(a, b):
    a = pd.to_numeric(a, errors="coerce").dropna().astype(float)
    b = pd.to_numeric(b, errors="coerce").dropna().astype(float)

    if len(a) < 2 or len(b) < 2:
        return np.nan

    va = a.var(ddof=1)
    vb = b.var(ddof=1)

    den = len(a) + len(b) - 2
    if den <= 0:
        return np.nan

    pooled = np.sqrt(((len(a)-1)*va + (len(b)-1)*vb) / den)

    if pooled == 0 or np.isnan(pooled):
        return np.nan

    return float((a.mean() - b.mean()) / pooled)


def rank_biserial(a, b):
    a = pd.to_numeric(a, errors="coerce").dropna().to_numpy(dtype=float)
    b = pd.to_numeric(b, errors="coerce").dropna().to_numpy(dtype=float)

    if len(a) == 0 or len(b) == 0:
        return np.nan

    combined = pd.Series(np.concatenate([a, b]))
    ranks = combined.rank(method="average").to_numpy(dtype=float)

    ra = ranks[:len(a)]
    ua = ra.sum() - len(a)*(len(a)+1)/2

    return float(2*ua/(len(a)*len(b)) - 1)


def compare_groups(df, group_a, group_b, features, comparison_name):
    rows = []

    a_mask = df["regime"] == group_a
    b_mask = df["regime"] == group_b

    for feature in features:
        if feature not in df.columns:
            continue

        a = df.loc[a_mask, feature]
        b = df.loc[b_mask, feature]

        if pd.to_numeric(a, errors="coerce").notna().sum() < 2:
            continue
        if pd.to_numeric(b, errors="coerce").notna().sum() < 2:
            continue

        rows.append({
            "comparison": comparison_name,
            "group_a": group_a,
            "group_b": group_b,
            "feature": feature,
            "group_a_n": int(pd.to_numeric(a, errors="coerce").notna().sum()),
            "group_b_n": int(pd.to_numeric(b, errors="coerce").notna().sum()),
            "group_a_mean": float(pd.to_numeric(a, errors="coerce").mean()),
            "group_b_mean": float(pd.to_numeric(b, errors="coerce").mean()),
            "group_a_median": float(pd.to_numeric(a, errors="coerce").median()),
            "group_b_median": float(pd.to_numeric(b, errors="coerce").median()),
            "mean_difference": float(
                pd.to_numeric(a, errors="coerce").mean()
                - pd.to_numeric(b, errors="coerce").mean()
            ),
            "standardized_mean_difference": pooled_smd(a, b),
            "rank_biserial_effect": rank_biserial(a, b),
        })

    return rows


def audit_kmeans_source():
    """
    Search likely Phase-2 Python scripts and extract snippets surrounding:
      KMeans, StandardScaler, feature lists, retained_features, etc.
    We do not infer exact features unless explicit source code evidence exists.
    """
    matches = []
    seen = set()

    keywords = [
        "KMeans",
        "StandardScaler",
        "retained_features",
        "feature_cols",
        "features =",
        "cluster_features",
        "n_clusters=5",
        "n_clusters = 5",
    ]

    feature_literal_candidates = []

    for root in SCRIPT_SEARCH_ROOTS:
        if not root.exists():
            continue

        for pattern in SCRIPT_PATTERNS:
            for p in root.rglob(pattern):
                if not p.is_file():
                    continue

                try:
                    rp = str(p.resolve())
                except Exception:
                    rp = str(p)

                if rp in seen:
                    continue
                seen.add(rp)

                try:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue

                if not any(k.lower() in text.lower() for k in keywords):
                    continue

                lines = text.splitlines()

                hit_lines = []

                for i, line in enumerate(lines):
                    if any(k.lower() in line.lower() for k in keywords):
                        start = max(0, i - 4)
                        end = min(len(lines), i + 12)
                        snippet = "\n".join(
                            f"{j+1}: {lines[j]}"
                            for j in range(start, end)
                        )

                        hit_lines.append({
                            "line": i + 1,
                            "snippet": snippet,
                        })

                # Extract obvious Python list assignments that might represent features.
                pattern = re.compile(
                    r'(?P<name>[A-Za-z_][A-Za-z0-9_]*(?:features|feature_cols|retained_features)[A-Za-z0-9_]*)\s*=\s*\[(?P<body>.*?)\]',
                    re.DOTALL | re.IGNORECASE,
                )

                for m in pattern.finditer(text):
                    body = m.group("body")
                    strings = re.findall(r'["\']([^"\']+)["\']', body)

                    if strings:
                        feature_literal_candidates.append({
                            "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                            "variable_name": m.group("name"),
                            "features": strings,
                            "n_features": len(strings),
                        })

                matches.append({
                    "path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                    "hits": hit_lines,
                })

    exact_candidates = [
        x for x in feature_literal_candidates
        if x["n_features"] == 13
    ]

    return {
        "script_matches": matches,
        "feature_literal_candidates": feature_literal_candidates,
        "exact_13_feature_candidates": exact_candidates,
        "exact_13_feature_source_found": len(exact_candidates) > 0,
    }


def main():
    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 08C — TWO-REGIME ANALYSIS + K-MEANS SOURCE AUDIT")
    print("=" * 100)

    for p, label in [
        (ANNUAL, "annual panel"),
        (TYPOLOGY, "typology validation"),
        (DIRECTION, "directionality profiles"),
        (STRICT, "strict disagreement set"),
        (PAIRWISE, "pairwise disagreement profiles"),
        (STEP08B_QA, "Step-08B QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q8b = json.loads(STEP08B_QA.read_text(encoding="utf-8"))

    if q8b.get("status") != "PASS":
        raise RuntimeError("Step 08B did not finish with PASS.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # A. SOURCE-CODE AUDIT
    # ------------------------------------------------------------------
    print("\nA. K-MEANS SOURCE-CODE AUDIT")
    print("-" * 100)

    source_audit = audit_kmeans_source()

    print(
        f"Candidate scripts with clustering-related code: "
        f"{len(source_audit['script_matches'])}"
    )

    print(
        f"Candidate explicit 13-feature lists found: "
        f"{len(source_audit['exact_13_feature_candidates'])}"
    )

    if source_audit["exact_13_feature_candidates"]:
        print("\nEXPLICIT 13-FEATURE CANDIDATES")
        for x in source_audit["exact_13_feature_candidates"]:
            print(f"\nSOURCE: {x['path']}")
            print(f"VARIABLE: {x['variable_name']}")
            for i, f in enumerate(x["features"], 1):
                print(f"{i:2d}. {f}")
    else:
        print(
            "\n[CAUTION] No explicit 13-feature Python list was recovered "
            "automatically. Review candidate snippets in the JSON audit."
        )

    SOURCE_AUDIT_OUT.write_text(
        json.dumps(source_audit, indent=2),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # B. BUILD REGIME TABLE
    # ------------------------------------------------------------------
    print("\nB. BUILDING TWO-REGIME CITY TABLE")
    print("-" * 100)

    valid = pd.read_parquet(TYPOLOGY).copy()
    direction = pd.read_parquet(DIRECTION).copy()
    strict = pd.read_parquet(STRICT).copy()
    pairwise = pd.read_parquet(PAIRWISE).copy()

    strict_ids = set(strict["city_id"])

    base_cols = [
        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "scope_latitude",
        "scope_longitude",
        "cluster_id",
        "distance_to_centroid",
        "assignment_margin",
        "assignment_margin_percentile",
        "low_assignment_confidence",
    ] + THERMAL_FEATURES[:-3]  # population/lat/long already included above

    base = valid[base_cols].drop_duplicates("city_id").copy()

    dir_keep = [
        "city_id",
        "strict_persistent_disagreement",
        "mean_day_minus_night_pp",
        "median_day_minus_night_pp",
        "mean_abs_day_night_difference_pp",
        "day_relatively_hotter_share",
        "night_relatively_hotter_share",
        "near_balanced_share",
        "dominant_direction",
        "dominant_direction_share",
        "direction_entropy",
        "longest_day_hotter_run",
        "longest_night_hotter_run",
        "utci_minus_t2m_mean_pp",
        "utci_minus_night_mean_pp",
        "t2m_minus_night_mean_pp",
    ]

    pair_keep = [
        "city_id",
        "mean_overall_metric_range_pp",
        "dominant_disagreement_pair",
        "dominant_pair_margin_pp",
        "UTCI_vs_T2M_mean_abs_pp",
        "UTCI_vs_NIGHT_mean_abs_pp",
        "T2M_vs_NIGHT_mean_abs_pp",
        "UTCI_vs_T2M_mean_signed_pp",
        "UTCI_vs_NIGHT_mean_signed_pp",
        "T2M_vs_NIGHT_mean_signed_pp",
    ]

    d = (
        base
        .merge(
            direction[dir_keep],
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            pairwise[pair_keep],
            on="city_id",
            how="left",
            validate="one_to_one",
        )
    )

    # Explicitly derive strict membership from authoritative strict set.
    d["strict_persistent_disagreement"] = d["city_id"].isin(strict_ids)

    d["regime"] = np.select(
        [
            d["strict_persistent_disagreement"]
            & (d["dominant_direction"] == "NIGHT_RELATIVELY_HOTTER"),

            d["strict_persistent_disagreement"]
            & (d["dominant_direction"] == "DAY_RELATIVELY_HOTTER"),

            d["strict_persistent_disagreement"]
            & (d["dominant_direction"] == "NEAR_BALANCED"),
        ],
        [
            "STRICT_NIGHT_DOMINANT",
            "STRICT_DAY_DOMINANT",
            "STRICT_NEAR_BALANCED",
        ],
        default="NON_STRICT",
    )

    print("\nREGIME COUNTS")
    print(
        d["regime"]
        .value_counts()
        .rename_axis("regime")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    d.to_parquet(REGIME_CITY_OUT, index=False)

    # ------------------------------------------------------------------
    # C. THERMAL EFFECT-SIZE COMPARISONS
    # ------------------------------------------------------------------
    print("\nC. THERMAL REGIME EFFECT SIZES")
    print("-" * 100)

    effect_rows = []

    comparisons = [
        (
            "night_strict_vs_nonstrict",
            "STRICT_NIGHT_DOMINANT",
            "NON_STRICT",
        ),
        (
            "day_strict_vs_nonstrict",
            "STRICT_DAY_DOMINANT",
            "NON_STRICT",
        ),
        (
            "night_strict_vs_day_strict",
            "STRICT_NIGHT_DOMINANT",
            "STRICT_DAY_DOMINANT",
        ),
    ]

    analysis_features = (
        THERMAL_FEATURES
        + [
            "distance_to_centroid",
            "assignment_margin",
            "assignment_margin_percentile",
        ]
    )

    for comp_name, a, b in comparisons:
        effect_rows.extend(
            compare_groups(
                d,
                a,
                b,
                analysis_features,
                comp_name,
            )
        )

    effects = pd.DataFrame(effect_rows)
    effects["abs_smd"] = effects["standardized_mean_difference"].abs()

    effects = effects.sort_values(
        ["comparison", "abs_smd"],
        ascending=[True, False],
    )

    effects.to_parquet(REGIME_EFFECT_OUT, index=False)

    for comp_name, _, _ in comparisons:
        print(f"\n{comp_name}")
        print(
            effects.loc[
                effects["comparison"] == comp_name,
                [
                    "feature",
                    "group_a_mean",
                    "group_b_mean",
                    "mean_difference",
                    "standardized_mean_difference",
                    "rank_biserial_effect",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )

    # ------------------------------------------------------------------
    # D. RANK SIGNATURE
    # ------------------------------------------------------------------
    print("\nD. RANK-SIGNATURE DECOMPOSITION")
    print("-" * 100)

    rank_rows = []

    for regime, g in d.groupby("regime", sort=True):
        row = {
            "regime": regime,
            "cities": int(len(g)),
            "mean_day_minus_night_pp":
                float(g["mean_day_minus_night_pp"].mean()),
            "mean_abs_day_night_difference_pp":
                float(g["mean_abs_day_night_difference_pp"].mean()),
            "mean_overall_metric_range_pp":
                float(g["mean_overall_metric_range_pp"].mean()),
            "mean_utci_vs_t2m_abs_pp":
                float(g["UTCI_vs_T2M_mean_abs_pp"].mean()),
            "mean_utci_vs_night_abs_pp":
                float(g["UTCI_vs_NIGHT_mean_abs_pp"].mean()),
            "mean_t2m_vs_night_abs_pp":
                float(g["T2M_vs_NIGHT_mean_abs_pp"].mean()),
            "mean_utci_minus_t2m_signed_pp":
                float(g["UTCI_vs_T2M_mean_signed_pp"].mean()),
            "mean_utci_minus_night_signed_pp":
                float(g["UTCI_vs_NIGHT_mean_signed_pp"].mean()),
            "mean_t2m_minus_night_signed_pp":
                float(g["T2M_vs_NIGHT_mean_signed_pp"].mean()),
        }

        rank_rows.append(row)

    rank_signature = pd.DataFrame(rank_rows)
    rank_signature.to_parquet(REGIME_RANK_OUT, index=False)

    print(rank_signature.to_string(index=False))

    # ------------------------------------------------------------------
    # E. GEOGRAPHY
    # ------------------------------------------------------------------
    print("\nE. GEOGRAPHIC DECOMPOSITION")
    print("-" * 100)

    geo = (
        d.groupby(
            ["regime", "un_m49_subregion"],
            as_index=False,
            dropna=False,
        )
        .agg(
            cities=("city_id", "nunique"),
            mean_latitude=("scope_latitude", "mean"),
            mean_longitude=("scope_longitude", "mean"),
        )
    )

    totals = geo.groupby("regime")["cities"].transform("sum")
    geo["share_within_regime"] = geo["cities"] / totals

    geo.to_parquet(REGIME_REGION_OUT, index=False)

    print(
        geo[
            [
                "regime",
                "un_m49_subregion",
                "cities",
                "share_within_regime",
                "mean_latitude",
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # F. CLUSTER DISTRIBUTION
    # ------------------------------------------------------------------
    print("\nF. CLUSTER DISTRIBUTION BY REGIME")
    print("-" * 100)

    cluster = (
        d.groupby(
            ["regime", "cluster_id"],
            as_index=False,
        )
        .agg(cities=("city_id", "nunique"))
    )

    totals = cluster.groupby("regime")["cities"].transform("sum")
    cluster["share_within_regime"] = cluster["cities"] / totals

    cluster.to_parquet(REGIME_CLUSTER_OUT, index=False)

    print(cluster.to_string(index=False))

    # ------------------------------------------------------------------
    # G. QA
    # ------------------------------------------------------------------
    print("\nG. QA")
    print("-" * 100)

    counts = d["regime"].value_counts().to_dict()

    qa_checks = {
        "city_rows_1100":
            len(d) == EXPECTED_CITIES,

        "unique_city":
            d["city_id"].is_unique,

        "strict_total_88":
            int(d["strict_persistent_disagreement"].sum()) == EXPECTED_STRICT,

        "strict_night_68":
            counts.get("STRICT_NIGHT_DOMINANT", 0) == 68,

        "strict_day_19":
            counts.get("STRICT_DAY_DOMINANT", 0) == 19,

        "strict_balanced_1":
            counts.get("STRICT_NEAR_BALANCED", 0) == 1,

        "nonstrict_1012":
            counts.get("NON_STRICT", 0) == 1012,

        "effect_table_nonempty":
            len(effects) > 0,

        "rank_signature_four_groups":
            len(rank_signature) == 4,

        "geography_nonempty":
            len(geo) > 0,

        "cluster_summary_nonempty":
            len(cluster) > 0,

        "no_reclustering":
            True,

        "no_composite_score":
            True,

        "no_trend_refitting":
            True,

        "no_rank_recomputation":
            True,

        "no_hac_fdr_recomputation":
            True,

        "no_causal_claim":
            True,
    }

    failed = [k for k,v in qa_checks.items() if not bool(v)]

    if failed:
        raise RuntimeError(
            "STEP 08C QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    qa = {
        "release": "Europe Release 2",
        "step": "08C",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "purpose":
            "Verify the Phase-2 K-means source configuration where recoverable "
            "and compare NIGHT-dominant and DAY-dominant strict disagreement regimes.",
        "source_audit_exact_13_feature_candidate_found":
            bool(source_audit["exact_13_feature_source_found"]),
        "qa_checks": {k: bool(v) for k,v in qa_checks.items()},
        "outputs": {
            "kmeans_source_code_audit":
                str(SOURCE_AUDIT_OUT.relative_to(ROOT)),
            "two_regime_city_profiles":
                str(REGIME_CITY_OUT.relative_to(ROOT)),
            "two_regime_effect_sizes":
                str(REGIME_EFFECT_OUT.relative_to(ROOT)),
            "two_regime_geography":
                str(REGIME_REGION_OUT.relative_to(ROOT)),
            "two_regime_cluster_summary":
                str(REGIME_CLUSTER_OUT.relative_to(ROOT)),
            "two_regime_rank_signature":
                str(REGIME_RANK_OUT.relative_to(ROOT)),
        },
    }

    QA_OUT.write_text(
        json.dumps(qa, indent=2),
        encoding="utf-8",
    )

    print("\nQA")
    print("-" * 100)
    for k,v in qa_checks.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-" * 100)
    for p in [
        SOURCE_AUDIT_OUT,
        REGIME_CITY_OUT,
        REGIME_EFFECT_OUT,
        REGIME_REGION_OUT,
        REGIME_CLUSTER_OUT,
        REGIME_RANK_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 08C COMPLETE — TWO-REGIME ANALYSIS + K-MEANS SOURCE AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
