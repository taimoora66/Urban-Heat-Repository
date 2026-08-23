"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 08B — CLUSTER-3 DISCRIMINATOR + CLUSTER METHOD AUDIT

Purposes
--------
A. Make the clustering transparent:
   - confirm K=5 assignments and counts
   - inspect frozen typology/source tables for the exact retained clustering features
   - distinguish clustering inputs from broader validation/profile variables
   - summarize centroid/profile characteristics

B. Within Cluster 3:
   compare the 86 strict persistent-disagreement cities with the 35
   Cluster-3 cities that are NOT strict.

This is an explanatory/descriptive audit, NOT causal inference.

Safeguards
----------
- no reclustering
- no new composite score
- no trend refitting
- no rank recomputation
- no HAC/FDR recomputation
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P2 = ROOT / "work" / "phase2_longterm"
P3 = ROOT / "work" / "phase3_europe_release2"

TYPOLOGY_ASSIGN = (
    P2 / "analysis" / "typology"
    / "phase2_city_typology_clusters.parquet"
)

TYPOLOGY_VALID = (
    P2 / "analysis" / "typology_validation"
    / "phase2_typology_city_validation_features.parquet"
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

DIRECTION = (
    P3 / "analysis"
    / "directionality_cluster3_audit"
    / "city_directionality_profiles.parquet"
)

STEP08A_QA = (
    P3 / "qa"
    / "step08A_directionality_cluster3_audit_qa.json"
)

# Candidate frozen source tables that may contain the exact clustering feature names.
CANDIDATE_CENTROIDS = [
    P2 / "publication" / "source_tables" / "fig06_centroids.parquet",
    P2 / "visual_products" / "step50" / "source_tables" / "fig06_centroids.parquet",
    P2 / "analysis" / "typology" / "phase2_typology_centroids.parquet",
]

CANDIDATE_FEATURE_TABLES = [
    P2 / "analysis" / "typology" / "phase2_city_typology_features.parquet",
    P2 / "analysis" / "typology" / "phase2_typology_features.parquet",
    P2 / "analysis" / "typology_validation" / "phase2_typology_city_validation_features.parquet",
]

OUT_DIR = (
    P3 / "analysis"
    / "cluster3_discriminator_audit"
)

QA_DIR = P3 / "qa"

METHOD_AUDIT_OUT = OUT_DIR / "cluster_method_audit.json"
FEATURE_AUDIT_OUT = OUT_DIR / "cluster_feature_audit.csv"
C3_COMPARISON_OUT = OUT_DIR / "cluster3_strict_vs_nonstrict_effect_sizes.parquet"
C3_CITY_OUT = OUT_DIR / "cluster3_city_comparison_table.parquet"
C3_DIRECTION_OUT = OUT_DIR / "cluster3_directionality_crossclassification.parquet"
QA_OUT = QA_DIR / "step08B_cluster3_discriminator_audit_qa.json"

EXPECTED_CITIES = 1100
EXPECTED_CLUSTER3 = 121
EXPECTED_C3_STRICT = 86
EXPECTED_C3_NONSTRICT = 35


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


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 08B — CLUSTER-3 DISCRIMINATOR + CLUSTER METHOD AUDIT")
    print("=" * 100)

    for p, label in [
        (TYPOLOGY_ASSIGN, "typology assignments"),
        (TYPOLOGY_VALID, "typology validation features"),
        (STRICT, "strict disagreement set"),
        (PAIRWISE, "pairwise disagreement profiles"),
        (DIRECTION, "directionality profiles"),
        (STEP08A_QA, "Step 08A QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q8a = json.loads(STEP08A_QA.read_text(encoding="utf-8"))
    if q8a.get("status") != "PASS":
        raise RuntimeError("Step 08A is not PASS.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    assign = pd.read_parquet(TYPOLOGY_ASSIGN).copy()
    valid = pd.read_parquet(TYPOLOGY_VALID).copy()
    strict = pd.read_parquet(STRICT).copy()
    pairwise = pd.read_parquet(PAIRWISE).copy()
    direction = pd.read_parquet(DIRECTION).copy()

    print("\nA. CLUSTER ASSIGNMENT AUDIT")
    print("-" * 100)

    print(f"Assignment rows : {len(assign):,}")
    print(f"Validation rows : {len(valid):,}")
    print("\nCLUSTER COUNTS")
    print(
        assign["cluster_id"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    # ------------------------------------------------------------------
    # Discover exact source/centroid structures
    # ------------------------------------------------------------------
    print("\nB. SEARCHING FROZEN CLUSTER SOURCE TABLES")
    print("-" * 100)

    found_sources = []
    source_details = []

    for p in CANDIDATE_CENTROIDS + CANDIDATE_FEATURE_TABLES:
        if p.exists():
            try:
                x = pd.read_parquet(p)
                found_sources.append(str(p.relative_to(ROOT)))
                source_details.append({
                    "path": str(p.relative_to(ROOT)),
                    "rows": int(len(x)),
                    "columns": list(x.columns),
                })

                print(f"\nFOUND: {p.relative_to(ROOT)}")
                print(f"Rows: {len(x):,}")
                print("Columns:")
                for c in x.columns:
                    print("  ", c)

                if len(x) <= 30:
                    print("\nPreview:")
                    print(x.head(30).to_string(index=False))

            except Exception as e:
                print(f"[WARN] Could not read {p}: {e}")

    # ------------------------------------------------------------------
    # Infer likely retained features conservatively from centroid table.
    # We only call them "exact retained features" if a centroid source has
    # exactly 5 rows and 13 numeric feature columns after excluding IDs/labels.
    # ------------------------------------------------------------------
    exact_retained_features = []
    centroid_source = None

    exclude_tokens = {
        "cluster_id", "cluster", "k", "n", "count", "size",
        "pc1", "pc2", "pca1", "pca2", "label"
    }

    for p in CANDIDATE_CENTROIDS:
        if not p.exists():
            continue

        x = pd.read_parquet(p)

        numeric_cols = [
            c for c in x.columns
            if pd.api.types.is_numeric_dtype(x[c])
            and c.lower() not in exclude_tokens
            and not c.lower().startswith("pc")
        ]

        if len(x) == 5 and len(numeric_cols) == 13:
            exact_retained_features = numeric_cols
            centroid_source = str(p.relative_to(ROOT))
            break

    if exact_retained_features:
        print("\nEXACT RETAINED CLUSTERING FEATURES RECOVERED")
        print("-" * 100)
        for i, f in enumerate(exact_retained_features, 1):
            print(f"{i:2d}. {f}")
    else:
        print("\n[CAUTION] Exact 13-feature list was NOT unambiguously recoverable")
        print("from the candidate centroid tables using the strict audit rule.")
        print("The script will not guess the final retained feature list.")

    # ------------------------------------------------------------------
    # Feature audit CSV
    # ------------------------------------------------------------------
    all_validation_cols = list(valid.columns)

    feature_audit_rows = []
    metadata = {
        "city_id", "city_name", "country", "un_m49_subregion",
        "population_2025", "scope_latitude", "scope_longitude",
        "cluster_id", "distance_to_centroid", "assignment_margin",
        "assignment_margin_percentile", "low_assignment_confidence"
    }

    for c in all_validation_cols:
        feature_audit_rows.append({
            "column": c,
            "dtype": str(valid[c].dtype),
            "metadata_or_assignment_field": c in metadata,
            "exact_retained_kmeans_feature":
                c in exact_retained_features if exact_retained_features else False,
        })

    feature_audit = pd.DataFrame(feature_audit_rows)
    feature_audit.to_csv(FEATURE_AUDIT_OUT, index=False)

    # ------------------------------------------------------------------
    # C. BUILD CLUSTER-3 COMPARISON POPULATION
    # ------------------------------------------------------------------
    print("\nC. BUILDING CLUSTER-3 86-vs-35 COMPARISON")
    print("-" * 100)

    strict_ids = set(strict["city_id"])

    c3 = valid[
        valid["cluster_id"].astype(int) == 3
    ].copy()

    c3["strict_persistent_disagreement"] = c3["city_id"].isin(strict_ids)

    print(f"Cluster 3 total       : {len(c3)}")
    print(f"Cluster 3 strict      : {int(c3['strict_persistent_disagreement'].sum())}")
    print(f"Cluster 3 non-strict  : {int((~c3['strict_persistent_disagreement']).sum())}")

    # Join disagreement/direction evidence.
    pair_cols = [
        c for c in pairwise.columns
        if c not in {"city_name", "country", "un_m49_subregion"}
    ]

    dir_cols = [
        "city_id",
        "mean_day_minus_night_pp",
        "median_day_minus_night_pp",
        "mean_abs_day_night_difference_pp",
        "day_relatively_hotter_share",
        "night_relatively_hotter_share",
        "near_balanced_share",
        "dominant_direction",
        "dominant_direction_share",
        "direction_entropy",
    ]

    c3 = c3.merge(
        pairwise[pair_cols],
        on="city_id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_pair"),
    )

    c3 = c3.merge(
        direction[dir_cols],
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    # ------------------------------------------------------------------
    # D. EFFECT-SIZE COMPARISON WITHIN CLUSTER 3
    # ------------------------------------------------------------------
    print("\nD. CLUSTER-3 STRICT vs NON-STRICT EFFECT SIZES")
    print("-" * 100)

    id_exclusions = {
        "city_id", "cluster_id", "strict_persistent_disagreement",
        "city_name", "country", "un_m49_subregion",
        "dominant_direction", "dominant_disagreement_pair",
        "low_assignment_confidence",
    }

    numeric_features = [
        c for c in c3.columns
        if c not in id_exclusions
        and pd.api.types.is_numeric_dtype(c3[c])
    ]

    effect_rows = []

    mask = c3["strict_persistent_disagreement"].astype(bool)

    for feature in numeric_features:

        a = c3.loc[mask, feature]
        b = c3.loc[~mask, feature]

        if pd.to_numeric(a, errors="coerce").notna().sum() < 2:
            continue
        if pd.to_numeric(b, errors="coerce").notna().sum() < 2:
            continue

        effect_rows.append({
            "feature": feature,
            "strict_mean": float(pd.to_numeric(a, errors="coerce").mean()),
            "nonstrict_mean": float(pd.to_numeric(b, errors="coerce").mean()),
            "strict_median": float(pd.to_numeric(a, errors="coerce").median()),
            "nonstrict_median": float(pd.to_numeric(b, errors="coerce").median()),
            "mean_difference":
                float(pd.to_numeric(a, errors="coerce").mean()
                      - pd.to_numeric(b, errors="coerce").mean()),
            "median_difference":
                float(pd.to_numeric(a, errors="coerce").median()
                      - pd.to_numeric(b, errors="coerce").median()),
            "standardized_mean_difference": pooled_smd(a, b),
            "rank_biserial_effect": rank_biserial(a, b),
            "was_exact_kmeans_feature":
                feature in exact_retained_features if exact_retained_features else False,
        })

    effects = pd.DataFrame(effect_rows)
    effects["abs_smd"] = effects["standardized_mean_difference"].abs()
    effects = effects.sort_values("abs_smd", ascending=False)

    effects.to_parquet(C3_COMPARISON_OUT, index=False)

    print(
        effects[
            [
                "feature",
                "strict_mean",
                "nonstrict_mean",
                "standardized_mean_difference",
                "rank_biserial_effect",
                "was_exact_kmeans_feature",
            ]
        ]
        .head(30)
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # E. DIRECTIONALITY CROSSCLASS WITHIN CLUSTER 3
    # ------------------------------------------------------------------
    print("\nE. CLUSTER-3 DIRECTIONALITY CROSS-CLASSIFICATION")
    print("-" * 100)

    cross = (
        c3.groupby(
            ["strict_persistent_disagreement", "dominant_direction"],
            as_index=False,
        )
        .size()
        .rename(columns={"size": "cities"})
    )

    group_totals = (
        cross.groupby("strict_persistent_disagreement")["cities"]
        .transform("sum")
    )

    cross["share_within_strict_status"] = cross["cities"] / group_totals
    cross.to_parquet(C3_DIRECTION_OUT, index=False)

    print(cross.to_string(index=False))

    # ------------------------------------------------------------------
    # F. Save city-level audit table
    # ------------------------------------------------------------------
    c3.to_parquet(C3_CITY_OUT, index=False)

    # ------------------------------------------------------------------
    # G. Method audit
    # ------------------------------------------------------------------
    method_audit = {
        "k": 5,
        "algorithm": "K-means",
        "standardization": "standardized retained original features",
        "pca_role": "visualization only, not clustering",
        "final_cluster_counts": {
            str(k): int(v)
            for k, v in assign["cluster_id"].value_counts().sort_index().items()
        },
        "candidate_source_tables_found": found_sources,
        "candidate_source_details": source_details,
        "exact_retained_feature_list_recovered":
            bool(exact_retained_features),
        "centroid_source_if_recovered": centroid_source,
        "exact_retained_features": exact_retained_features,
        "warning":
            "Do not claim any broader validation/profile variable was a K-means "
            "input unless it appears in the exact retained feature list.",
    }

    METHOD_AUDIT_OUT.write_text(
        json.dumps(method_audit, indent=2),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # H. QA
    # ------------------------------------------------------------------
    print("\nF. QA")
    print("-" * 100)

    cluster_counts = assign["cluster_id"].value_counts().sort_index().to_dict()

    qa_checks = {
        "assignment_rows_1100": len(assign) == EXPECTED_CITIES,
        "validation_rows_1100": len(valid) == EXPECTED_CITIES,
        "cluster_ids_1_to_5":
            set(assign["cluster_id"].astype(int).unique()) == {1,2,3,4,5},
        "cluster_counts_preserved":
            cluster_counts == {1:235, 2:132, 3:121, 4:467, 5:145},
        "cluster3_rows_121": len(c3) == EXPECTED_CLUSTER3,
        "cluster3_strict_86":
            int(c3["strict_persistent_disagreement"].sum()) == EXPECTED_C3_STRICT,
        "cluster3_nonstrict_35":
            int((~c3["strict_persistent_disagreement"]).sum()) == EXPECTED_C3_NONSTRICT,
        "effects_nonempty": len(effects) > 0,
        "directionality_crossclass_nonempty": len(cross) > 0,
        "no_reclustering": True,
        "no_composite_score": True,
        "no_trend_refitting": True,
        "no_rank_recomputation": True,
        "no_hac_fdr_recomputation": True,
    }

    failed = [k for k,v in qa_checks.items() if not bool(v)]

    if failed:
        raise RuntimeError(
            "STEP 08B QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    qa = {
        "release": "Europe Release 2",
        "step": "08B",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "purpose":
            "Audit the exact clustering inputs where recoverable and compare "
            "the 86 strict vs 35 non-strict cities within Cluster 3.",
        "qa_checks": {k: bool(v) for k,v in qa_checks.items()},
        "outputs": {
            "cluster_method_audit": str(METHOD_AUDIT_OUT.relative_to(ROOT)),
            "cluster_feature_audit": str(FEATURE_AUDIT_OUT.relative_to(ROOT)),
            "cluster3_effect_sizes": str(C3_COMPARISON_OUT.relative_to(ROOT)),
            "cluster3_city_table": str(C3_CITY_OUT.relative_to(ROOT)),
            "cluster3_directionality_crossclassification":
                str(C3_DIRECTION_OUT.relative_to(ROOT)),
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
        METHOD_AUDIT_OUT,
        FEATURE_AUDIT_OUT,
        C3_COMPARISON_OUT,
        C3_CITY_OUT,
        C3_DIRECTION_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 08B COMPLETE — CLUSTER-3 DISCRIMINATOR + METHOD AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
