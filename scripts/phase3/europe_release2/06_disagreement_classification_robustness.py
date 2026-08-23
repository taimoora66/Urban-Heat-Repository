"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 06 — DISAGREEMENT CLASSIFICATION ROBUSTNESS & BOUNDARY AUDIT

Purpose
-------
Stress-test the Step-05 cross-metric disagreement persistence classes.

Step-05 used:
- magnitude threshold: >=20 percentile points
- recurrent persistence: >=20% of years
- persistent persistence: >=50% of years

This step varies BOTH:
A. disagreement magnitude threshold: 10, 15, 20, 25, 30 pp
B. persistence share threshold: 10%, 20%, 30%, 40%, 50%

It then quantifies:
- classification counts
- city-level stability across specifications
- transition matrices relative to the Step-05 baseline
- boundary cases
- subregional robustness
- which cities remain persistent under stricter definitions

No composite score is created.
No trends, ranks, HAC/FDR, or clusters are recomputed.
"""

from __future__ import annotations

import json
from itertools import product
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

STEP05_CITY = (
    P3 / "analysis" / "city_evidence_profiles"
    / "city_disagreement_persistence.parquet"
)

STEP05_QA = (
    P3 / "qa" / "step05_city_evidence_profiles_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "disagreement_classification_robustness"
)

QA_DIR = P3 / "qa"

GRID_OUT = OUT_DIR / "classification_grid_summary.parquet"
CITY_SPEC_OUT = OUT_DIR / "city_classification_by_specification.parquet"
CITY_STABILITY_OUT = OUT_DIR / "city_classification_stability.parquet"
TRANSITION_OUT = OUT_DIR / "baseline_transition_matrix.parquet"
BOUNDARY_OUT = OUT_DIR / "baseline_boundary_audit.parquet"
REGION_OUT = OUT_DIR / "subregion_classification_robustness.parquet"
STRICT_OUT = OUT_DIR / "strict_persistent_disagreement_cities.parquet"
QA_OUT = QA_DIR / "step06_disagreement_classification_robustness_qa.json"

EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_ROWS = 38500

MAG_THRESHOLDS = [10.0, 15.0, 20.0, 25.0, 30.0]
PERSISTENCE_THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]

BASE_MAG = 20.0
BASE_RECURRENT_SHARE = 0.20
BASE_PERSISTENT_SHARE = 0.50


def classify(share: float, recurrent_share: float, persistent_share: float) -> str:
    if share >= persistent_share:
        return "persistent"
    if share >= recurrent_share:
        return "recurrent"
    return "low_frequency"


def normalized_entropy(labels: pd.Series) -> float:
    s = labels.dropna().astype(str)
    if len(s) == 0:
        return np.nan
    p = s.value_counts(normalize=True)
    if len(p) == 1:
        return 0.0
    h = float(-(p * np.log(p)).sum())
    hmax = float(np.log(len(p)))
    return h / hmax if hmax > 0 else 0.0


def longest_true_run(years, flags) -> int:
    z = pd.DataFrame({"year": years, "flag": flags}).sort_values("year")
    best = 0
    cur = 0
    prev = None
    for yr, f in zip(z["year"], z["flag"]):
        if bool(f):
            if prev is not None and int(yr) == int(prev) + 1:
                cur += 1
            else:
                cur = 1
            best = max(best, cur)
            prev = int(yr)
        else:
            cur = 0
            prev = None
    return int(best)


def main():
    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 06 — DISAGREEMENT CLASSIFICATION ROBUSTNESS & BOUNDARY AUDIT")
    print("=" * 100)

    if not ANNUAL.exists():
        raise FileNotFoundError(ANNUAL)
    if not STEP05_CITY.exists():
        raise FileNotFoundError(STEP05_CITY)
    if not STEP05_QA.exists():
        raise FileNotFoundError(STEP05_QA)

    q5 = json.loads(STEP05_QA.read_text(encoding="utf-8"))
    if q5.get("status") != "PASS":
        raise RuntimeError("Step 05 is not PASS.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    annual = pd.read_parquet(ANNUAL).copy()
    baseline = pd.read_parquet(STEP05_CITY).copy()

    print("\nSOURCES")
    print("-" * 100)
    print(f"Annual panel  : {len(annual):,}")
    print(f"Baseline city : {len(baseline):,}")

    if len(annual) != EXPECTED_ROWS:
        raise RuntimeError("Unexpected annual-panel row count.")
    if annual.city_id.nunique() != EXPECTED_CITIES:
        raise RuntimeError("Unexpected city count.")
    if annual.year.nunique() != EXPECTED_YEARS:
        raise RuntimeError("Unexpected year count.")

    required = [
        "city_id", "year", "city_name", "country",
        "un_m49_subregion", "metric_percentile_range"
    ]
    missing = sorted(set(required) - set(annual.columns))
    if missing:
        raise KeyError("Missing annual columns:\n" + "\n".join(missing))

    # ------------------------------------------------------------------
    # A. BUILD CITY × SPECIFICATION CLASSIFICATIONS
    # ------------------------------------------------------------------
    print("\nA. BUILDING CLASSIFICATION GRID")
    print("-" * 100)

    city_spec_rows = []
    grid_rows = []

    grouped = list(
        annual.groupby(
            ["city_id", "city_name", "country", "un_m49_subregion"],
            sort=True
        )
    )

    for mag, persistence in product(MAG_THRESHOLDS, PERSISTENCE_THRESHOLDS):

        # For a 3-class structure, recurrent threshold is capped below persistent.
        recurrent_share = min(BASE_RECURRENT_SHARE, persistence)

        class_counts = {
            "persistent": 0,
            "recurrent": 0,
            "low_frequency": 0,
        }

        for keys, g in grouped:
            cid, cname, country, region = keys

            spread = pd.to_numeric(
                g["metric_percentile_range"], errors="coerce"
            )

            flag = spread >= mag
            share = float(flag.mean())
            n_years = int(flag.sum())
            longest = longest_true_run(g["year"], flag)

            cls = classify(
                share=share,
                recurrent_share=recurrent_share,
                persistent_share=persistence,
            )

            class_counts[cls] += 1

            city_spec_rows.append({
                "city_id": cid,
                "city_name": cname,
                "country": country,
                "un_m49_subregion": region,
                "magnitude_threshold_pp": mag,
                "persistent_share_threshold": persistence,
                "recurrent_share_threshold": recurrent_share,
                "disagreement_years": n_years,
                "disagreement_share": share,
                "longest_run": longest,
                "classification": cls,
            })

        grid_rows.append({
            "magnitude_threshold_pp": mag,
            "persistent_share_threshold": persistence,
            "recurrent_share_threshold": recurrent_share,
            "persistent_cities": class_counts["persistent"],
            "recurrent_cities": class_counts["recurrent"],
            "low_frequency_cities": class_counts["low_frequency"],
            "persistent_share_cities": class_counts["persistent"] / EXPECTED_CITIES,
            "recurrent_share_cities": class_counts["recurrent"] / EXPECTED_CITIES,
            "low_frequency_share_cities": class_counts["low_frequency"] / EXPECTED_CITIES,
        })

    city_spec = pd.DataFrame(city_spec_rows)
    grid = pd.DataFrame(grid_rows)

    city_spec.to_parquet(CITY_SPEC_OUT, index=False)
    grid.to_parquet(GRID_OUT, index=False)

    print(
        grid[
            [
                "magnitude_threshold_pp",
                "persistent_share_threshold",
                "persistent_cities",
                "recurrent_cities",
                "low_frequency_cities",
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # B. BASELINE REPRODUCTION
    # ------------------------------------------------------------------
    print("\nB. REPRODUCING STEP-05 BASELINE")
    print("-" * 100)

    base_spec = city_spec[
        (city_spec["magnitude_threshold_pp"] == BASE_MAG)
        &
        (city_spec["persistent_share_threshold"] == BASE_PERSISTENT_SHARE)
    ].copy()

    # Recurrent threshold in Step-05 is 0.20.
    # Under the grid above this remains 0.20.
    baseline_map = {
        "persistent_cross_metric_disagreement": "persistent",
        "recurrent_cross_metric_disagreement": "recurrent",
        "mostly_cross_metric_concordant": "low_frequency",
    }

    base_compare = baseline[
        ["city_id", "cross_metric_disagreement_persistence_class"]
    ].copy()

    base_compare["step05_class"] = (
        base_compare["cross_metric_disagreement_persistence_class"]
        .map(baseline_map)
    )

    base_compare = base_compare.merge(
        base_spec[["city_id", "classification"]],
        on="city_id",
        how="inner",
        validate="one_to_one",
    )

    baseline_match = (
        base_compare["step05_class"]
        == base_compare["classification"]
    ).all()

    print(
        "Step-05 baseline exact reproduction:",
        bool(baseline_match)
    )

    if not baseline_match:
        raise RuntimeError(
            "Step-06 could not reproduce Step-05 baseline classifications."
        )

    # ------------------------------------------------------------------
    # C. CITY-LEVEL SPECIFICATION STABILITY
    # ------------------------------------------------------------------
    print("\nC. CITY-LEVEL SPECIFICATION STABILITY")
    print("-" * 100)

    stability_rows = []

    for keys, g in city_spec.groupby(
        ["city_id", "city_name", "country", "un_m49_subregion"],
        sort=True,
    ):
        cid, cname, country, region = keys

        counts = g["classification"].value_counts()
        modal = str(counts.index[0])
        modal_share = float(counts.iloc[0] / len(g))

        stability_rows.append({
            "city_id": cid,
            "city_name": cname,
            "country": country,
            "un_m49_subregion": region,
            "n_specifications": int(len(g)),
            "modal_classification": modal,
            "modal_classification_share": modal_share,
            "classification_entropy": normalized_entropy(g["classification"]),
            "n_persistent_specs": int((g["classification"] == "persistent").sum()),
            "n_recurrent_specs": int((g["classification"] == "recurrent").sum()),
            "n_low_frequency_specs": int((g["classification"] == "low_frequency").sum()),
            "persistent_in_all_specs": bool((g["classification"] == "persistent").all()),
            "persistent_in_no_specs": bool((g["classification"] != "persistent").all()),
            "persistent_in_at_least_half_specs":
                bool((g["classification"] == "persistent").mean() >= 0.50),
            "stable_modal_ge_80pct": bool(modal_share >= 0.80),
        })

    stability = pd.DataFrame(stability_rows)
    stability.to_parquet(CITY_STABILITY_OUT, index=False)

    print(
        stability[
            "modal_classification"
        ]
        .value_counts()
        .rename_axis("modal_class")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    print("\nSpecification-stable cities (modal share >=80%):")
    print(
        stability["stable_modal_ge_80pct"]
        .value_counts()
        .rename_axis("stable")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # D. TRANSITIONS RELATIVE TO STEP-05 BASELINE
    # ------------------------------------------------------------------
    print("\nD. TRANSITIONS RELATIVE TO STEP-05 BASELINE")
    print("-" * 100)

    transition_rows = []

    base_labels = base_compare[
        ["city_id", "step05_class"]
    ]

    for mag, persistence in product(MAG_THRESHOLDS, PERSISTENCE_THRESHOLDS):
        spec = city_spec[
            (city_spec["magnitude_threshold_pp"] == mag)
            &
            (city_spec["persistent_share_threshold"] == persistence)
        ][["city_id", "classification"]]

        z = base_labels.merge(
            spec,
            on="city_id",
            how="inner",
            validate="one_to_one",
        )

        ct = (
            z.groupby(["step05_class", "classification"])
            .size()
            .reset_index(name="cities")
        )

        ct["magnitude_threshold_pp"] = mag
        ct["persistent_share_threshold"] = persistence

        transition_rows.append(ct)

    transitions = pd.concat(transition_rows, ignore_index=True)
    transitions.to_parquet(TRANSITION_OUT, index=False)

    # ------------------------------------------------------------------
    # E. BOUNDARY AUDIT AROUND STEP-05
    # ------------------------------------------------------------------
    print("\nE. BASELINE BOUNDARY AUDIT")
    print("-" * 100)

    # Compute exact baseline share at >=20 pp.
    baseline_share = (
        annual.assign(
            baseline_flag=annual["metric_percentile_range"] >= BASE_MAG
        )
        .groupby(
            ["city_id", "city_name", "country", "un_m49_subregion"],
            as_index=False
        )
        .agg(
            disagreement_share_20=("baseline_flag", "mean"),
            disagreement_years_20=("baseline_flag", "sum"),
            mean_metric_range=("metric_percentile_range", "mean"),
            median_metric_range=("metric_percentile_range", "median"),
        )
    )

    boundary = baseline_share.merge(
        baseline[
            [
                "city_id",
                "cross_metric_disagreement_persistence_class",
            ]
        ],
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    # Distance from persistence boundaries in SHARE units.
    boundary["distance_to_recurrent_boundary"] = (
        boundary["disagreement_share_20"]
        - BASE_RECURRENT_SHARE
    ).abs()

    boundary["distance_to_persistent_boundary"] = (
        boundary["disagreement_share_20"]
        - BASE_PERSISTENT_SHARE
    ).abs()

    boundary["near_recurrent_boundary_5pp_share"] = (
        boundary["distance_to_recurrent_boundary"] <= 0.05
    )

    boundary["near_persistent_boundary_5pp_share"] = (
        boundary["distance_to_persistent_boundary"] <= 0.05
    )

    boundary["near_any_baseline_boundary"] = (
        boundary["near_recurrent_boundary_5pp_share"]
        |
        boundary["near_persistent_boundary_5pp_share"]
    )

    boundary.to_parquet(BOUNDARY_OUT, index=False)

    print(
        boundary[
            "near_any_baseline_boundary"
        ]
        .value_counts()
        .rename_axis("near_boundary")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # F. SUBREGIONAL ROBUSTNESS
    # ------------------------------------------------------------------
    print("\nF. SUBREGIONAL ROBUSTNESS")
    print("-" * 100)

    region_rows = []

    for (region, mag, persistence), g in city_spec.groupby(
        [
            "un_m49_subregion",
            "magnitude_threshold_pp",
            "persistent_share_threshold",
        ],
        dropna=False,
        sort=True,
    ):
        region_rows.append({
            "un_m49_subregion":
                "Missing" if pd.isna(region) else str(region),
            "magnitude_threshold_pp": mag,
            "persistent_share_threshold": persistence,
            "cities": int(g["city_id"].nunique()),
            "persistent_share": float((g["classification"] == "persistent").mean()),
            "recurrent_share": float((g["classification"] == "recurrent").mean()),
            "low_frequency_share": float((g["classification"] == "low_frequency").mean()),
        })

    region = pd.DataFrame(region_rows)
    region.to_parquet(REGION_OUT, index=False)

    # Print a compact strict-vs-baseline regional comparison.
    compact = region[
        (
            (region["magnitude_threshold_pp"] == 20)
            &
            (region["persistent_share_threshold"] == 0.50)
        )
        |
        (
            (region["magnitude_threshold_pp"] == 30)
            &
            (region["persistent_share_threshold"] == 0.50)
        )
    ].copy()

    print(
        compact[
            [
                "un_m49_subregion",
                "magnitude_threshold_pp",
                "persistent_share",
                "recurrent_share",
                "low_frequency_share",
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # G. STRICT PERSISTENT SET
    # ------------------------------------------------------------------
    print("\nG. STRICT PERSISTENT DISAGREEMENT SET")
    print("-" * 100)

    # Deliberately strict definition:
    # >=30 pp disagreement in >=50% of years.
    strict = city_spec[
        (city_spec["magnitude_threshold_pp"] == 30)
        &
        (city_spec["persistent_share_threshold"] == 0.50)
        &
        (city_spec["classification"] == "persistent")
    ].copy()

    strict.to_parquet(STRICT_OUT, index=False)

    print(f"Strict persistent cities: {len(strict)}")

    # ------------------------------------------------------------------
    # H. QA
    # ------------------------------------------------------------------
    print("\nH. QA")
    print("-" * 100)

    expected_specs = len(MAG_THRESHOLDS) * len(PERSISTENCE_THRESHOLDS)

    qa_checks = {
        "annual_rows_38500": len(annual) == EXPECTED_ROWS,
        "annual_cities_1100": annual.city_id.nunique() == EXPECTED_CITIES,
        "annual_years_35": annual.year.nunique() == EXPECTED_YEARS,
        "baseline_rows_1100": len(baseline) == EXPECTED_CITIES,
        "specification_count_25": expected_specs == 25,
        "city_spec_rows_expected":
            len(city_spec) == EXPECTED_CITIES * expected_specs,
        "grid_rows_25": len(grid) == expected_specs,
        "baseline_reproduced_exactly": bool(baseline_match),
        "stability_rows_1100": len(stability) == EXPECTED_CITIES,
        "stability_unique_city": stability.city_id.is_unique,
        "boundary_rows_1100": len(boundary) == EXPECTED_CITIES,
        "strict_set_not_larger_than_baseline":
            len(strict) <= int(
                (
                    baseline[
                        "cross_metric_disagreement_persistence_class"
                    ]
                    == "persistent_cross_metric_disagreement"
                ).sum()
            ),
        "class_values_valid":
            set(city_spec["classification"].unique())
            <= {"persistent", "recurrent", "low_frequency"},
        "shares_bounded":
            grid[
                [
                    "persistent_share_cities",
                    "recurrent_share_cities",
                    "low_frequency_share_cities",
                ]
            ].apply(lambda s: s.between(0, 1).all()).all(),
        "no_composite_score": True,
        "no_trend_refitting": True,
        "no_rank_recomputation": True,
        "no_hac_fdr_recomputation": True,
        "no_clustering_rerun": True,
    }

    failed = [k for k, v in qa_checks.items() if not bool(v)]

    if failed:
        raise RuntimeError(
            "STEP 06 QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    qa = {
        "release": "Europe Release 2",
        "step": "06",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "purpose":
            "Adversarial robustness audit of Step-05 cross-metric "
            "disagreement persistence classifications.",
        "baseline_definition": {
            "magnitude_threshold_pp": BASE_MAG,
            "recurrent_share_threshold": BASE_RECURRENT_SHARE,
            "persistent_share_threshold": BASE_PERSISTENT_SHARE,
        },
        "tested_magnitude_thresholds_pp": MAG_THRESHOLDS,
        "tested_persistence_thresholds": PERSISTENCE_THRESHOLDS,
        "boundary_definition":
            "Within 0.05 of the recurrent or persistent year-share boundary.",
        "strict_persistent_definition":
            ">=30 percentile-point disagreement in >=50% of years.",
        "qa_checks": {k: bool(v) for k, v in qa_checks.items()},
        "outputs": {
            "classification_grid_summary": str(GRID_OUT.relative_to(ROOT)),
            "city_classification_by_specification": str(CITY_SPEC_OUT.relative_to(ROOT)),
            "city_classification_stability": str(CITY_STABILITY_OUT.relative_to(ROOT)),
            "baseline_transition_matrix": str(TRANSITION_OUT.relative_to(ROOT)),
            "baseline_boundary_audit": str(BOUNDARY_OUT.relative_to(ROOT)),
            "subregion_classification_robustness": str(REGION_OUT.relative_to(ROOT)),
            "strict_persistent_disagreement_cities": str(STRICT_OUT.relative_to(ROOT)),
        },
    }

    QA_OUT.write_text(json.dumps(qa, indent=2), encoding="utf-8")

    print("\nQA")
    print("-" * 100)
    for k, v in qa_checks.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-" * 100)
    for p in [
        GRID_OUT,
        CITY_SPEC_OUT,
        CITY_STABILITY_OUT,
        TRANSITION_OUT,
        BOUNDARY_OUT,
        REGION_OUT,
        STRICT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 06 COMPLETE — DISAGREEMENT CLASSIFICATION ROBUSTNESS")
    print("=" * 100)


if __name__ == "__main__":
    main()
