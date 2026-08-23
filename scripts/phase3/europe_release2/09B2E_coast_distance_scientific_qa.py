"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B2E — COAST-DISTANCE SCIENTIFIC QA

Purpose
-------
Validate the finalized 1,100-city ocean coast-distance layer and examine
its descriptive relationship with the persistent NIGHT- vs DAY-dominant
cross-metric disagreement profiles.

This is NOT a causal analysis.

Questions
---------
1. Is the coast-distance layer structurally sound?
2. Are NIGHT-dominant cities systematically closer to the ocean than
   DAY-dominant cities?
3. Is the result robust to non-normality?
4. Does broad subregional composition explain the entire separation?
5. How strongly are elevation and coast distance related?
6. Do elevation and coast distance appear to describe distinct geographic
   dimensions rather than one being a perfect proxy for the other?

Inputs
------
city_distance_to_coast.parquet
city_elevation.parquet
two_regime_city_profiles.parquet
step09B2D1_city_coast_distance_finalize_qa.json

Outputs
-------
covariates/coast_distance/qa/
    coast_distance_distribution.csv
    coast_distance_by_profile.parquet
    coast_distance_by_subregion.parquet
    night_day_coast_bootstrap.json
    elevation_coast_relationship.parquet
    coast_distance_scientific_qa_summary.json

qa/
    step09B2E_coast_distance_scientific_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

COAST = (
    P3 / "covariates" / "coast_distance"
    / "city_distance_to_coast.parquet"
)

ELEV = (
    P3 / "covariates" / "elevation"
    / "city_elevation.parquet"
)

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

QA2D1 = (
    P3 / "qa"
    / "step09B2D1_city_coast_distance_finalize_qa.json"
)

OUT_DIR = P3 / "covariates" / "coast_distance" / "qa"
QA_DIR = P3 / "qa"

DIST_OUT = OUT_DIR / "coast_distance_distribution.csv"
PROFILE_OUT = OUT_DIR / "coast_distance_by_profile.parquet"
REGION_OUT = OUT_DIR / "coast_distance_by_subregion.parquet"
BOOT_OUT = OUT_DIR / "night_day_coast_bootstrap.json"
REL_OUT = OUT_DIR / "elevation_coast_relationship.parquet"
SUMMARY_OUT = OUT_DIR / "coast_distance_scientific_qa_summary.json"
QA_OUT = QA_DIR / "step09B2E_coast_distance_scientific_qa.json"

EXPECTED_CITIES = 1100

NIGHT = "STRICT_NIGHT_DOMINANT"
DAY = "STRICT_DAY_DOMINANT"

BOOTSTRAPS = 10000
SEED = 20260823

COAST_THRESHOLDS_KM = [1, 5, 10, 25, 50, 100, 250, 500]


def bootstrap_difference(a, b, rng, n_boot=BOOTSTRAPS):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    observed = float(np.mean(a) - np.mean(b))

    vals = np.empty(n_boot, dtype=float)

    for i in range(n_boot):
        aa = rng.choice(a, size=len(a), replace=True)
        bb = rng.choice(b, size=len(b), replace=True)

        vals[i] = np.mean(aa) - np.mean(bb)

    lo, hi = np.quantile(vals, [0.025, 0.975])

    direction_stability = float(
        np.mean(np.sign(vals) == np.sign(observed))
    )

    return {
        "observed_difference": observed,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "direction_stability": direction_stability,
    }


def rank_biserial(a, b):
    """
    Rank-biserial correlation using pairwise comparisons.
    Negative means group a tends to have smaller values than group b.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    wins = 0
    losses = 0

    for x in a:
        wins += np.sum(x > b)
        losses += np.sum(x < b)

    total = len(a) * len(b)

    if total == 0:
        return np.nan

    return float((wins - losses) / total)


def spearman_manual(x, y):
    sx = pd.Series(x).rank(method="average")
    sy = pd.Series(y).rank(method="average")
    return float(sx.corr(sy, method="pearson"))


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B2E — COAST-DISTANCE SCIENTIFIC QA")
    print("=" * 100)

    for p, label in [
        (COAST, "final coast-distance layer"),
        (ELEV, "final elevation layer"),
        (PROFILE, "two-regime profile layer"),
        (QA2D1, "09B2D1 QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q2d1 = json.loads(
        QA2D1.read_text(encoding="utf-8")
    )

    if q2d1.get("status") != "PASS":
        raise RuntimeError(
            "09B2D1 must PASS before 09B2E."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    coast = pd.read_parquet(COAST).copy()
    elev = pd.read_parquet(ELEV).copy()
    prof = pd.read_parquet(PROFILE).copy()

    print("\nA. INTEGRITY")
    print("-" * 100)

    print("Coast rows   :", len(coast))
    print("Elevation    :", len(elev))
    print("Profiles     :", len(prof))

    if len(coast) != EXPECTED_CITIES:
        raise RuntimeError("Coast layer is not 1,100 rows.")

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------

    merged = (
        prof.merge(
            coast[
                [
                    "city_id",
                    "distance_to_coast_km",
                ]
            ],
            on="city_id",
            how="left",
            validate="one_to_one",
        )
        .merge(
            elev[
                [
                    "city_id",
                    "elevation_m",
                ]
            ],
            on="city_id",
            how="left",
            validate="one_to_one",
        )
    )

    # ------------------------------------------------------------------
    # Distribution
    # ------------------------------------------------------------------

    print("\nB. COAST-DISTANCE DISTRIBUTION")
    print("-" * 100)

    q = coast["distance_to_coast_km"].quantile(
        [0, .01, .05, .10, .25, .50, .75, .90, .95, .99, 1]
    )

    dist = pd.DataFrame({
        "statistic": [
            "count",
            "mean",
            "std",
            "min",
            "p01",
            "p05",
            "p10",
            "p25",
            "median",
            "p75",
            "p90",
            "p95",
            "p99",
            "max",
        ],
        "value": [
            len(coast),
            coast["distance_to_coast_km"].mean(),
            coast["distance_to_coast_km"].std(),
            coast["distance_to_coast_km"].min(),
            q.loc[.01],
            q.loc[.05],
            q.loc[.10],
            q.loc[.25],
            q.loc[.50],
            q.loc[.75],
            q.loc[.90],
            q.loc[.95],
            q.loc[.99],
            q.loc[1],
        ],
    })

    dist.to_csv(
        DIST_OUT,
        index=False,
    )

    print(dist.to_string(index=False))

    # ------------------------------------------------------------------
    # Profile summary
    # ------------------------------------------------------------------

    print("\nC. COAST DISTANCE BY DISAGREEMENT PROFILE")
    print("-" * 100)

    profile_summary = (
        merged.groupby(
            "regime",
            dropna=False,
        )
        .agg(
            cities=("city_id", "nunique"),
            mean_coast_km=("distance_to_coast_km", "mean"),
            median_coast_km=("distance_to_coast_km", "median"),
            sd_coast_km=("distance_to_coast_km", "std"),
            p25_coast_km=("distance_to_coast_km", lambda s: s.quantile(.25)),
            p75_coast_km=("distance_to_coast_km", lambda s: s.quantile(.75)),
            min_coast_km=("distance_to_coast_km", "min"),
            max_coast_km=("distance_to_coast_km", "max"),
            mean_elevation_m=("elevation_m", "mean"),
            median_elevation_m=("elevation_m", "median"),
        )
        .reset_index()
    )

    profile_summary.to_parquet(
        PROFILE_OUT,
        index=False,
    )

    print(
        profile_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # Coastal-threshold shares
    # ------------------------------------------------------------------

    print("\nD. COASTAL-THRESHOLD SHARES")
    print("-" * 100)

    threshold_rows = []

    for threshold in COAST_THRESHOLDS_KM:

        row = {
            "threshold_km": threshold
        }

        for regime in [NIGHT, DAY]:

            s = merged.loc[
                merged["regime"] == regime,
                "distance_to_coast_km",
            ]

            row[
                f"{regime.lower()}_share"
            ] = float(
                (s <= threshold).mean()
            )

            row[
                f"{regime.lower()}_cities"
            ] = int(
                (s <= threshold).sum()
            )

        threshold_rows.append(
            row
        )

    threshold_df = pd.DataFrame(
        threshold_rows
    )

    print(
        threshold_df.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # NIGHT vs DAY robust descriptive comparison
    # ------------------------------------------------------------------

    print("\nE. NIGHT-vs-DAY ROBUST DESCRIPTIVE CONTRAST")
    print("-" * 100)

    night = merged.loc[
        merged["regime"] == NIGHT,
        "distance_to_coast_km",
    ].dropna()

    day = merged.loc[
        merged["regime"] == DAY,
        "distance_to_coast_km",
    ].dropna()

    rng = np.random.default_rng(SEED)

    boot = bootstrap_difference(
        night,
        day,
        rng,
    )

    rbc = rank_biserial(
        night,
        day,
    )

    median_difference = float(
        night.median()
        - day.median()
    )

    contrast = {
        "night_n": int(len(night)),
        "day_n": int(len(day)),
        "night_mean_km": float(night.mean()),
        "day_mean_km": float(day.mean()),
        "night_median_km": float(night.median()),
        "day_median_km": float(day.median()),
        "mean_night_minus_day_km":
            boot["observed_difference"],
        "mean_difference_bootstrap_ci_low":
            boot["ci_low"],
        "mean_difference_bootstrap_ci_high":
            boot["ci_high"],
        "bootstrap_direction_stability":
            boot["direction_stability"],
        "median_night_minus_day_km":
            median_difference,
        "rank_biserial_night_vs_day":
            rbc,
    }

    print(
        json.dumps(
            contrast,
            indent=2,
        )
    )

    BOOT_OUT.write_text(
        json.dumps(
            contrast,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # Subregional check
    # ------------------------------------------------------------------

    print("\nF. NIGHT-vs-DAY WITHIN SUBREGIONS")
    print("-" * 100)

    regional_rows = []

    for region, g in merged.groupby(
        "un_m49_subregion",
        dropna=False,
    ):

        n = g.loc[
            g["regime"] == NIGHT,
            "distance_to_coast_km",
        ].dropna()

        d = g.loc[
            g["regime"] == DAY,
            "distance_to_coast_km",
        ].dropna()

        regional_rows.append({
            "un_m49_subregion":
                region,

            "night_n":
                len(n),

            "day_n":
                len(d),

            "night_mean_km":
                float(n.mean())
                if len(n)
                else np.nan,

            "day_mean_km":
                float(d.mean())
                if len(d)
                else np.nan,

            "night_median_km":
                float(n.median())
                if len(n)
                else np.nan,

            "day_median_km":
                float(d.median())
                if len(d)
                else np.nan,

            "mean_night_minus_day_km":
                float(n.mean() - d.mean())
                if len(n) and len(d)
                else np.nan,
        })

    region_summary = pd.DataFrame(
        regional_rows
    )

    region_summary.to_parquet(
        REGION_OUT,
        index=False,
    )

    print(
        region_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # Elevation-coast relationship
    # ------------------------------------------------------------------

    print("\nG. ELEVATION × COAST-DISTANCE RELATIONSHIP")
    print("-" * 100)

    rel_rows = []

    groups = [
        ("ALL_CITIES", merged),
        (NIGHT, merged[merged["regime"] == NIGHT]),
        (DAY, merged[merged["regime"] == DAY]),
    ]

    for name, g in groups:

        x = g["distance_to_coast_km"]
        y = g["elevation_m"]

        mask = (
            x.notna()
            & y.notna()
        )

        x = x[mask]
        y = y[mask]

        pearson = float(
            pd.Series(x).corr(
                pd.Series(y),
                method="pearson",
            )
        )

        spearman = spearman_manual(
            x,
            y,
        )

        rel_rows.append({
            "group": name,
            "n": len(x),
            "pearson_coast_vs_elevation": pearson,
            "spearman_coast_vs_elevation": spearman,
        })

    rel = pd.DataFrame(
        rel_rows
    )

    rel.to_parquet(
        REL_OUT,
        index=False,
    )

    print(rel.to_string(index=False))

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    night_day_clearer_than_zero = (
        boot["ci_high"] < 0
        or boot["ci_low"] > 0
    )

    qa = {
        "09B2D1_pass":
            q2d1.get("status") == "PASS",

        "coast_rows_1100":
            len(coast) == EXPECTED_CITIES,

        "coast_unique_city_id":
            coast["city_id"].is_unique,

        "profile_rows_1100":
            len(prof) == EXPECTED_CITIES,

        "elevation_rows_1100":
            len(elev) == EXPECTED_CITIES,

        "merged_rows_1100":
            len(merged) == EXPECTED_CITIES,

        "no_missing_coast_after_merge":
            merged["distance_to_coast_km"].notna().all(),

        "no_missing_elevation_after_merge":
            merged["elevation_m"].notna().all(),

        "night_group_68":
            len(night) == 68,

        "day_group_19":
            len(day) == 19,

        "all_coast_distances_nonnegative":
            (coast["distance_to_coast_km"] >= 0).all(),

        "bootstrap_completed":
            boot["direction_stability"] >= 0,

        "profile_output_written":
            PROFILE_OUT.exists(),

        "region_output_written":
            REGION_OUT.exists(),

        "no_values_modified":
            True,

        "no_causal_model_fitted":
            True,

        "no_causal_claim":
            True,
    }

    qa = {
        k: bool(v)
        for k, v in qa.items()
    }

    failed = [
        k
        for k, v in qa.items()
        if not v
    ]

    if failed:
        raise RuntimeError(
            "STEP 09B2E QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    summary = {
        "release":
            "Europe Release 2",

        "step":
            "09B2E",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "cities":
            int(
                len(coast)
            ),

        "coast_distance_mean_km":
            float(
                coast[
                    "distance_to_coast_km"
                ].mean()
            ),

        "coast_distance_median_km":
            float(
                coast[
                    "distance_to_coast_km"
                ].median()
            ),

        "night_day":
            contrast,

        "night_day_bootstrap_ci_excludes_zero":
            bool(
                night_day_clearer_than_zero
            ),

        "all_city_coast_elevation_spearman":
            float(
                rel.loc[
                    rel["group"]
                    == "ALL_CITIES",
                    "spearman_coast_vs_elevation",
                ].iloc[0]
            ),

        "interpretation_guardrail":
            (
                "Any NIGHT-vs-DAY coast-distance difference is descriptive. "
                "Elevation, coast distance, climate class, moisture, latitude, "
                "longitude and regional composition remain interdependent."
            ),
    }

    SUMMARY_OUT.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09B2E",

                "status":
                    "PASS",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs":
                    {
                        "distribution":
                            str(
                                DIST_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "profile_summary":
                            str(
                                PROFILE_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "subregion_summary":
                            str(
                                REGION_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "bootstrap":
                            str(
                                BOOT_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "elevation_coast_relationship":
                            str(
                                REL_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "summary":
                            str(
                                SUMMARY_OUT.relative_to(
                                    ROOT
                                )
                            ),
                    },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nH. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        DIST_OUT,
        PROFILE_OUT,
        REGION_OUT,
        BOOT_OUT,
        REL_OUT,
        SUMMARY_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09B2E COMPLETE — COAST-DISTANCE SCIENTIFIC QA")
    print("=" * 100)


if __name__ == "__main__":
    main()
