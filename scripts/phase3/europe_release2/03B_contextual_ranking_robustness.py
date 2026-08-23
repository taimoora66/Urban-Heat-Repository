"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 03B — CONTEXTUAL RANKING ROBUSTNESS

Purpose
-------
Try to falsify the Step-03 finding that city heat percentiles depend strongly
on geographic comparison context.

Tests
-----
1. Country-vs-Europe shifts after minimum country-group thresholds: >=1, >=5,
   >=10, >=20 cities.
2. Subregion-vs-Europe shifts after minimum subregion-group thresholds:
   >=1, >=20, >=50, >=100 cities.
3. Association between comparison-group size and absolute contextual shift.
4. Persistent contextual reversals across years.
5. Leave-one-out (LOO) contextual percentiles to reduce mechanical self-inclusion.
6. Compare ordinary contextual shifts with LOO contextual shifts.

Safeguards
----------
- Uses Step-03 outputs only.
- Does not modify Phase-2 products.
- Does not refit trends.
- Does not recompute HAC/FDR.
- Does not rerun clustering.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

IN_DIR = P3 / "analysis" / "contextual_rankings"
ANNUAL_IN = IN_DIR / "annual_contextual_rankings.parquet"
STEP03_QA = P3 / "qa" / "step03_contextual_rankings_qa.json"

OUT_DIR = P3 / "analysis" / "contextual_rankings_robustness"
QA_DIR = P3 / "qa"

THRESHOLD_OUT = OUT_DIR / "contextual_shift_threshold_sensitivity.parquet"
SIZE_OUT = OUT_DIR / "contextual_shift_group_size_association.parquet"
LOO_OUT = OUT_DIR / "contextual_leave_one_out_summary.parquet"
REVERSAL_OUT = OUT_DIR / "persistent_contextual_reversals.parquet"
REVERSAL_SUMMARY_OUT = OUT_DIR / "persistent_contextual_reversal_summary.parquet"
QA_OUT = QA_DIR / "step03B_contextual_ranking_robustness_qa.json"

METRICS = ["utci", "t2m", "night"]


def spearman_safe(x, y):
    x = pd.Series(x, dtype=float)
    y = pd.Series(y, dtype=float)
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return np.nan
    return float(x[ok].rank().corr(y[ok].rank(), method="pearson"))


def summarize_shift(s):
    s = pd.Series(s, dtype=float).dropna()
    if len(s) == 0:
        return {
            "n_city_years": 0,
            "mean_shift_pp": np.nan,
            "median_shift_pp": np.nan,
            "mean_absolute_shift_pp": np.nan,
            "median_absolute_shift_pp": np.nan,
            "p90_absolute_shift_pp": np.nan,
            "share_abs_ge_10pp": np.nan,
            "share_abs_ge_20pp": np.nan,
            "share_abs_ge_30pp": np.nan,
        }
    a = s.abs()
    return {
        "n_city_years": int(len(s)),
        "mean_shift_pp": float(s.mean()),
        "median_shift_pp": float(s.median()),
        "mean_absolute_shift_pp": float(a.mean()),
        "median_absolute_shift_pp": float(a.median()),
        "p90_absolute_shift_pp": float(a.quantile(.90)),
        "share_abs_ge_10pp": float((a >= 10).mean()),
        "share_abs_ge_20pp": float((a >= 20).mean()),
        "share_abs_ge_30pp": float((a >= 30).mean()),
    }


def loo_percentile(rank, n):
    """
    Leave-one-out percentile of a city's position among OTHER cities.

    If ordinary contextual rank is r among N including the focal city,
    then the number of other cities below the focal city is N-r.
    Under the Phase-2 percentile interpretation, the focal city's
    relative position among the N-1 other cities is:

        100 * (N-r)/(N-1)

    Undefined for N <= 1.
    """
    rank = pd.to_numeric(rank, errors="coerce").astype(float)
    n = pd.to_numeric(n, errors="coerce").astype(float)
    out = pd.Series(np.nan, index=rank.index, dtype=float)
    ok = rank.notna() & n.notna() & (n > 1)
    out.loc[ok] = 100.0 * (n.loc[ok] - rank.loc[ok]) / (n.loc[ok] - 1.0)
    return out


def main():
    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 03B — CONTEXTUAL RANKING ROBUSTNESS")
    print("=" * 100)

    if not ANNUAL_IN.exists():
        raise FileNotFoundError(f"Missing Step-03 output:\n{ANNUAL_IN}")
    if not STEP03_QA.exists():
        raise FileNotFoundError(f"Missing Step-03 QA:\n{STEP03_QA}")

    q3 = json.loads(STEP03_QA.read_text(encoding="utf-8"))
    if q3.get("status") != "PASS":
        raise RuntimeError("Step 03 QA is not PASS. Stop.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    d = pd.read_parquet(ANNUAL_IN).copy()

    print("\nSOURCE")
    print("-" * 100)
    print(f"Rows   : {len(d):,}")
    print(f"Cities : {d.city_id.nunique():,}")
    print(f"Years  : {d.year.min()}–{d.year.max()}")

    # ------------------------------------------------------------------
    # 1. THRESHOLD SENSITIVITY
    # ------------------------------------------------------------------
    print("\n1. MINIMUM-GROUP-SIZE SENSITIVITY")
    print("-" * 100)

    rows = []

    threshold_specs = [
        ("country", [1, 5, 10, 20]),
        ("subregion", [1, 20, 50, 100]),
    ]

    for context, thresholds in threshold_specs:
        for metric in METRICS:
            shift_col = f"{metric}_{context}_minus_europe_percentile"
            size_col = f"{metric}_{context}_group_size"

            for threshold in thresholds:
                z = d.loc[d[size_col] >= threshold, shift_col]
                row = {
                    "metric": metric.upper(),
                    "context": context,
                    "minimum_group_size": threshold,
                }
                row.update(summarize_shift(z))
                rows.append(row)

    threshold_df = pd.DataFrame(rows)
    threshold_df.to_parquet(THRESHOLD_OUT, index=False)

    print(
        threshold_df[
            [
                "metric", "context", "minimum_group_size", "n_city_years",
                "mean_absolute_shift_pp", "median_absolute_shift_pp",
                "share_abs_ge_20pp", "share_abs_ge_30pp"
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # 2. GROUP SIZE ASSOCIATION
    # ------------------------------------------------------------------
    print("\n2. GROUP SIZE vs ABSOLUTE SHIFT")
    print("-" * 100)

    size_rows = []

    for context in ["country", "subregion"]:
        for metric in METRICS:
            shift_col = f"{metric}_{context}_minus_europe_percentile"
            size_col = f"{metric}_{context}_group_size"

            z = d[[size_col, shift_col]].dropna().copy()
            z["abs_shift"] = z[shift_col].abs()

            rho = spearman_safe(z[size_col], z["abs_shift"])

            size_rows.append({
                "metric": metric.upper(),
                "context": context,
                "n_city_years": int(len(z)),
                "spearman_group_size_vs_abs_shift": rho,
                "median_group_size": float(z[size_col].median()),
                "minimum_group_size": float(z[size_col].min()),
                "maximum_group_size": float(z[size_col].max()),
                "mean_absolute_shift_pp": float(z["abs_shift"].mean()),
            })

    size_df = pd.DataFrame(size_rows)
    size_df.to_parquet(SIZE_OUT, index=False)
    print(size_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 3. LEAVE-ONE-OUT ROBUSTNESS
    # ------------------------------------------------------------------
    print("\n3. LEAVE-ONE-OUT CONTEXTUAL PERCENTILES")
    print("-" * 100)

    loo_rows = []

    for context in ["country", "subregion"]:
        for metric in METRICS:
            rank_col = f"{metric}_{context}_rank"
            n_col = f"{metric}_{context}_group_size"
            eu_col = f"{metric}_europe_percentile"
            ordinary_shift = f"{metric}_{context}_minus_europe_percentile"

            loo = loo_percentile(d[rank_col], d[n_col])
            loo_shift = loo - d[eu_col].astype(float)

            valid = loo_shift.notna()

            ordinary_abs = d.loc[valid, ordinary_shift].astype(float).abs()
            loo_abs = loo_shift.loc[valid].abs()

            loo_rows.append({
                "metric": metric.upper(),
                "context": context,
                "n_city_years": int(valid.sum()),
                "ordinary_mean_absolute_shift_pp": float(ordinary_abs.mean()),
                "loo_mean_absolute_shift_pp": float(loo_abs.mean()),
                "ordinary_median_absolute_shift_pp": float(ordinary_abs.median()),
                "loo_median_absolute_shift_pp": float(loo_abs.median()),
                "loo_p90_absolute_shift_pp": float(loo_abs.quantile(.90)),
                "loo_share_abs_ge_20pp": float((loo_abs >= 20).mean()),
                "loo_share_abs_ge_30pp": float((loo_abs >= 30).mean()),
                "mean_loo_minus_ordinary_abs_shift_pp":
                    float((loo_abs - ordinary_abs).mean()),
            })

    loo_df = pd.DataFrame(loo_rows)
    loo_df.to_parquet(LOO_OUT, index=False)
    print(loo_df.to_string(index=False))

    # ------------------------------------------------------------------
    # 4. PERSISTENT CONTEXTUAL REVERSALS
    # ------------------------------------------------------------------
    print("\n4. PERSISTENT CONTEXTUAL REVERSALS")
    print("-" * 100)

    reversal_records = []

    # Conservative reversal:
    # Europe >=75th percentile but local <=50th, OR Europe <=50th but local >=75th.
    for context in ["country", "subregion"]:
        for metric in METRICS:
            eu = f"{metric}_europe_percentile"
            local = f"{metric}_{context}_percentile"
            size = f"{metric}_{context}_group_size"

            z = d[
                ["city_id", "city_name", "country", "un_m49_subregion",
                 "year", eu, local, size]
            ].copy()

            z["eu_high_local_not"] = (z[eu] >= 75) & (z[local] <= 50)
            z["local_high_eu_not"] = (z[eu] <= 50) & (z[local] >= 75)
            z["any_reversal"] = z["eu_high_local_not"] | z["local_high_eu_not"]

            for keys, g in z.groupby(
                ["city_id", "city_name", "country", "un_m49_subregion"],
                sort=True
            ):
                cid, cname, country, subregion = keys
                n = len(g)
                count_a = int(g["eu_high_local_not"].sum())
                count_b = int(g["local_high_eu_not"].sum())
                count_any = int(g["any_reversal"].sum())

                # longest consecutive reversal run
                years = g.loc[g["any_reversal"], "year"].sort_values().tolist()
                longest = 0
                current = 0
                prev = None
                for yr in years:
                    if prev is not None and yr == prev + 1:
                        current += 1
                    else:
                        current = 1
                    longest = max(longest, current)
                    prev = yr

                reversal_records.append({
                    "city_id": cid,
                    "city_name": cname,
                    "country": country,
                    "un_m49_subregion": subregion,
                    "metric": metric.upper(),
                    "context": context,
                    "n_years": int(n),
                    "europe_high_local_not_years": count_a,
                    "local_high_europe_not_years": count_b,
                    "any_reversal_years": count_any,
                    "any_reversal_share": float(count_any / n),
                    "longest_consecutive_reversal_run": int(longest),
                    "median_context_group_size": float(g[size].median()),
                    "persistent_5plus_years": bool(count_any >= 5),
                    "persistent_10plus_years": bool(count_any >= 10),
                    "persistent_half_of_years": bool(count_any >= np.ceil(n / 2)),
                })

    reversal_df = pd.DataFrame(reversal_records)
    reversal_df.to_parquet(REVERSAL_OUT, index=False)

    rev_summary = (
        reversal_df
        .groupby(["metric", "context"], as_index=False)
        .agg(
            cities=("city_id", "nunique"),
            cities_5plus_reversal_years=("persistent_5plus_years", "sum"),
            cities_10plus_reversal_years=("persistent_10plus_years", "sum"),
            cities_reversal_half_years=("persistent_half_of_years", "sum"),
            median_reversal_years=("any_reversal_years", "median"),
            max_reversal_years=("any_reversal_years", "max"),
            max_consecutive_reversal_run=("longest_consecutive_reversal_run", "max"),
        )
    )

    rev_summary["share_cities_5plus"] = (
        rev_summary["cities_5plus_reversal_years"] / rev_summary["cities"]
    )
    rev_summary["share_cities_10plus"] = (
        rev_summary["cities_10plus_reversal_years"] / rev_summary["cities"]
    )
    rev_summary["share_cities_half_years"] = (
        rev_summary["cities_reversal_half_years"] / rev_summary["cities"]
    )

    rev_summary.to_parquet(REVERSAL_SUMMARY_OUT, index=False)
    print(rev_summary.to_string(index=False))

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------
    qa_checks = {
        "source_rows_38500": len(d) == 38500,
        "source_cities_1100": d.city_id.nunique() == 1100,
        "source_years_35": d.year.nunique() == 35,
        "threshold_table_nonempty": len(threshold_df) > 0,
        "threshold_metrics_three": set(threshold_df.metric) == {"UTCI", "T2M", "NIGHT"},
        "size_association_six_rows": len(size_df) == 6,
        "loo_summary_six_rows": len(loo_df) == 6,
        "reversal_city_context_metric_rows": len(reversal_df) == 1100 * 3 * 2,
        "reversal_summary_six_rows": len(rev_summary) == 6,
        "all_shift_shares_bounded":
            threshold_df[
                ["share_abs_ge_10pp", "share_abs_ge_20pp", "share_abs_ge_30pp"]
            ].apply(lambda s: s.dropna().between(0, 1).all()).all(),
        "all_reversal_shares_bounded":
            reversal_df["any_reversal_share"].between(0, 1).all(),
        "no_phase2_modification": True,
        "no_trend_refitting": True,
        "no_hac_fdr_recomputation": True,
        "no_clustering_rerun": True,
    }

    failed = [k for k, v in qa_checks.items() if not bool(v)]
    if failed:
        raise RuntimeError(
            "STEP 03B QA FAILED:\n" +
            "\n".join(f"  - {x}" for x in failed)
        )

    qa = {
        "release": "Europe Release 2",
        "step": "03B",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "purpose":
            "Adversarial robustness testing of geographic-context sensitivity "
            "in Step-03 contextual heat rankings.",
        "reversal_definition":
            "Europe >=75th percentile and local <=50th, or Europe <=50th and local >=75th.",
        "qa_checks": {k: bool(v) for k, v in qa_checks.items()},
        "outputs": {
            "threshold_sensitivity": str(THRESHOLD_OUT.relative_to(ROOT)),
            "group_size_association": str(SIZE_OUT.relative_to(ROOT)),
            "leave_one_out_summary": str(LOO_OUT.relative_to(ROOT)),
            "persistent_reversals": str(REVERSAL_OUT.relative_to(ROOT)),
            "persistent_reversal_summary": str(REVERSAL_SUMMARY_OUT.relative_to(ROOT)),
        },
        "interpretation_rule":
            "Do not promote contextual ranking sensitivity to the website/scientific "
            "narrative until threshold, group-size, leave-one-out and persistence "
            "results have been reviewed together."
    }

    QA_OUT.write_text(json.dumps(qa, indent=2), encoding="utf-8")

    print("\nQA")
    print("-" * 100)
    for k, v in qa_checks.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-" * 100)
    for p in [
        THRESHOLD_OUT, SIZE_OUT, LOO_OUT, REVERSAL_OUT,
        REVERSAL_SUMMARY_OUT, QA_OUT
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 03B COMPLETE — CONTEXTUAL RANKING ROBUSTNESS")
    print("=" * 100)


if __name__ == "__main__":
    main()
