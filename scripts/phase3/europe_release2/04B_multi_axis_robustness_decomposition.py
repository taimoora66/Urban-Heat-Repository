"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 04B — MULTI-AXIS ROBUSTNESS AND DECOMPOSITION

Purpose
-------
Stress-test Step 04 before using it scientifically or in the website.

Key questions
-------------
1. Does geographic-context sensitivity remain large when we avoid the
   "maximum of ranges" construction?
2. How much comes from country comparisons versus subregional comparisons?
3. Are conclusions stable across descriptive thresholds from 10 to 30 pp?
4. Which cities are persistently metric-sensitive, context-sensitive, both,
   or neither across the 35-year record?

Inputs
------
- Step 03 annual contextual rankings
- Step 04 city-year multi-axis sensitivity
- Step 04 QA

Safeguards
----------
- No new heat metric construction.
- No trend fitting.
- No HAC/FDR recomputation.
- No clustering.
- No modification of Phase-2 or earlier Phase-3 products.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

CONTEXT_IN = (
    P3 / "analysis" / "contextual_rankings"
    / "annual_contextual_rankings.parquet"
)

STEP04_IN = (
    P3 / "analysis" / "multi_axis_sensitivity"
    / "city_year_multi_axis_sensitivity.parquet"
)

STEP04_QA = (
    P3 / "qa" / "step04_multi_axis_sensitivity_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "multi_axis_sensitivity_robustness"
)

QA_DIR = P3 / "qa"

DECOMP_OUT = OUT_DIR / "context_sensitivity_decomposition.parquet"
THRESHOLD_OUT = OUT_DIR / "multi_axis_threshold_sensitivity.parquet"
CITY_YEAR_OUT = OUT_DIR / "city_year_robust_multi_axis_categories.parquet"
CITY_OUT = OUT_DIR / "city_persistent_multi_axis_categories.parquet"
REGION_OUT = OUT_DIR / "subregion_multi_axis_robustness.parquet"
QA_OUT = QA_DIR / "step04B_multi_axis_robustness_qa.json"

EXPECTED_ROWS = 38500
EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35

METRICS = ["utci", "t2m", "night"]
THRESHOLDS = [10.0, 15.0, 20.0, 25.0, 30.0]


def safe_spearman(x, y):
    x = pd.Series(x, dtype=float)
    y = pd.Series(y, dtype=float)
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return np.nan
    return float(
        x[ok].rank(method="average").corr(
            y[ok].rank(method="average"),
            method="pearson",
        )
    )


def safe_pearson(x, y):
    x = pd.Series(x, dtype=float)
    y = pd.Series(y, dtype=float)
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return np.nan
    return float(x[ok].corr(y[ok]))


def summarize(s):
    s = pd.Series(s, dtype=float).dropna()
    a = s.abs()
    return {
        "n": int(len(s)),
        "mean": float(s.mean()) if len(s) else np.nan,
        "median": float(s.median()) if len(s) else np.nan,
        "mean_abs": float(a.mean()) if len(s) else np.nan,
        "median_abs": float(a.median()) if len(s) else np.nan,
        "p90_abs": float(a.quantile(.90)) if len(s) else np.nan,
        "p95_abs": float(a.quantile(.95)) if len(s) else np.nan,
        "max_abs": float(a.max()) if len(s) else np.nan,
    }


def longest_true_run(year, flag):
    z = pd.DataFrame({"year": year, "flag": flag}).sort_values("year")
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
            prev = yr
        else:
            cur = 0
            prev = None
    return int(best)


def main():
    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 04B — MULTI-AXIS ROBUSTNESS AND DECOMPOSITION")
    print("=" * 100)

    if not CONTEXT_IN.exists():
        raise FileNotFoundError(CONTEXT_IN)
    if not STEP04_IN.exists():
        raise FileNotFoundError(STEP04_IN)
    if not STEP04_QA.exists():
        raise FileNotFoundError(STEP04_QA)

    q = json.loads(STEP04_QA.read_text(encoding="utf-8"))
    if q.get("status") != "PASS":
        raise RuntimeError("Step 04 did not finish with PASS.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    context = pd.read_parquet(CONTEXT_IN).copy()
    step04 = pd.read_parquet(STEP04_IN).copy()

    print("\nSOURCES")
    print("-" * 100)
    print(f"Context rankings : {len(context):,}")
    print(f"Step-04 panel    : {len(step04):,}")

    keep_step04 = [
        "city_id", "year", "city_name", "country", "un_m49_subregion",
        "metric_sensitivity_range_pp",
        "context_sensitivity_mean_range_pp",
        "context_sensitivity_max_range_pp",
    ]

    d = step04[keep_step04].merge(
        context,
        on=["city_id", "year"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_context"),
    )

    if len(d) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,}; found {len(d):,}"
        )

    # ------------------------------------------------------------------
    # 1. DECOMPOSE CONTEXT SENSITIVITY
    # ------------------------------------------------------------------
    print("\n1. DECOMPOSING GEOGRAPHIC-CONTEXT SENSITIVITY")
    print("-" * 100)

    country_abs_cols = []
    subregion_abs_cols = []

    for m in METRICS:
        c = f"{m}_country_minus_europe_percentile"
        s = f"{m}_subregion_minus_europe_percentile"

        d[f"{m}_country_abs_shift_pp"] = d[c].astype(float).abs()
        d[f"{m}_subregion_abs_shift_pp"] = d[s].astype(float).abs()

        country_abs_cols.append(f"{m}_country_abs_shift_pp")
        subregion_abs_cols.append(f"{m}_subregion_abs_shift_pp")

    # Less extreme alternatives to Step-04 max-range context measure.
    d["country_context_mean_abs_shift_pp"] = d[country_abs_cols].mean(axis=1)
    d["country_context_median_abs_shift_pp"] = d[country_abs_cols].median(axis=1)
    d["country_context_max_abs_shift_pp"] = d[country_abs_cols].max(axis=1)

    d["subregion_context_mean_abs_shift_pp"] = d[subregion_abs_cols].mean(axis=1)
    d["subregion_context_median_abs_shift_pp"] = d[subregion_abs_cols].median(axis=1)
    d["subregion_context_max_abs_shift_pp"] = d[subregion_abs_cols].max(axis=1)

    # Combined robust context summaries using six absolute Europe->local shifts.
    six_abs_cols = country_abs_cols + subregion_abs_cols

    d["robust_context_mean_abs_shift_pp"] = d[six_abs_cols].mean(axis=1)
    d["robust_context_median_abs_shift_pp"] = d[six_abs_cols].median(axis=1)
    d["robust_context_p75_abs_shift_pp"] = d[six_abs_cols].quantile(.75, axis=1)

    decomp_rows = []

    measures = {
        "Step04 maximum context range":
            "context_sensitivity_max_range_pp",
        "Step04 mean metric context range":
            "context_sensitivity_mean_range_pp",
        "Country mean absolute shift":
            "country_context_mean_abs_shift_pp",
        "Country median absolute shift":
            "country_context_median_abs_shift_pp",
        "Subregion mean absolute shift":
            "subregion_context_mean_abs_shift_pp",
        "Subregion median absolute shift":
            "subregion_context_median_abs_shift_pp",
        "Combined six-shift mean":
            "robust_context_mean_abs_shift_pp",
        "Combined six-shift median":
            "robust_context_median_abs_shift_pp",
        "Combined six-shift P75":
            "robust_context_p75_abs_shift_pp",
    }

    for label, col in measures.items():
        s = d[col].astype(float)
        decomp_rows.append({
            "measure": label,
            "column": col,
            "n_city_years": int(s.notna().sum()),
            "mean_pp": float(s.mean()),
            "median_pp": float(s.median()),
            "p90_pp": float(s.quantile(.90)),
            "p95_pp": float(s.quantile(.95)),
            "share_ge_10pp": float((s >= 10).mean()),
            "share_ge_20pp": float((s >= 20).mean()),
            "share_ge_30pp": float((s >= 30).mean()),
            "spearman_with_metric_sensitivity":
                safe_spearman(d["metric_sensitivity_range_pp"], s),
            "pearson_with_metric_sensitivity":
                safe_pearson(d["metric_sensitivity_range_pp"], s),
        })

    decomp = pd.DataFrame(decomp_rows)
    decomp.to_parquet(DECOMP_OUT, index=False)

    print(
        decomp[
            [
                "measure", "mean_pp", "median_pp", "p90_pp",
                "share_ge_20pp", "share_ge_30pp",
                "spearman_with_metric_sensitivity"
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # 2. THRESHOLD SENSITIVITY
    # ------------------------------------------------------------------
    print("\n2. THRESHOLD SENSITIVITY")
    print("-" * 100)

    threshold_rows = []

    # Use robust median of the six Europe->local absolute shifts.
    robust_context = d["robust_context_median_abs_shift_pp"]
    metric_sens = d["metric_sensitivity_range_pp"]

    for t in THRESHOLDS:
        mf = metric_sens >= t
        cf = robust_context >= t
        both = mf & cf
        union = mf | cf

        threshold_rows.append({
            "threshold_pp": t,
            "metric_sensitive_share": float(mf.mean()),
            "robust_context_sensitive_share": float(cf.mean()),
            "both_sensitive_share": float(both.mean()),
            "metric_only_share": float((mf & ~cf).mean()),
            "context_only_share": float((~mf & cf).mean()),
            "neither_share": float((~mf & ~cf).mean()),
            "jaccard": float(both.sum() / union.sum()) if union.sum() else np.nan,
            "p_context_given_metric":
                float(both.sum() / mf.sum()) if mf.sum() else np.nan,
            "p_metric_given_context":
                float(both.sum() / cf.sum()) if cf.sum() else np.nan,
        })

    threshold = pd.DataFrame(threshold_rows)
    threshold.to_parquet(THRESHOLD_OUT, index=False)

    print(threshold.to_string(index=False))

    # ------------------------------------------------------------------
    # 3. CITY-YEAR CATEGORY AT PRIMARY 20-PP DESCRIPTIVE THRESHOLD
    # ------------------------------------------------------------------
    print("\n3. CITY-YEAR ROBUST CATEGORIES (20 pp)")
    print("-" * 100)

    primary = 20.0

    d["robust_metric_sensitive_20"] = (
        d["metric_sensitivity_range_pp"] >= primary
    )
    d["robust_context_sensitive_20"] = (
        d["robust_context_median_abs_shift_pp"] >= primary
    )

    conditions = [
        d["robust_metric_sensitive_20"] & d["robust_context_sensitive_20"],
        d["robust_metric_sensitive_20"] & ~d["robust_context_sensitive_20"],
        ~d["robust_metric_sensitive_20"] & d["robust_context_sensitive_20"],
    ]

    choices = [
        "both",
        "metric_only",
        "context_only",
    ]

    d["robust_sensitivity_category_20"] = np.select(
        conditions,
        choices,
        default="neither",
    )

    print(
        d["robust_sensitivity_category_20"]
        .value_counts(dropna=False)
        .rename_axis("category")
        .reset_index(name="city_years")
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # 4. CITY-LEVEL PERSISTENCE
    # ------------------------------------------------------------------
    print("\n4. CITY-LEVEL PERSISTENCE")
    print("-" * 100)

    city_rows = []

    for keys, g in d.groupby(
        ["city_id", "city_name", "country", "un_m49_subregion"],
        sort=True,
    ):
        city_id, city_name, country, subregion = keys

        n = int(g["year"].nunique())

        mflag = g["robust_metric_sensitive_20"]
        cflag = g["robust_context_sensitive_20"]
        bflag = mflag & cflag

        counts = (
            g["robust_sensitivity_category_20"]
            .value_counts()
            .to_dict()
        )

        mshare = float(mflag.mean())
        cshare = float(cflag.mean())
        bshare = float(bflag.mean())

        # Long-run classification deliberately based on majority of years.
        if bshare >= 0.50:
            persistent_class = "persistently_both"
        elif mshare >= 0.50 and cshare < 0.50:
            persistent_class = "persistently_metric_only"
        elif cshare >= 0.50 and mshare < 0.50:
            persistent_class = "persistently_context_only"
        elif mshare < 0.50 and cshare < 0.50:
            persistent_class = "mostly_stable"
        else:
            persistent_class = "mixed"

        city_rows.append({
            "city_id": city_id,
            "city_name": city_name,
            "country": country,
            "un_m49_subregion": subregion,
            "n_years": n,

            "mean_metric_sensitivity_pp":
                float(g["metric_sensitivity_range_pp"].mean()),

            "mean_robust_context_sensitivity_pp":
                float(g["robust_context_median_abs_shift_pp"].mean()),

            "median_robust_context_sensitivity_pp":
                float(g["robust_context_median_abs_shift_pp"].median()),

            "metric_sensitive_years_20":
                int(mflag.sum()),

            "context_sensitive_years_20":
                int(cflag.sum()),

            "both_sensitive_years_20":
                int(bflag.sum()),

            "metric_sensitive_share_20":
                mshare,

            "context_sensitive_share_20":
                cshare,

            "both_sensitive_share_20":
                bshare,

            "longest_both_sensitive_run_20":
                longest_true_run(g["year"], bflag),

            "city_year_both_count":
                int(counts.get("both", 0)),

            "city_year_metric_only_count":
                int(counts.get("metric_only", 0)),

            "city_year_context_only_count":
                int(counts.get("context_only", 0)),

            "city_year_neither_count":
                int(counts.get("neither", 0)),

            "persistent_class_20":
                persistent_class,
        })

    city = pd.DataFrame(city_rows)

    print(
        city["persistent_class_20"]
        .value_counts()
        .rename_axis("persistent_class")
        .reset_index(name="cities")
        .to_string(index=False)
    )

    # ------------------------------------------------------------------
    # 5. SUBREGIONAL ROBUSTNESS
    # ------------------------------------------------------------------
    print("\n5. SUBREGIONAL ROBUSTNESS")
    print("-" * 100)

    region_rows = []

    for region, g in d.groupby("un_m49_subregion", dropna=False, sort=True):
        region_rows.append({
            "un_m49_subregion":
                "Missing" if pd.isna(region) else str(region),
            "cities": int(g["city_id"].nunique()),
            "city_years": int(len(g)),
            "mean_metric_sensitivity_pp":
                float(g["metric_sensitivity_range_pp"].mean()),
            "mean_robust_context_sensitivity_pp":
                float(g["robust_context_median_abs_shift_pp"].mean()),
            "median_robust_context_sensitivity_pp":
                float(g["robust_context_median_abs_shift_pp"].median()),
            "share_metric_sensitive_20":
                float((g["metric_sensitivity_range_pp"] >= 20).mean()),
            "share_context_sensitive_20":
                float((g["robust_context_median_abs_shift_pp"] >= 20).mean()),
            "share_both_sensitive_20":
                float(
                    (
                        (g["metric_sensitivity_range_pp"] >= 20)
                        &
                        (g["robust_context_median_abs_shift_pp"] >= 20)
                    ).mean()
                ),
            "spearman_metric_vs_robust_context":
                safe_spearman(
                    g["metric_sensitivity_range_pp"],
                    g["robust_context_median_abs_shift_pp"],
                ),
        })

    region = pd.DataFrame(region_rows)
    region.to_parquet(REGION_OUT, index=False)

    print(region.to_string(index=False))

    # ------------------------------------------------------------------
    # 6. QA
    # ------------------------------------------------------------------
    print("\n6. QA")
    print("-" * 100)

    qa_checks = {
        "rows_38500": len(d) == EXPECTED_ROWS,
        "cities_1100": d["city_id"].nunique() == EXPECTED_CITIES,
        "years_35": d["year"].nunique() == EXPECTED_YEARS,
        "unique_city_year": not d.duplicated(["city_id", "year"]).any(),
        "decomposition_has_expected_measures": len(decomp) == len(measures),
        "threshold_rows_five": len(threshold) == len(THRESHOLDS),
        "city_rows_1100": len(city) == EXPECTED_CITIES,
        "city_unique": city["city_id"].is_unique,
        "robust_context_nonnegative":
            d["robust_context_median_abs_shift_pp"].ge(0).all(),
        "robust_context_bounded":
            d["robust_context_median_abs_shift_pp"].le(100).all(),
        "category_complete":
            d["robust_sensitivity_category_20"].notna().all(),
        "category_values_valid":
            set(d["robust_sensitivity_category_20"].unique())
            <= {"both", "metric_only", "context_only", "neither"},
        "persistent_class_complete":
            city["persistent_class_20"].notna().all(),
        "no_composite_risk_score": True,
        "no_trend_refitting": True,
        "no_hac_fdr_recomputation": True,
        "no_clustering_rerun": True,
    }

    failed = [k for k, v in qa_checks.items() if not bool(v)]
    if failed:
        raise RuntimeError(
            "STEP 04B QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    d.to_parquet(CITY_YEAR_OUT, index=False)
    city.to_parquet(CITY_OUT, index=False)

    qa = {
        "release": "Europe Release 2",
        "step": "04B",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "purpose":
            "Stress-test Step-04 multi-axis sensitivity using less extreme "
            "context summaries and threshold decomposition.",
        "primary_robust_context_measure":
            "Median absolute percentile shift across six Europe-to-local "
            "comparisons (3 metrics × country/subregion).",
        "thresholds_pp": THRESHOLDS,
        "primary_descriptive_threshold_pp": 20,
        "important_warning":
            "Thresholds are descriptive analytical cutoffs, not externally "
            "validated hazard or physiological thresholds.",
        "qa_checks": {k: bool(v) for k, v in qa_checks.items()},
        "outputs": {
            "decomposition": str(DECOMP_OUT.relative_to(ROOT)),
            "threshold_sensitivity": str(THRESHOLD_OUT.relative_to(ROOT)),
            "city_year_categories": str(CITY_YEAR_OUT.relative_to(ROOT)),
            "city_persistence": str(CITY_OUT.relative_to(ROOT)),
            "subregional_robustness": str(REGION_OUT.relative_to(ROOT)),
        },
    }

    QA_OUT.write_text(
        json.dumps(qa, indent=2),
        encoding="utf-8",
    )

    print("\nQA")
    print("-" * 100)
    for k, v in qa_checks.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-" * 100)
    for p in [
        DECOMP_OUT,
        THRESHOLD_OUT,
        CITY_YEAR_OUT,
        CITY_OUT,
        REGION_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 04B COMPLETE — MULTI-AXIS ROBUSTNESS")
    print("=" * 100)


if __name__ == "__main__":
    main()
