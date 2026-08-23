"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 04 — MULTI-AXIS RANKING SENSITIVITY

Research question
-----------------
Are the same cities sensitive to:
  (A) heat-metric choice, and
  (B) geographic reference population?

This step combines validated outputs from:
- Step 02: metric concordance
- Step 03: contextual rankings
- Step 03B: contextual robustness

It does NOT create a composite "risk score".
It preserves the two sensitivity axes separately.

Outputs
-------
work/phase3_europe_release2/analysis/multi_axis_sensitivity/
    city_year_multi_axis_sensitivity.parquet
    city_multi_axis_sensitivity_summary.parquet
    multi_axis_overlap_summary.parquet
    multi_axis_association_summary.parquet
    subregion_multi_axis_summary.parquet

work/phase3_europe_release2/qa/
    step04_multi_axis_sensitivity_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PANEL = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "processed"
    / "multimetric"
    / "phase2_full_multimetric_city_year_1991_2025.parquet"
)

CONTEXT = (
    P3
    / "analysis"
    / "contextual_rankings"
    / "annual_contextual_rankings.parquet"
)

STEP02_QA = P3 / "qa" / "step02_metric_concordance_qa.json"
STEP03_QA = P3 / "qa" / "step03_contextual_rankings_qa.json"
STEP03B_QA = P3 / "qa" / "step03B_contextual_ranking_robustness_qa.json"

OUT_DIR = P3 / "analysis" / "multi_axis_sensitivity"
QA_DIR = P3 / "qa"

CITY_YEAR_OUT = OUT_DIR / "city_year_multi_axis_sensitivity.parquet"
CITY_OUT = OUT_DIR / "city_multi_axis_sensitivity_summary.parquet"
OVERLAP_OUT = OUT_DIR / "multi_axis_overlap_summary.parquet"
ASSOC_OUT = OUT_DIR / "multi_axis_association_summary.parquet"
SUBREGION_OUT = OUT_DIR / "subregion_multi_axis_summary.parquet"
QA_OUT = QA_DIR / "step04_multi_axis_sensitivity_qa.json"

EXPECTED_ROWS = 38500
EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
METRICS = ["utci", "t2m", "night"]
THRESHOLDS = [20.0, 30.0]


def require_pass(path: Path, step_name: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {step_name} QA file:\n{path}")
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("status") != "PASS":
        raise RuntimeError(f"{step_name} is not PASS.")
    return obj


def spearman_safe(x, y) -> float:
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


def pearson_safe(x, y) -> float:
    x = pd.Series(x, dtype=float)
    y = pd.Series(y, dtype=float)
    ok = x.notna() & y.notna()
    if ok.sum() < 3 or x[ok].nunique() < 2 or y[ok].nunique() < 2:
        return np.nan
    return float(x[ok].corr(y[ok], method="pearson"))


def jaccard_from_bool(a: pd.Series, b: pd.Series) -> float:
    a = a.fillna(False).astype(bool)
    b = b.fillna(False).astype(bool)
    union = a | b
    if union.sum() == 0:
        return np.nan
    return float((a & b).sum() / union.sum())


def longest_true_run(years: pd.Series, flags: pd.Series) -> int:
    z = pd.DataFrame({"year": years, "flag": flags}).sort_values("year")
    longest = 0
    current = 0
    previous_year = None

    for year, flag in zip(z["year"], z["flag"]):
        if bool(flag):
            if previous_year is not None and int(year) == int(previous_year) + 1:
                current += 1
            else:
                current = 1
            longest = max(longest, current)
            previous_year = year
        else:
            current = 0
            previous_year = None

    return int(longest)


def main() -> None:
    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 04 — MULTI-AXIS RANKING SENSITIVITY")
    print("=" * 100)

    require_pass(STEP02_QA, "Step 02")
    require_pass(STEP03_QA, "Step 03")
    require_pass(STEP03B_QA, "Step 03B")

    if not PANEL.exists():
        raise FileNotFoundError(f"Missing Phase-2 annual panel:\n{PANEL}")
    if not CONTEXT.exists():
        raise FileNotFoundError(f"Missing Step-03 contextual rankings:\n{CONTEXT}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    panel = pd.read_parquet(PANEL).copy()
    context = pd.read_parquet(CONTEXT).copy()

    print("\nSOURCES")
    print("-" * 100)
    print(f"Phase-2 annual panel : {len(panel):,} rows")
    print(f"Contextual rankings  : {len(context):,} rows")

    required_panel = [
        "city_id",
        "year",
        "city_name",
        "country",
        "un_m49_subregion",
        "utci_percentile",
        "t2m_percentile",
        "night_percentile",
        "metric_percentile_range",
        "metric_percentile_sd",
        "agreement_class",
        "highest_relative_heat_dimension",
    ]

    required_context = [
        "city_id",
        "year",
        "utci_europe_percentile",
        "utci_subregion_percentile",
        "utci_country_percentile",
        "t2m_europe_percentile",
        "t2m_subregion_percentile",
        "t2m_country_percentile",
        "night_europe_percentile",
        "night_subregion_percentile",
        "night_country_percentile",
    ]

    missing_panel = sorted(set(required_panel) - set(panel.columns))
    missing_context = sorted(set(required_context) - set(context.columns))

    if missing_panel:
        raise KeyError("Missing panel columns:\n" + "\n".join(missing_panel))
    if missing_context:
        raise KeyError("Missing context columns:\n" + "\n".join(missing_context))

    panel = panel[required_panel].copy()

    d = panel.merge(
        context,
        on=["city_id", "year"],
        how="inner",
        validate="one_to_one",
        suffixes=("", "_context"),
    )

    if len(d) != EXPECTED_ROWS:
        raise RuntimeError(
            f"Expected {EXPECTED_ROWS:,} merged city-years; found {len(d):,}."
        )

    # ------------------------------------------------------------------
    # A. METRIC SENSITIVITY
    # ------------------------------------------------------------------
    print("\nA. BUILDING METRIC-CHOICE SENSITIVITY")
    print("-" * 100)

    # Existing Phase-2 metric percentile range is authoritative.
    d["metric_sensitivity_range_pp"] = d["metric_percentile_range"].astype(float)
    d["metric_sensitivity_sd_pp"] = d["metric_percentile_sd"].astype(float)

    # Independent reconstruction only as QA.
    metric_matrix = d[
        ["utci_percentile", "t2m_percentile", "night_percentile"]
    ].astype(float)

    reconstructed_metric_range = (
        metric_matrix.max(axis=1) - metric_matrix.min(axis=1)
    )

    metric_range_match = np.isclose(
        reconstructed_metric_range.to_numpy(dtype=float),
        d["metric_sensitivity_range_pp"].to_numpy(dtype=float),
        atol=1e-9,
        rtol=0,
        equal_nan=True,
    ).all()

    if not metric_range_match:
        raise RuntimeError(
            "Phase-2 metric_percentile_range could not be independently reproduced."
        )

    # ------------------------------------------------------------------
    # B. CONTEXT SENSITIVITY
    # ------------------------------------------------------------------
    print("\nB. BUILDING GEOGRAPHIC-CONTEXT SENSITIVITY")
    print("-" * 100)

    for metric in METRICS:
        cols = [
            f"{metric}_europe_percentile",
            f"{metric}_subregion_percentile",
            f"{metric}_country_percentile",
        ]

        values = d[cols].astype(float)

        d[f"{metric}_context_sensitivity_range_pp"] = (
            values.max(axis=1) - values.min(axis=1)
        )

        d[f"{metric}_context_sensitivity_sd_pp"] = (
            values.std(axis=1, ddof=0)
        )

    context_range_cols = [
        f"{m}_context_sensitivity_range_pp"
        for m in METRICS
    ]

    d["context_sensitivity_mean_range_pp"] = (
        d[context_range_cols].mean(axis=1)
    )

    d["context_sensitivity_max_range_pp"] = (
        d[context_range_cols].max(axis=1)
    )

    # Which metric is most geographically context-sensitive?
    max_context_col = d[context_range_cols].idxmax(axis=1)

    d["most_context_sensitive_metric"] = (
        max_context_col
        .str.replace("_context_sensitivity_range_pp", "", regex=False)
        .str.upper()
    )

    # ------------------------------------------------------------------
    # C. JOINT THRESHOLD FLAGS — axes remain separate
    # ------------------------------------------------------------------
    print("\nC. BUILDING JOINT SENSITIVITY FLAGS")
    print("-" * 100)

    for threshold in THRESHOLDS:
        tag = int(threshold)

        d[f"metric_sensitivity_ge_{tag}pp"] = (
            d["metric_sensitivity_range_pp"] >= threshold
        )

        d[f"context_sensitivity_ge_{tag}pp"] = (
            d["context_sensitivity_max_range_pp"] >= threshold
        )

        d[f"both_sensitivities_ge_{tag}pp"] = (
            d[f"metric_sensitivity_ge_{tag}pp"]
            & d[f"context_sensitivity_ge_{tag}pp"]
        )

        d[f"metric_only_ge_{tag}pp"] = (
            d[f"metric_sensitivity_ge_{tag}pp"]
            & ~d[f"context_sensitivity_ge_{tag}pp"]
        )

        d[f"context_only_ge_{tag}pp"] = (
            ~d[f"metric_sensitivity_ge_{tag}pp"]
            & d[f"context_sensitivity_ge_{tag}pp"]
        )

        d[f"neither_ge_{tag}pp"] = (
            ~d[f"metric_sensitivity_ge_{tag}pp"]
            & ~d[f"context_sensitivity_ge_{tag}pp"]
        )

    # ------------------------------------------------------------------
    # D. OVERLAP SUMMARY
    # ------------------------------------------------------------------
    print("\nD. OVERLAP BETWEEN METRIC AND CONTEXT SENSITIVITY")
    print("-" * 100)

    overlap_rows = []

    for threshold in THRESHOLDS:
        tag = int(threshold)

        metric_flag = d[f"metric_sensitivity_ge_{tag}pp"]
        context_flag = d[f"context_sensitivity_ge_{tag}pp"]
        both = metric_flag & context_flag

        overlap_rows.append({
            "threshold_pp": threshold,
            "n_city_years": int(len(d)),
            "metric_sensitive_city_years": int(metric_flag.sum()),
            "context_sensitive_city_years": int(context_flag.sum()),
            "both_sensitive_city_years": int(both.sum()),
            "metric_only_city_years": int(
                d[f"metric_only_ge_{tag}pp"].sum()
            ),
            "context_only_city_years": int(
                d[f"context_only_ge_{tag}pp"].sum()
            ),
            "neither_city_years": int(
                d[f"neither_ge_{tag}pp"].sum()
            ),
            "metric_sensitive_share": float(metric_flag.mean()),
            "context_sensitive_share": float(context_flag.mean()),
            "both_sensitive_share": float(both.mean()),
            "jaccard_metric_context_sensitive": jaccard_from_bool(
                metric_flag, context_flag
            ),
            "p_context_sensitive_given_metric_sensitive": float(
                both.sum() / metric_flag.sum()
            ) if metric_flag.sum() else np.nan,
            "p_metric_sensitive_given_context_sensitive": float(
                both.sum() / context_flag.sum()
            ) if context_flag.sum() else np.nan,
        })

    overlap = pd.DataFrame(overlap_rows)
    overlap.to_parquet(OVERLAP_OUT, index=False)

    print(overlap.to_string(index=False))

    # ------------------------------------------------------------------
    # E. CONTINUOUS ASSOCIATION
    # ------------------------------------------------------------------
    print("\nE. CONTINUOUS ASSOCIATION BETWEEN THE TWO AXES")
    print("-" * 100)

    assoc_rows = []

    assoc_rows.append({
        "geography_type": "Europe",
        "geography_name": "Europe",
        "n_city_years": int(len(d)),
        "pearson_metric_vs_context": pearson_safe(
            d["metric_sensitivity_range_pp"],
            d["context_sensitivity_max_range_pp"],
        ),
        "spearman_metric_vs_context": spearman_safe(
            d["metric_sensitivity_range_pp"],
            d["context_sensitivity_max_range_pp"],
        ),
        "mean_metric_sensitivity_pp": float(
            d["metric_sensitivity_range_pp"].mean()
        ),
        "mean_context_sensitivity_pp": float(
            d["context_sensitivity_max_range_pp"].mean()
        ),
    })

    for subregion, g in d.groupby("un_m49_subregion", dropna=False, sort=True):
        assoc_rows.append({
            "geography_type": "UN M49 subregion",
            "geography_name": "Missing" if pd.isna(subregion) else str(subregion),
            "n_city_years": int(len(g)),
            "pearson_metric_vs_context": pearson_safe(
                g["metric_sensitivity_range_pp"],
                g["context_sensitivity_max_range_pp"],
            ),
            "spearman_metric_vs_context": spearman_safe(
                g["metric_sensitivity_range_pp"],
                g["context_sensitivity_max_range_pp"],
            ),
            "mean_metric_sensitivity_pp": float(
                g["metric_sensitivity_range_pp"].mean()
            ),
            "mean_context_sensitivity_pp": float(
                g["context_sensitivity_max_range_pp"].mean()
            ),
        })

    assoc = pd.DataFrame(assoc_rows)
    assoc.to_parquet(ASSOC_OUT, index=False)

    print(
        assoc[
            [
                "geography_type",
                "geography_name",
                "n_city_years",
                "spearman_metric_vs_context",
                "mean_metric_sensitivity_pp",
                "mean_context_sensitivity_pp",
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # F. CITY-LEVEL PERSISTENCE
    # ------------------------------------------------------------------
    print("\nF. CITY-LEVEL PERSISTENCE")
    print("-" * 100)

    city_rows = []

    for keys, g in d.groupby(
        ["city_id", "city_name", "country", "un_m49_subregion"],
        sort=True,
    ):
        city_id, city_name, country, subregion = keys

        row = {
            "city_id": city_id,
            "city_name": city_name,
            "country": country,
            "un_m49_subregion": subregion,
            "n_years": int(g["year"].nunique()),
            "mean_metric_sensitivity_range_pp": float(
                g["metric_sensitivity_range_pp"].mean()
            ),
            "median_metric_sensitivity_range_pp": float(
                g["metric_sensitivity_range_pp"].median()
            ),
            "max_metric_sensitivity_range_pp": float(
                g["metric_sensitivity_range_pp"].max()
            ),
            "mean_context_sensitivity_max_range_pp": float(
                g["context_sensitivity_max_range_pp"].mean()
            ),
            "median_context_sensitivity_max_range_pp": float(
                g["context_sensitivity_max_range_pp"].median()
            ),
            "max_context_sensitivity_max_range_pp": float(
                g["context_sensitivity_max_range_pp"].max()
            ),
        }

        for threshold in THRESHOLDS:
            tag = int(threshold)

            mf = g[f"metric_sensitivity_ge_{tag}pp"]
            cf = g[f"context_sensitivity_ge_{tag}pp"]
            bf = g[f"both_sensitivities_ge_{tag}pp"]

            row[f"metric_sensitive_years_ge_{tag}pp"] = int(mf.sum())
            row[f"context_sensitive_years_ge_{tag}pp"] = int(cf.sum())
            row[f"both_sensitive_years_ge_{tag}pp"] = int(bf.sum())

            row[f"metric_sensitive_share_ge_{tag}pp"] = float(mf.mean())
            row[f"context_sensitive_share_ge_{tag}pp"] = float(cf.mean())
            row[f"both_sensitive_share_ge_{tag}pp"] = float(bf.mean())

            row[f"longest_both_sensitive_run_ge_{tag}pp"] = (
                longest_true_run(g["year"], bf)
            )

        city_rows.append(row)

    city = pd.DataFrame(city_rows)

    # City-level association between long-run mean sensitivities.
    city_level_spearman = spearman_safe(
        city["mean_metric_sensitivity_range_pp"],
        city["mean_context_sensitivity_max_range_pp"],
    )

    city_level_pearson = pearson_safe(
        city["mean_metric_sensitivity_range_pp"],
        city["mean_context_sensitivity_max_range_pp"],
    )

    city.to_parquet(CITY_OUT, index=False)

    # ------------------------------------------------------------------
    # G. SUBREGIONAL SUMMARY
    # ------------------------------------------------------------------
    subregion_rows = []

    for subregion, g in d.groupby("un_m49_subregion", dropna=False, sort=True):
        row = {
            "un_m49_subregion": "Missing" if pd.isna(subregion) else str(subregion),
            "city_years": int(len(g)),
            "cities": int(g["city_id"].nunique()),
            "mean_metric_sensitivity_range_pp": float(
                g["metric_sensitivity_range_pp"].mean()
            ),
            "mean_context_sensitivity_max_range_pp": float(
                g["context_sensitivity_max_range_pp"].mean()
            ),
            "spearman_metric_vs_context": spearman_safe(
                g["metric_sensitivity_range_pp"],
                g["context_sensitivity_max_range_pp"],
            ),
        }

        for threshold in THRESHOLDS:
            tag = int(threshold)
            row[f"metric_sensitive_share_ge_{tag}pp"] = float(
                g[f"metric_sensitivity_ge_{tag}pp"].mean()
            )
            row[f"context_sensitive_share_ge_{tag}pp"] = float(
                g[f"context_sensitivity_ge_{tag}pp"].mean()
            )
            row[f"both_sensitive_share_ge_{tag}pp"] = float(
                g[f"both_sensitivities_ge_{tag}pp"].mean()
            )

        subregion_rows.append(row)

    subregion_summary = pd.DataFrame(subregion_rows)
    subregion_summary.to_parquet(SUBREGION_OUT, index=False)

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------
    print("\nG. QA")
    print("-" * 100)

    qa_checks = {
        "merged_rows_38500": len(d) == EXPECTED_ROWS,
        "cities_1100": d["city_id"].nunique() == EXPECTED_CITIES,
        "years_35": d["year"].nunique() == EXPECTED_YEARS,
        "unique_city_year": not d.duplicated(["city_id", "year"]).any(),
        "phase2_metric_range_reproduced": bool(metric_range_match),
        "metric_sensitivity_nonnegative":
            d["metric_sensitivity_range_pp"].ge(0).all(),
        "context_sensitivity_nonnegative":
            d["context_sensitivity_max_range_pp"].ge(0).all(),
        "metric_sensitivity_bounded_0_100":
            d["metric_sensitivity_range_pp"].between(0, 100).all(),
        "context_sensitivity_bounded_0_100":
            d["context_sensitivity_max_range_pp"].between(0, 100).all(),
        "city_summary_rows_1100": len(city) == EXPECTED_CITIES,
        "city_summary_unique_city": city["city_id"].is_unique,
        "overlap_summary_two_thresholds": len(overlap) == len(THRESHOLDS),
        "association_has_europe": (
            (assoc["geography_type"] == "Europe").sum() == 1
        ),
        "all_overlap_shares_bounded":
            overlap[
                [
                    "metric_sensitive_share",
                    "context_sensitive_share",
                    "both_sensitive_share",
                    "jaccard_metric_context_sensitive",
                    "p_context_sensitive_given_metric_sensitive",
                    "p_metric_sensitive_given_context_sensitive",
                ]
            ].apply(
                lambda s: s.dropna().between(0, 1).all()
            ).all(),
        "no_composite_risk_score_created": True,
        "no_trend_refitting": True,
        "no_hac_fdr_recomputation": True,
        "no_rank_recomputation_for_europe": True,
        "no_clustering_rerun": True,
    }

    failed = [k for k, v in qa_checks.items() if not bool(v)]

    if failed:
        raise RuntimeError(
            "STEP 04 QA FAILED:\n"
            + "\n".join(f"  - {x}" for x in failed)
        )

    # Write city-year only after QA.
    d.to_parquet(CITY_YEAR_OUT, index=False)

    qa = {
        "release": "Europe Release 2",
        "step": "04",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "research_question":
            "Are metric-choice sensitivity and geographic-reference sensitivity "
            "concentrated in the same cities and years?",
        "definitions": {
            "metric_sensitivity":
                "Range across frozen Europe-wide UTCI/T2M/NIGHT percentiles.",
            "context_sensitivity":
                "Maximum across metrics of the percentile range spanning "
                "Europe, UN M49 subregion, and country.",
            "thresholds_pp": THRESHOLDS,
            "threshold_note":
                "20 and 30 percentile points are descriptive sensitivity cutoffs, "
                "not physiological or externally validated thresholds.",
        },
        "continuous_association": {
            "city_year_europe_pearson":
                float(assoc.iloc[0]["pearson_metric_vs_context"]),
            "city_year_europe_spearman":
                float(assoc.iloc[0]["spearman_metric_vs_context"]),
            "city_level_pearson":
                city_level_pearson,
            "city_level_spearman":
                city_level_spearman,
        },
        "qa_checks": {k: bool(v) for k, v in qa_checks.items()},
        "outputs": {
            "city_year": str(CITY_YEAR_OUT.relative_to(ROOT)),
            "city_summary": str(CITY_OUT.relative_to(ROOT)),
            "overlap_summary": str(OVERLAP_OUT.relative_to(ROOT)),
            "association_summary": str(ASSOC_OUT.relative_to(ROOT)),
            "subregion_summary": str(SUBREGION_OUT.relative_to(ROOT)),
        },
        "next_step":
            "Hostile-review whether the two sensitivity dimensions are genuinely "
            "related before building deeper disagreement persistence diagnostics.",
    }

    QA_OUT.write_text(json.dumps(qa, indent=2), encoding="utf-8")

    print("\nCITY-LEVEL LONG-RUN ASSOCIATION")
    print("-" * 100)
    print(f"Pearson  : {city_level_pearson:.6f}")
    print(f"Spearman : {city_level_spearman:.6f}")

    print("\nQA")
    print("-" * 100)
    for k, v in qa_checks.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-" * 100)
    for p in [
        CITY_YEAR_OUT,
        CITY_OUT,
        OVERLAP_OUT,
        ASSOC_OUT,
        SUBREGION_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 04 COMPLETE — MULTI-AXIS RANKING SENSITIVITY")
    print("=" * 100)


if __name__ == "__main__":
    main()
