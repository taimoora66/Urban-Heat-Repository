"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 08D — TWO-REGIME ROBUSTNESS

Purpose
-------
Stress-test the descriptive NIGHT-dominant vs DAY-dominant persistent
cross-metric disagreement result from Step 08C.

This step:
1. uses the frozen 08C city profiles;
2. bootstraps pre-specified NIGHT-vs-DAY thermal contrasts;
3. tests classification stability from annual signed day-vs-night percentile
   differences across alternative magnitude/persistence thresholds;
4. checks whether key contrasts survive simple geographic adjustment;
5. does NOT rerun clustering, refit long-term trends, recompute Europe ranks,
   or create a composite risk score.

Important
---------
This is a robustness/descriptive audit, not a causal analysis.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
P2 = ROOT / "work" / "phase2_longterm"
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = P3 / "analysis" / "two_regime_audit" / "two_regime_city_profiles.parquet"
ANNUAL = P2 / "processed" / "multimetric" / "phase2_full_multimetric_city_year_1991_2025.parquet"
QA08C = P3 / "qa" / "step08C_two_regime_audit_qa.json"

OUT = P3 / "analysis" / "two_regime_robustness"
QA_DIR = P3 / "qa"

BOOT_OUT = OUT / "prespecified_effect_bootstrap.parquet"
STABILITY_OUT = OUT / "classification_stability.parquet"
GRID_OUT = OUT / "classification_threshold_grid.parquet"
ADJ_OUT = OUT / "geographic_adjustment.parquet"
SUMMARY_OUT = OUT / "two_regime_robustness_summary.json"
QA_OUT = QA_DIR / "step08D_two_regime_robustness_qa.json"

NIGHT = "STRICT_NIGHT_DOMINANT"
DAY = "STRICT_DAY_DOMINANT"

# Pre-specified before examining 08D output.
FEATURES = [
    "mean_night_tmin_mean_c",
    "mean_night_tmin_p95_c",
    "mean_nights_tmin_ge_20",
    "mean_night_tmean_mean_c",
    "mean_nights_tmean_ge_20",
    "mean_t2m_p99_c",
    "mean_t2m_max_c",
    "mean_utci_p99_c",
    "mean_hours_utci_ge_32",
]

MAG_THRESHOLDS_PP = [15.0, 20.0, 25.0, 30.0]
PERSISTENCE_THRESHOLDS = [0.50, 0.60, 0.70, 0.80]
BOOTSTRAPS = 10000
SEED = 20260823


def standardized_mean_difference(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)
    pooled = np.sqrt(((len(a)-1)*va + (len(b)-1)*vb) / (len(a)+len(b)-2))
    return (np.mean(a) - np.mean(b)) / pooled if pooled > 0 else np.nan


def bootstrap_difference(a, b, rng, n_boot=BOOTSTRAPS):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    obs = float(np.mean(a) - np.mean(b))
    vals = np.empty(n_boot)
    for i in range(n_boot):
        aa = rng.choice(a, size=len(a), replace=True)
        bb = rng.choice(b, size=len(b), replace=True)
        vals[i] = np.mean(aa) - np.mean(bb)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    sign_stability = float(np.mean(np.sign(vals) == np.sign(obs)))
    return obs, float(lo), float(hi), sign_stability


def ols_with_hc3(df, y, regime_col="is_night"):
    """Small dependency-light OLS with HC3 robust covariance."""
    work = df[[y, regime_col, "scope_latitude", "scope_longitude"]].dropna().copy()
    # Add subregion fixed effects if available.
    if "un_m49_subregion" in df.columns:
        work = df[[y, regime_col, "scope_latitude", "scope_longitude", "un_m49_subregion"]].dropna().copy()
        dummies = pd.get_dummies(work["un_m49_subregion"], prefix="region", drop_first=True, dtype=float)
    else:
        dummies = pd.DataFrame(index=work.index)

    X = pd.DataFrame({
        "intercept": 1.0,
        "is_night": work[regime_col].astype(float),
        "latitude": work["scope_latitude"].astype(float),
        "longitude": work["scope_longitude"].astype(float),
    }, index=work.index)
    X = pd.concat([X, dummies], axis=1)
    yv = work[y].astype(float).to_numpy()
    Xm = X.to_numpy(dtype=float)

    inv = np.linalg.pinv(Xm.T @ Xm)
    beta = inv @ Xm.T @ yv
    resid = yv - Xm @ beta
    h = np.sum((Xm @ inv) * Xm, axis=1)
    denom = np.maximum(1.0 - h, 1e-8)
    u = resid / denom
    meat = Xm.T @ ((u[:, None] ** 2) * Xm)
    cov = inv @ meat @ inv
    se = np.sqrt(np.maximum(np.diag(cov), 0))

    idx = list(X.columns).index("is_night")
    est = float(beta[idx])
    serr = float(se[idx])
    return len(work), est, serr, est - 1.96*serr, est + 1.96*serr


def main():
    print("="*100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 08D — TWO-REGIME ROBUSTNESS")
    print("="*100)

    for p in [PROFILE, ANNUAL, QA08C]:
        if not p.exists():
            raise FileNotFoundError(p)

    qa08c = json.loads(QA08C.read_text(encoding="utf-8"))
    if qa08c.get("status") != "PASS":
        raise RuntimeError("Step 08C must PASS before 08D.")

    OUT.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    prof = pd.read_parquet(PROFILE)
    annual = pd.read_parquet(ANNUAL)

    strict = prof[prof["regime"].isin([NIGHT, DAY])].copy()
    strict["is_night"] = (strict["regime"] == NIGHT).astype(int)

    print("\nA. FROZEN INPUTS")
    print("-"*100)
    print("08C city profiles :", len(prof))
    print("Strict NIGHT      :", int((strict["regime"] == NIGHT).sum()))
    print("Strict DAY        :", int((strict["regime"] == DAY).sum()))
    print("Annual panel      :", len(annual))

    missing = [c for c in FEATURES if c not in strict.columns]
    if missing:
        raise RuntimeError("Missing pre-specified profile features:\n" + "\n".join(missing))

    # ------------------------------------------------------------------
    # B. BOOTSTRAP PRE-SPECIFIED CONTRASTS
    # ------------------------------------------------------------------
    print("\nB. BOOTSTRAP PRE-SPECIFIED NIGHT-vs-DAY CONTRASTS")
    print("-"*100)
    rng = np.random.default_rng(SEED)
    boot_rows = []

    for f in FEATURES:
        a = strict.loc[strict["regime"] == NIGHT, f].dropna().to_numpy()
        b = strict.loc[strict["regime"] == DAY, f].dropna().to_numpy()
        diff, lo, hi, sign_stability = bootstrap_difference(a, b, rng)
        smd = standardized_mean_difference(a, b)
        boot_rows.append({
            "feature": f,
            "night_n": len(a),
            "day_n": len(b),
            "night_mean": float(np.mean(a)),
            "day_mean": float(np.mean(b)),
            "night_minus_day": diff,
            "bootstrap_ci_low": lo,
            "bootstrap_ci_high": hi,
            "standardized_mean_difference": smd,
            "bootstrap_direction_stability": sign_stability,
            "ci_excludes_zero": bool((lo > 0) or (hi < 0)),
        })

    boot = pd.DataFrame(boot_rows)
    boot.to_parquet(BOOT_OUT, index=False)
    print(boot.to_string(index=False))

    # ------------------------------------------------------------------
    # C. ANNUAL SIGNED DAY-NIGHT SIGNAL
    # ------------------------------------------------------------------
    print("\nC. CLASSIFICATION STABILITY ACROSS ALTERNATIVE DEFINITIONS")
    print("-"*100)

    req = ["city_id", "year", "utci_percentile", "t2m_percentile", "night_percentile"]
    if any(c not in annual.columns for c in req):
        raise RuntimeError("Frozen annual panel lacks required percentile columns.")

    a = annual[req].copy()
    a["day_percentile"] = a[["utci_percentile", "t2m_percentile"]].mean(axis=1)
    a["day_minus_night_pp"] = a["day_percentile"] - a["night_percentile"]

    city_ids = strict["city_id"].tolist()
    a = a[a["city_id"].isin(city_ids)].copy()

    grid_rows = []
    class_records = []

    for mag in MAG_THRESHOLDS_PP:
        temp = a.copy()
        temp["night_signal"] = temp["day_minus_night_pp"] <= -mag
        temp["day_signal"] = temp["day_minus_night_pp"] >= mag

        cs = temp.groupby("city_id").agg(
            years=("year", "count"),
            night_years=("night_signal", "sum"),
            day_years=("day_signal", "sum"),
            mean_signed_pp=("day_minus_night_pp", "mean"),
            median_signed_pp=("day_minus_night_pp", "median"),
        ).reset_index()
        cs["night_share"] = cs["night_years"] / cs["years"]
        cs["day_share"] = cs["day_years"] / cs["years"]

        for persist in PERSISTENCE_THRESHOLDS:
            cc = cs.copy()
            cc["alternative_class"] = "UNCLASSIFIED"
            cc.loc[(cc["night_share"] >= persist) & (cc["night_share"] > cc["day_share"]),
                   "alternative_class"] = NIGHT
            cc.loc[(cc["day_share"] >= persist) & (cc["day_share"] > cc["night_share"]),
                   "alternative_class"] = DAY

            merged = strict[["city_id", "regime"]].merge(
                cc[["city_id", "alternative_class", "night_share", "day_share",
                    "mean_signed_pp", "median_signed_pp"]],
                on="city_id", how="left"
            )
            merged["matches_08c_direction"] = merged["regime"] == merged["alternative_class"]

            grid_rows.append({
                "magnitude_threshold_pp": mag,
                "persistence_threshold": persist,
                "strict_cities": len(merged),
                "classified_night": int((merged["alternative_class"] == NIGHT).sum()),
                "classified_day": int((merged["alternative_class"] == DAY).sum()),
                "unclassified": int((merged["alternative_class"] == "UNCLASSIFIED").sum()),
                "matches_08c": int(merged["matches_08c_direction"].sum()),
                "match_share_all_strict": float(merged["matches_08c_direction"].mean()),
            })

            for _, r in merged.iterrows():
                class_records.append({
                    "city_id": r["city_id"],
                    "baseline_regime": r["regime"],
                    "magnitude_threshold_pp": mag,
                    "persistence_threshold": persist,
                    "alternative_class": r["alternative_class"],
                    "matches_08c_direction": bool(r["matches_08c_direction"]),
                    "night_share": r["night_share"],
                    "day_share": r["day_share"],
                    "mean_signed_pp": r["mean_signed_pp"],
                    "median_signed_pp": r["median_signed_pp"],
                })

    grid = pd.DataFrame(grid_rows)
    rec = pd.DataFrame(class_records)

    stability = rec.groupby(["city_id", "baseline_regime"]).agg(
        definitions_tested=("alternative_class", "size"),
        definitions_matching=("matches_08c_direction", "sum"),
        definitions_unclassified=("alternative_class", lambda s: int((s == "UNCLASSIFIED").sum())),
        definitions_opposite=("alternative_class", lambda s: 0),  # filled below
    ).reset_index()

    opposite = []
    for cid, g in rec.groupby("city_id"):
        base = g["baseline_regime"].iloc[0]
        opp = DAY if base == NIGHT else NIGHT
        opposite.append((cid, int((g["alternative_class"] == opp).sum())))
    opp_df = pd.DataFrame(opposite, columns=["city_id", "definitions_opposite"])
    stability = stability.drop(columns=["definitions_opposite"]).merge(opp_df, on="city_id")
    stability["direction_stability_share"] = (
        stability["definitions_matching"] / stability["definitions_tested"]
    )

    grid.to_parquet(GRID_OUT, index=False)
    stability.to_parquet(STABILITY_OUT, index=False)

    print("\nTHRESHOLD GRID")
    print(grid.to_string(index=False))
    print("\nCITY STABILITY SUMMARY")
    print(stability.groupby("baseline_regime").agg(
        cities=("city_id", "size"),
        mean_direction_stability=("direction_stability_share", "mean"),
        median_direction_stability=("direction_stability_share", "median"),
        fully_stable=("direction_stability_share", lambda s: int((s == 1).sum())),
        ever_opposite=("definitions_opposite", lambda s: int((s > 0).sum())),
    ).to_string())

    # ------------------------------------------------------------------
    # D. SIMPLE GEOGRAPHIC ADJUSTMENT
    # ------------------------------------------------------------------
    print("\nD. SIMPLE GEOGRAPHIC ADJUSTMENT")
    print("-"*100)
    adj_rows = []
    for f in FEATURES:
        n, est, se, lo, hi = ols_with_hc3(strict, f)
        adj_rows.append({
            "feature": f,
            "n": n,
            "adjusted_night_minus_day": est,
            "hc3_se": se,
            "ci_low": lo,
            "ci_high": hi,
            "ci_excludes_zero": bool((lo > 0) or (hi < 0)),
            "adjustment": "latitude + longitude + UN M49 subregion fixed effects",
        })

    adj = pd.DataFrame(adj_rows)
    adj.to_parquet(ADJ_OUT, index=False)
    print(adj.to_string(index=False))

    # ------------------------------------------------------------------
    # E. ROBUSTNESS SUMMARY / QA
    # ------------------------------------------------------------------
    strong_boot = int(boot["ci_excludes_zero"].sum())
    stable_direction = int((stability["direction_stability_share"] >= 0.75).sum())
    ever_opposite = int((stability["definitions_opposite"] > 0).sum())
    adjusted_survive = int(adj["ci_excludes_zero"].sum())

    summary = {
        "release": "Europe Release 2",
        "step": "08D",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "interpretation_scope": "descriptive robustness; not causal",
        "strict_night": int((strict["regime"] == NIGHT).sum()),
        "strict_day": int((strict["regime"] == DAY).sum()),
        "prespecified_features": FEATURES,
        "bootstrap_replicates": BOOTSTRAPS,
        "bootstrap_features_ci_excluding_zero": strong_boot,
        "cities_direction_stable_at_least_75pct_definitions": stable_direction,
        "cities_ever_switching_to_opposite_direction": ever_opposite,
        "geographically_adjusted_features_ci_excluding_zero": adjusted_survive,
    }

    qa = {
        "08c_pass": qa08c.get("status") == "PASS",
        "profile_rows_1100": len(prof) == 1100,
        "strict_night_68": int((strict["regime"] == NIGHT).sum()) == 68,
        "strict_day_19": int((strict["regime"] == DAY).sum()) == 19,
        "annual_rows_38500": len(annual) == 38500,
        "bootstrap_all_prespecified_features": len(boot) == len(FEATURES),
        "threshold_grid_complete": len(grid) == len(MAG_THRESHOLDS_PP) * len(PERSISTENCE_THRESHOLDS),
        "stability_rows_87": len(stability) == 87,
        "adjustment_all_prespecified_features": len(adj) == len(FEATURES),
        "no_reclustering": True,
        "no_longterm_trend_refitting": True,
        "no_europe_rank_recomputation": True,
        "no_composite_risk_score": True,
        "no_causal_claim": True,
    }

    failed = [k for k, v in qa.items() if not bool(v)]
    if failed:
        raise RuntimeError("STEP 08D QA FAILED:\n" + "\n".join(failed))

    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    QA_OUT.write_text(json.dumps({
        "release": "Europe Release 2",
        "step": "08D",
        "status": "PASS",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "qa_checks": qa,
        "outputs": {
            "bootstrap": str(BOOT_OUT.relative_to(ROOT)),
            "stability": str(STABILITY_OUT.relative_to(ROOT)),
            "threshold_grid": str(GRID_OUT.relative_to(ROOT)),
            "geographic_adjustment": str(ADJ_OUT.relative_to(ROOT)),
            "summary": str(SUMMARY_OUT.relative_to(ROOT)),
        }
    }, indent=2), encoding="utf-8")

    print("\nE. ROBUSTNESS SUMMARY")
    print("-"*100)
    print(json.dumps(summary, indent=2))

    print("\nQA")
    print("-"*100)
    for k, v in qa.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    print("\nOUTPUTS")
    print("-"*100)
    for p in [BOOT_OUT, STABILITY_OUT, GRID_OUT, ADJ_OUT, SUMMARY_OUT, QA_OUT]:
        print(p)

    print("\n" + "="*100)
    print("STEP 08D COMPLETE — TWO-REGIME ROBUSTNESS")
    print("="*100)


if __name__ == "__main__":
    main()
