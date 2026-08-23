"""
ORBIDENSE / HEAT MODELING
WEB DATA BUILDER — HISTORICAL EUROPE RELEASE

Build browser-ready JSON / GeoJSON products from completed Phase-2 outputs.
No trends, HAC/FDR results, or clusters are re-estimated here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "app" / "static" / "data"
CITY_OUT = OUT / "cities"
DOWNLOAD_OUT = OUT / "downloads"
STEP50 = ROOT / "work" / "phase2_longterm" / "visual_products" / "step50" / "source_tables"
MULTIMETRIC_FILE = ROOT / "work" / "phase2_longterm" / "processed" / "multimetric" / "phase2_full_multimetric_city_year_1991_2025.parquet"
CITY_TRENDS_FILE = ROOT / "work" / "phase2_longterm" / "analysis" / "trends" / "phase2_city_metric_trends_1991_2025.parquet"

EXPECTED_CITIES = 1100
EXPECTED_YEARS = list(range(1991, 2026))
EXPECTED_CITY_YEARS = 38500

METRIC_KEY = {
    "UTCI": "utci",
    "T2M": "t2m",
    "NIGHT": "night",
    "NIGHTTIME": "night",
    "NIGHT HEAT": "night",
}

PRIMARY_ANNUAL_COLUMNS = {
    "utci": ["utci_p95_c", "utci_p95", "utci"],
    "t2m": ["t2m_p95_c", "t2m_p95", "t2m"],
    "night": ["night_tmean_p95_c", "night_p95_c", "night_t2m_p95_c", "night"],
}

RANK_COLUMN_CANDIDATES = {
    "utci": ["utci_rank", "rank_utci", "utci_annual_rank", "rank_utci_p95"],
    "t2m": ["t2m_rank", "rank_t2m", "rank_air", "t2m_annual_rank", "rank_t2m_p95"],
    "night": ["night_rank", "rank_night", "night_annual_rank", "rank_night_p95"],
}


def banner(text: str) -> None:
    print("=" * 100)
    print(text)
    print("=" * 100)


def clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    return str(value)


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def first_existing(df: pd.DataFrame, candidates: list[str], description: str, required: bool = False) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    if required:
        raise KeyError(
            f"Could not identify {description} column.\n"
            f"Candidates: {candidates}\nAvailable: {df.columns.tolist()}"
        )
    return None


def normalize_metric(value: Any) -> str | None:
    if value is None:
        return None
    return METRIC_KEY.get(str(value).strip().upper())


def read_required(path: Path, description: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required {description}: {path}")
    return pd.read_parquet(path)


def read_optional(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def ensure_output_dirs() -> None:
    for directory in [OUT, CITY_OUT, DOWNLOAD_OUT]:
        directory.mkdir(parents=True, exist_ok=True)


def load_tables() -> dict[str, pd.DataFrame | None]:
    required = {
        "fig01": STEP50 / "fig01_source.parquet",
        "fig01_stats": STEP50 / "fig01_trend_statistics.parquet",
        "fig02": STEP50 / "fig02_source.parquet",
        "fig03": STEP50 / "fig03_source.parquet",
        "fig04": STEP50 / "fig04_source.parquet",
        "fig05": STEP50 / "fig05_source.parquet",
        "fig05_summary": STEP50 / "fig05_metric_summary.parquet",
        "fig06_centroids": STEP50 / "fig06_centroids.parquet",
        "fig06_cities": STEP50 / "fig06_city_clusters.parquet",
        "fig07_pairwise": STEP50 / "fig07_pairwise_summary.parquet",
        "fig07_validation": STEP50 / "fig07_validation_summary.parquet",
        "multimetric": MULTIMETRIC_FILE,
    }
    tables = {k: read_required(p, k) for k, p in required.items()}
    tables["city_trends"] = read_optional(CITY_TRENDS_FILE)
    return tables


def validate_core_inputs(t: dict[str, pd.DataFrame | None]) -> None:
    fig01 = t["fig01"]
    fig01_stats = t["fig01_stats"]
    clusters = t["fig06_cities"]
    multimetric = t["multimetric"]
    assert isinstance(fig01, pd.DataFrame)
    assert isinstance(fig01_stats, pd.DataFrame)
    assert isinstance(clusters, pd.DataFrame)
    assert isinstance(multimetric, pd.DataFrame)

    required_fig01 = {
        "year", "metric", "cities", "observed_europe_city_mean_c",
        "fitted_step44_c", "slope_c_per_decade", "hac_ci_low_c_per_decade",
        "hac_ci_high_c_per_decade", "hac_p_value",
    }
    missing = required_fig01 - set(fig01.columns)
    if missing:
        raise RuntimeError(f"fig01_source missing columns: {sorted(missing)}")
    if len(fig01) != 105:
        raise RuntimeError(f"fig01_source expected 105 rows, found {len(fig01)}")
    if sorted(fig01["year"].astype(int).unique().tolist()) != EXPECTED_YEARS:
        raise RuntimeError("fig01_source does not contain exactly 1991–2025.")
    if len(fig01_stats) != 3:
        raise RuntimeError(f"fig01_trend_statistics expected 3 rows, found {len(fig01_stats)}")
    if len(clusters) != EXPECTED_CITIES or clusters["city_id"].astype(str).nunique() != EXPECTED_CITIES:
        raise RuntimeError("fig06_city_clusters must contain 1,100 unique cities.")
    if len(multimetric) != EXPECTED_CITY_YEARS:
        raise RuntimeError(f"multimetric panel expected 38,500 rows, found {len(multimetric)}")
    if multimetric["city_id"].astype(str).nunique() != EXPECTED_CITIES:
        raise RuntimeError("multimetric panel must contain 1,100 cities.")
    if sorted(multimetric["year"].astype(int).unique().tolist()) != EXPECTED_YEARS:
        raise RuntimeError("multimetric panel must contain 1991–2025.")

    observed_counts = clusters["cluster_id"].value_counts().sort_index().to_dict()
    expected_counts = {1: 235, 2: 132, 3: 121, 4: 467, 5: 145}
    if observed_counts != expected_counts:
        raise RuntimeError(f"Frozen cluster counts changed. Observed={observed_counts}; expected={expected_counts}")


def build_europe_summary(fig01, fig01_stats, fig04, fig05_summary):
    trends = {}
    for _, row in fig01_stats.iterrows():
        key = normalize_metric(row["dimension"])
        if not key:
            continue
        trends[key] = {
            "slope_c_per_decade": clean(row["slope_c_per_decade"]),
            "ci_low": clean(row["hac_ci_low_c_per_decade"]),
            "ci_high": clean(row["hac_ci_high_c_per_decade"]),
            "hac_p_value": clean(row["hac_p_value"]),
            "theil_sen_c_per_decade": clean(row.get("theil_sen_c_per_decade")),
            "mk_tau": clean(row.get("mk_tau")),
            "mk_p_value": clean(row.get("mk_p_value")),
            "fitted_change_1991_2025_c": clean(row.get("fitted_change_1991_2025_c")),
        }

    annual = []
    for year, group in fig01.groupby("year"):
        item = {"year": int(year)}
        for _, row in group.iterrows():
            key = normalize_metric(row["metric"])
            if key:
                item[key] = clean(row["observed_europe_city_mean_c"])
        annual.append(item)
    annual.sort(key=lambda x: x["year"])

    disagreement_annual = []
    if {"year", "measure", "observed_value"}.issubset(fig04.columns):
        for year, group in fig04.groupby("year"):
            item = {"year": int(year)}
            for _, row in group.iterrows():
                item[str(row["measure"])] = clean(row["observed_value"])
            disagreement_annual.append(item)
        disagreement_annual.sort(key=lambda x: x["year"])

    mobility = {}
    for _, row in fig05_summary.iterrows():
        key = normalize_metric(row["dimension"])
        if key:
            mobility[key] = {
                "mean_rank_range": clean(row.get("mean_rank_range")),
                "median_rank_range": clean(row.get("median_rank_range")),
                "mean_rank_sd": clean(row.get("mean_rank_sd")),
                "mean_annual_absolute_rank_change": clean(row.get("mean_annual_absolute_rank_change")),
                "median_annual_absolute_rank_change": clean(row.get("median_annual_absolute_rank_change")),
                "mean_endpoint_absolute_rank_change": clean(row.get("mean_endpoint_absolute_rank_change")),
                "median_endpoint_absolute_rank_change": clean(row.get("median_endpoint_absolute_rank_change")),
                "ever_top_decile_cities": clean(row.get("ever_top_decile_cities")),
                "always_top_decile_cities": clean(row.get("always_top_decile_cities")),
            }

    return {
        "city_count": EXPECTED_CITIES,
        "study_period": "1991–2025 (JJA)",
        "trends": trends,
        "annual": annual,
        "disagreement_annual": disagreement_annual,
        "rank_instability_summary": mobility,
    }


def build_city_trend_lookup(fig02: pd.DataFrame, authoritative: pd.DataFrame | None):
    source = authoritative if authoritative is not None else fig02
    city_col = first_existing(source, ["city_id"], "city ID", True)
    metric_col = first_existing(source, ["dimension", "metric"], "trend metric", True)
    slope_col = first_existing(source, ["slope_c_per_decade", "ols_slope_c_per_decade", "trend_c_per_decade"], "trend slope", True)
    ci_low = first_existing(source, ["hac_ci_low_c_per_decade", "hac_ci_low", "ci_low_c_per_decade"], "HAC CI low")
    ci_high = first_existing(source, ["hac_ci_high_c_per_decade", "hac_ci_high", "ci_high_c_per_decade"], "HAC CI high")
    q_col = first_existing(source, ["hac_q_value", "fdr_q_value", "q_value"], "FDR q")
    sig_col = first_existing(source, ["hac_fdr_significant_05", "fdr_significant_05", "fdr_significant"], "FDR significance")
    theil_col = first_existing(source, ["theil_sen_c_per_decade", "theil_sen_slope_c_per_decade"], "Theil-Sen")
    mk_tau_col = first_existing(source, ["mk_tau", "mann_kendall_tau"], "MK tau")

    lookup = {}
    for _, row in source.iterrows():
        sid = str(row[city_col])
        key = normalize_metric(row[metric_col])
        if not key:
            continue
        lookup.setdefault(sid, {})
        lookup[sid][key] = {
            "slope_c_per_decade": clean(row[slope_col]),
            "ci_low": clean(row[ci_low]) if ci_low else None,
            "ci_high": clean(row[ci_high]) if ci_high else None,
            "q_value": clean(row[q_col]) if q_col else None,
            "fdr_significant": clean(row[sig_col]) if sig_col else None,
            "theil_sen": clean(row[theil_col]) if theil_col else None,
            "mk_tau": clean(row[mk_tau_col]) if mk_tau_col else None,
        }
    return lookup


def build_rank_lookup(fig05: pd.DataFrame):
    lookup = {}
    fields = [
        "rank_1991", "rank_2025", "endpoint_rank_change", "endpoint_absolute_rank_change",
        "mean_rank", "median_rank", "rank_sd", "minimum_rank", "maximum_rank", "rank_range",
        "mean_annual_absolute_rank_change", "median_annual_absolute_rank_change",
        "maximum_annual_absolute_rank_change", "top_decile_years", "top_decile_percent",
        "longest_top_decile_run", "ever_top_decile", "always_top_decile",
        "mean_percentile", "percentile_sd", "percentile_range",
    ]
    for _, row in fig05.iterrows():
        sid = str(row["city_id"])
        key = normalize_metric(row["dimension"])
        if not key:
            continue
        lookup.setdefault(sid, {})
        for field in fields:
            if field in row.index:
                lookup[sid][f"{key}_{field}"] = clean(row[field])
    return lookup


def build_regional_trend_lookup(fig03: pd.DataFrame):
    lookup = {}
    for region, group in fig03.groupby("un_m49_subregion"):
        item = {"label": str(region), "utci": None, "t2m": None, "night": None}
        for _, row in group.iterrows():
            key = normalize_metric(row["dimension"])
            if key:
                item[key] = clean(row["mean_slope_c_per_decade"])
        lookup[str(region)] = item
    return lookup


def build_regimes(centroids, validation, clusters, pairwise):
    zcols = [c for c in centroids.columns if c.startswith("z_")]
    result = {}
    for _, row in validation.iterrows():
        cl = int(row["cluster_id"])
        cent = centroids.loc[centroids["cluster_id"] == cl]
        if len(cent) != 1:
            raise RuntimeError(f"Expected one centroid row for cluster {cl}; found {len(cent)}")
        cent = cent.iloc[0]
        sub = clusters.loc[clusters["cluster_id"] == cl]
        counts = sub["un_m49_subregion"].value_counts().sort_index()
        total = int(counts.sum())
        result[str(cl)] = {
            "cities": clean(row["cities"]),
            "median_assignment_margin": clean(row["median_assignment_margin"]),
            "mean_assignment_margin": clean(row.get("mean_assignment_margin")),
            "median_distance_to_centroid": clean(row.get("median_distance_to_centroid")),
            "low_confidence_cities": clean(row["low_confidence_cities"]),
            "low_confidence_percent": clean(row["low_confidence_percent"]),
            "median_absolute_standardized_difference": clean(row.get("median_absolute_standardized_difference")),
            "centroid": {c.removeprefix("z_").replace("_", " "): clean(cent[c]) for c in zcols},
            "regional_composition": {str(r): float(100.0 * n / total) for r, n in counts.items()},
        }
    return {
        "clusters": result,
        "pairwise": [{k: clean(v) for k, v in rec.items()} for rec in pairwise.to_dict("records")],
    }


def build_disagreement_payload(fig04, clusters):
    annual = []
    if {"year", "measure", "observed_value"}.issubset(fig04.columns):
        for year, group in fig04.groupby("year"):
            item = {"year": int(year)}
            for _, row in group.iterrows():
                item[str(row["measure"])] = clean(row["observed_value"])
            annual.append(item)
        annual.sort(key=lambda x: x["year"])

    cities = []
    for _, row in clusters.iterrows():
        cities.append({
            "city_id": str(row["city_id"]),
            "city_name": clean(row["city_name"]),
            "country": clean(row["country"]),
            "cluster_id": clean(row["cluster_id"]),
            "mean_percentile_range": clean(row.get("mean_percentile_range")),
            "trend_crossmetric_range": clean(row.get("trend_crossmetric_range")),
            "high_disagreement_percent": clean(row.get("high_disagreement_percent")),
        })
    cities.sort(key=lambda x: -1 if x["mean_percentile_range"] is None else x["mean_percentile_range"], reverse=True)
    return {"annual": annual, "cities": cities}


def methods_payload():
    return {
        "data": "<p>The historical release uses the validated Phase-2 European urban-centre products. The principal annual source is the aligned 38,500-row city-year panel covering 1,100 cities and 35 JJA seasons.</p>",
        "scope": "<p>The study uses the fixed Europe Scope V2 sample of 1,100 GHSL urban centres. The six 'Study exception' cities remain a coding exception and are not interpreted as a fifth comparable European macroregion.</p>",
        "metrics": "<p><b>UTCI P95</b> represents high-end thermal stress; <b>T2M P95</b> represents high-end 2 m air temperature; <b>Nighttime P95</b> represents high-end local-civil-time nighttime air temperature.</p>",
        "trends": "<p>Long-term 1991–2025 JJA city trends use the completed Step-44 outputs. OLS slope is reported in °C/decade with Newey–West/HAC inference; Theil–Sen and Mann–Kendall are robustness diagnostics.</p>",
        "fdr": "<p>Benjamini–Hochberg false-discovery-rate correction was applied separately within each metric. The interface distinguishes effect magnitude from corrected statistical evidence.</p>",
        "rankings": "<p>Annual relative position is evaluated separately for UTCI, T2M and nighttime heat. Rank range, rank standard deviation, endpoint movement and top-decile persistence describe temporal mobility.</p>",
        "clustering": "<p>The five empirical heat regimes use the existing K=5 multivariate typology. Cluster IDs are fixed. The website reads the completed centroids and assignments and does not rerun clustering.</p>",
        "validation": "<p>Typology validation uses external heat outcomes, geographic structure, pairwise rank-biserial effects, FDR significance and assignment-confidence diagnostics. Independent observational validation, causal attribution, future projections, surface-temperature analysis and decision optimization are outside this release.</p>",
    }


def main() -> None:
    banner("ORBIDENSE / HEAT MODELING\nWEB DATA BUILDER — HISTORICAL EUROPE RELEASE")
    ensure_output_dirs()
    print("\nProject root:", ROOT)
    print("Website output:", OUT)

    t = load_tables()
    validate_core_inputs(t)

    fig01 = t["fig01"]; fig01_stats = t["fig01_stats"]; fig02 = t["fig02"]
    fig03 = t["fig03"]; fig04 = t["fig04"]; fig05 = t["fig05"]
    fig05_summary = t["fig05_summary"]; centroids = t["fig06_centroids"]
    clusters = t["fig06_cities"]; pairwise = t["fig07_pairwise"]
    validation = t["fig07_validation"]; multimetric = t["multimetric"]
    authoritative_trends = t["city_trends"]

    assert all(isinstance(x, pd.DataFrame) for x in [fig01, fig01_stats, fig02, fig03, fig04, fig05, fig05_summary, centroids, clusters, pairwise, validation, multimetric])

    print("\nCORE INPUT QA: PASS")
    print("  Cities     : 1,100")
    print("  Years      : 1991–2025")
    print("  City-years : 38,500")
    print("  Clusters   :", clusters["cluster_id"].value_counts().sort_index().to_dict())

    annual_cols = {k: first_existing(multimetric, cands, f"{k} annual metric", True) for k, cands in PRIMARY_ANNUAL_COLUMNS.items()}
    rank_cols = {k: c for k, cands in RANK_COLUMN_CANDIDATES.items() if (c := first_existing(multimetric, cands, f"{k} annual rank"))}

    print("\nANNUAL METRIC COLUMNS")
    for k, c in annual_cols.items(): print(f"  {k:<6}: {c}")
    print("\nANNUAL RANK COLUMNS")
    if rank_cols:
        for k, c in rank_cols.items(): print(f"  {k:<6}: {c}")
    else:
        print("  None found in the multimetric panel.")
        print("  Rank summaries will work; city rank trajectories will be empty.")

    europe = build_europe_summary(fig01, fig01_stats, fig04, fig05_summary)
    trend_lookup = build_city_trend_lookup(fig02, authoritative_trends)
    rank_lookup = build_rank_lookup(fig05)
    regional_lookup = build_regional_trend_lookup(fig03)
    regimes = build_regimes(centroids, validation, clusters, pairwise)
    disagreement = build_disagreement_payload(fig04, clusters)

    annual_by_city = {str(cid): g.sort_values("year") for cid, g in multimetric.groupby("city_id")}
    features = []
    city_index = []
    ranking_rows = []

    for _, city in clusters.iterrows():
        sid = str(city["city_id"])
        city_trends = trend_lookup.get(sid, {})
        city_ranks = rank_lookup.get(sid, {})

        for key, frozen_col in [("utci", "utci_trend"), ("t2m", "t2m_trend"), ("night", "night_trend")]:
            city_trends.setdefault(key, {
                "slope_c_per_decade": clean(city[frozen_col]), "ci_low": None, "ci_high": None,
                "q_value": None, "fdr_significant": None, "theil_sen": None, "mk_tau": None,
            })

        props = {
            "city_id": sid, "city_name": clean(city["city_name"]), "country": clean(city["country"]),
            "region": clean(city["un_m49_subregion"]), "population": clean(city["population_2025"]),
            "cluster_id": clean(city["cluster_id"]), "assignment_margin": clean(city.get("assignment_margin")),
            "assignment_margin_percentile": clean(city.get("assignment_margin_percentile")),
            "low_assignment_confidence": clean(city.get("low_assignment_confidence")),
            "mean_percentile_range": clean(city.get("mean_percentile_range")),
            "trend_crossmetric_range": clean(city.get("trend_crossmetric_range")),
            "high_disagreement_percent": clean(city.get("high_disagreement_percent")),
        }
        for key in ["utci", "t2m", "night"]:
            props[f"{key}_trend"] = clean(city_trends[key].get("slope_c_per_decade"))
            props[f"{key}_fdr_significant"] = clean(city_trends[key].get("fdr_significant"))
            if f"{key}_rank_sd" in city_ranks:
                props[f"{key}_rank_sd"] = clean(city_ranks[f"{key}_rank_sd"])

        features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(city["scope_longitude"]), float(city["scope_latitude"])]}, "properties": props})
        city_index.append({"city_id": sid, "city_name": clean(city["city_name"]), "country": clean(city["country"])})
        ranking_rows.append({"city_id": sid, "city_name": clean(city["city_name"]), "country": clean(city["country"]), "region": clean(city["un_m49_subregion"]), "cluster_id": clean(city["cluster_id"]), **city_ranks})

        g = annual_by_city[sid]
        annual_series = [{"year": int(r["year"]), "utci": clean(r[annual_cols["utci"]]), "t2m": clean(r[annual_cols["t2m"]]), "night": clean(r[annual_cols["night"]])} for _, r in g.iterrows()]
        rank_series = []
        if rank_cols:
            rank_series = [{"year": int(r["year"]), "utci": clean(r[rank_cols["utci"]]) if "utci" in rank_cols else None, "t2m": clean(r[rank_cols["t2m"]]) if "t2m" in rank_cols else None, "night": clean(r[rank_cols["night"]]) if "night" in rank_cols else None} for _, r in g.iterrows()]

        mean_range = clean(city.get("mean_percentile_range"))
        if mean_range is None: agreement_label = "—"
        elif mean_range >= 45: agreement_label = "High disagreement"
        elif mean_range >= 25: agreement_label = "Moderate disagreement"
        else: agreement_label = "Higher agreement"

        rank_sd_values = [city_ranks.get("utci_rank_sd"), city_ranks.get("t2m_rank_sd"), city_ranks.get("night_rank_sd")]
        rank_sd_values = [float(v) for v in rank_sd_values if v is not None]
        if not rank_sd_values: stability_label = "—"
        else:
            mean_sd = float(np.mean(rank_sd_values))
            stability_label = "High variability" if mean_sd >= 110 else "Moderate" if mean_sd >= 75 else "More stable"

        low_conf = bool(city.get("low_assignment_confidence", False))
        confidence_label = "Low-confidence assignment" if low_conf else "Higher-confidence assignment"
        cluster_id = int(city["cluster_id"])

        same = clusters.loc[(clusters["cluster_id"] == cluster_id) & (clusters["city_id"].astype(str) != sid)].copy()
        if "distance_to_centroid" in same.columns:
            same = same.sort_values("distance_to_centroid")
        similar = [{"city_id": str(r["city_id"]), "city_name": clean(r["city_name"]), "country": clean(r["country"]), "cluster_id": clean(r["cluster_id"])} for _, r in same.head(5).iterrows()]

        region_name = str(city["un_m49_subregion"])
        benchmark = {
            "city": {"label": clean(city["city_name"]), "utci": clean(city_trends["utci"]["slope_c_per_decade"]), "t2m": clean(city_trends["t2m"]["slope_c_per_decade"]), "night": clean(city_trends["night"]["slope_c_per_decade"])},
            "region": regional_lookup.get(region_name, {"label": region_name, "utci": None, "t2m": None, "night": None}),
            "europe": {"label": "Europe", "utci": europe["trends"].get("utci", {}).get("slope_c_per_decade"), "t2m": europe["trends"].get("t2m", {}).get("slope_c_per_decade"), "night": europe["trends"].get("night", {}).get("slope_c_per_decade")},
        }

        payload = {
            "city_id": sid, "city_name": clean(city["city_name"]), "country": clean(city["country"]),
            "region": clean(city["un_m49_subregion"]), "latitude": clean(city["scope_latitude"]),
            "longitude": clean(city["scope_longitude"]), "population": clean(city["population_2025"]),
            "trends": city_trends, "rankings": {**city_ranks, "stability_label": stability_label},
            "cluster": {"id": cluster_id, "distance_to_centroid": clean(city.get("distance_to_centroid")), "assignment_margin": clean(city.get("assignment_margin")), "assignment_margin_percentile": clean(city.get("assignment_margin_percentile")), "low_assignment_confidence": low_conf, "confidence_label": confidence_label},
            "agreement": {"mean_percentile_range": mean_range, "trend_crossmetric_range": clean(city.get("trend_crossmetric_range")), "high_disagreement_percent": clean(city.get("high_disagreement_percent")), "label": agreement_label, "spearman_utci_t2m": None, "spearman_utci_night": None, "spearman_t2m_night": None},
            "annual_series": annual_series, "rank_series": rank_series, "benchmark": benchmark, "similar_cities": similar,
        }
        dump_json(CITY_OUT / f"{sid}.json", payload)

    city_index.sort(key=lambda x: (str(x["city_name"]).casefold(), str(x["country"]).casefold(), str(x["city_id"])))

    dump_json(OUT / "metadata.json", {"release": "Research release v0.1", "study_period": "1991–2025 (JJA)", "city_count": EXPECTED_CITIES, "metrics": ["UTCI P95", "T2M P95", "Nighttime P95"], "scientific_recalculation": False})
    dump_json(OUT / "europe_summary.json", europe)
    dump_json(OUT / "cities.geojson", {"type": "FeatureCollection", "features": features})
    dump_json(OUT / "city_index.json", city_index)
    dump_json(OUT / "regimes.json", regimes)
    dump_json(OUT / "rankings.json", {"cities": ranking_rows})
    dump_json(OUT / "disagreement.json", disagreement)
    dump_json(OUT / "methods.json", methods_payload())
    pd.DataFrame([f["properties"] for f in features]).to_csv(DOWNLOAD_OUT / "city_summary.csv", index=False)

    city_files = list(CITY_OUT.glob("*.json"))
    if len(city_files) != EXPECTED_CITIES or len(features) != EXPECTED_CITIES or len(city_index) != EXPECTED_CITIES:
        raise RuntimeError("Web-output city count is not 1,100.")

    annual_lengths = [len(json.loads(p.read_text(encoding="utf-8"))["annual_series"]) for p in city_files]
    if not all(n == 35 for n in annual_lengths):
        raise RuntimeError("At least one city JSON does not contain exactly 35 annual observations.")

    print("\n")
    banner("WEB DATA BUILD COMPLETE")
    print("\nOutput:", OUT)
    print(f"Cities             : {len(features):,}")
    print(f"City JSON files    : {len(city_files):,}")
    print(f"Annual city series : {min(annual_lengths)}–{max(annual_lengths)} rows/city")
    print("\nEurope trends:")
    for key in ["utci", "t2m", "night"]:
        print(f"  {key.upper():<6} {europe['trends'].get(key, {}).get('slope_c_per_decade')} °C/decade")
    print("\nCluster counts:")
    print(clusters["cluster_id"].value_counts().sort_index().to_string())
    print("\nCity trend source:")
    print(CITY_TRENDS_FILE if authoritative_trends is not None else "Step-50 Figure-2 source fallback")
    print("\nAnnual rank trajectories:")
    print("Existing city-year rank columns exported." if rank_cols else "No existing city-year rank columns detected; rank-summary pages work, trajectory panel remains empty.")
    print("\nScientific safeguards:")
    print("  [PASS] No trend refitting")
    print("  [PASS] No HAC/FDR recomputation")
    print("  [PASS] No clustering rerun")
    print("  [PASS] Frozen cluster IDs preserved")
    print("  [PASS] 1,100 city records created")
    print("  [PASS] 35 annual observations per city")
    print("\nREADY TO START THE FLASK WEBSITE")


if __name__ == "__main__":
    main()