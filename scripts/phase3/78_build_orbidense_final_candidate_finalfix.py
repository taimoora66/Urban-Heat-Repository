from pathlib import Path
import json
import shutil
import hashlib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PHASE2 = ROOT / "work" / "phase2_longterm" / "release"
PHASE3 = ROOT / "work" / "phase3_europe_release2"
FOUNDATION = PHASE3 / "foundation"
PUBLICATION = PHASE3 / "figures" / "publication"
FROZEN = PHASE3 / "final_manuscript_figure_release"

SITE = PHASE3 / "website_final_candidate"
ASSETS = SITE / "assets"
FIGDIR = ASSETS / "figures"
DATADIR = ASSETS / "data"

if SITE.exists():
    shutil.rmtree(SITE)
FIGDIR.mkdir(parents=True, exist_ok=True)
DATADIR.mkdir(parents=True, exist_ok=True)

def read_parquet(path):
    try:
        return pd.read_parquet(path)
    except Exception:
        return None

def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None

def norm(x):
    return str(x).strip().lower().replace(" ", "_").replace("-", "_")

def find_col(df, candidates):
    if df is None:
        return None
    lookup = {norm(c): c for c in df.columns}
    for c in candidates:
        if norm(c) in lookup:
            return lookup[norm(c)]
    return None

def clean(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    try:
        if pd.isna(v):
            return None
    except Exception:
        pass
    return v

def records(df):
    if df is None:
        return []
    return [{str(k): clean(v) for k, v in r.items()} for r in df.to_dict(orient="records")]

def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    return None

# ---------------------------------------------------------------------
# Final figures
# ---------------------------------------------------------------------
figure_candidates = {
    1: [PHASE2 / "publication_figures" / "rendered" / "figure01_study_design" / "Figure_01_study_design.png"],
    2: [PHASE2 / "publication_figures" / "rendered" / "figure02_city_trend_maps" / "Figure_02_city_trend_maps.png"],
    3: [PHASE2 / "publication_figures" / "rendered" / "figure03_regional_heterogeneity" / "Figure_03_regional_heterogeneity.png"],
    4: [PUBLICATION / "Figure_4_metric_context_sensitivity.png"],
    5: [PUBLICATION / "Figure_5_sensitivity_robustness.png"],
    6: [PUBLICATION / "Figure_6_geographic_context.png"],
    7: [PUBLICATION / "Figure_7_final_robustness.png"],
}

if (FROZEN / "figures").exists():
    for n in range(1, 8):
        p = FROZEN / "figures" / f"Figure_{n:02d}"
        pngs = list(p.glob("*.png"))
        if pngs:
            figure_candidates[n].insert(0, pngs[0])

figure_available = {}
for n, candidates in figure_candidates.items():
    src = first_existing(candidates)
    if src:
        shutil.copy2(src, FIGDIR / f"figure-{n}.png")
        figure_available[n] = True
    else:
        figure_available[n] = False

# ---------------------------------------------------------------------
# Frozen evidence tables
# ---------------------------------------------------------------------
identity = read_parquet(FOUNDATION / "city_identity.parquet")
metric = read_parquet(FOUNDATION / "city_metric_evidence.parquet")
crossmetric = read_parquet(FOUNDATION / "city_crossmetric_evidence.parquet")
typology = read_parquet(FOUNDATION / "city_typology_evidence.parquet")

f6 = read_parquet(PUBLICATION / "Figure_6_source.parquet")
f7_rank = read_parquet(PUBLICATION / "Figure_7_window_rank_source.parquet")
f7_top20 = read_parquet(PUBLICATION / "Figure_7_top20_source.parquet")
f7_adjust = read_parquet(PUBLICATION / "Figure_7_adjustment_source.parquet")
f7_perturb = read_parquet(PUBLICATION / "Figure_7_perturbation_source.parquet")
manifest = read_csv(FROZEN / "manifest.csv")

# ---------------------------------------------------------------------
# City identity
# ---------------------------------------------------------------------
cities = []
if identity is not None and len(identity):
    cid = find_col(identity, ["city_id", "id"])
    cname = find_col(identity, ["city_name", "city", "name"])
    country = find_col(identity, ["country"])
    region = find_col(identity, ["un_m49_subregion", "subregion", "region"])
    lat = find_col(identity, ["scope_latitude", "latitude", "lat"])
    lon = find_col(identity, ["scope_longitude", "longitude", "lon"])
    pop = find_col(identity, ["population", "population_total", "population_2020", "population_2025"])

    for _, r in identity.iterrows():
        if cname is None or pd.isna(r[cname]):
            continue
        cities.append({
            "city_id": int(r[cid]) if cid and not pd.isna(r[cid]) else None,
            "city_name": str(r[cname]),
            "country": None if not country or pd.isna(r[country]) else str(r[country]),
            "region": None if not region or pd.isna(r[region]) else str(r[region]),
            "latitude": None if not lat or pd.isna(r[lat]) else float(r[lat]),
            "longitude": None if not lon or pd.isna(r[lon]) else float(r[lon]),
            "population": None if not pop or pd.isna(r[pop]) else float(r[pop]),
        })

# ---------------------------------------------------------------------
# City metric evidence
# Exact frozen Phase-2 schema verified on 2026-08-23:
# 3,300 rows = 1,100 cities x 3 dimensions
# Dimensions: NIGHT, T2M, UTCI
# ---------------------------------------------------------------------
city_metrics = {}

if metric is not None and len(metric):
    required_metric_columns = [
        "city_id",
        "dimension",
        "metric",
        "slope_c_per_decade",
        "hac_ci_low_c_per_decade",
        "hac_ci_high_c_per_decade",
        "hac_p_value",
        "hac_q_value",
        "hac_fdr_significant_05",
        "trend_direction",
        "robust_direction_agreement",
        "rank_1991",
        "rank_2025",
        "endpoint_rank_change",
        "mean_percentile",
        "percentile_range",
    ]

    missing_metric_columns = [
        c for c in required_metric_columns
        if c not in metric.columns
    ]

    if missing_metric_columns:
        raise RuntimeError(
            "city_metric_evidence.parquet does not match the verified "
            "Phase-2 schema. Missing columns: "
            + ", ".join(missing_metric_columns)
        )

    for _, r in metric.iterrows():

        if (
            pd.isna(r["city_id"])
            or
            pd.isna(r["dimension"])
            or
            pd.isna(r["slope_c_per_decade"])
        ):
            continue

        dimension = str(
            r["dimension"]
        ).strip().upper()

        if dimension == "UTCI":
            key = "UTCI"

        elif dimension == "T2M":
            key = "T2M"

        elif dimension == "NIGHT":
            key = "NIGHT"

        else:
            continue

        city_id = str(
            int(r["city_id"])
        )

        city_metrics.setdefault(
            city_id,
            {}
        )[key] = {

            "metric":
                str(r["metric"]),

            "trend_per_decade":
                float(r["slope_c_per_decade"]),

            "hac_ci_low":
                float(r["hac_ci_low_c_per_decade"]),

            "hac_ci_high":
                float(r["hac_ci_high_c_per_decade"]),

            "hac_p_value":
                float(r["hac_p_value"]),

            "hac_q_value":
                float(r["hac_q_value"]),

            "hac_fdr_significant":
                bool(r["hac_fdr_significant_05"]),

            "trend_direction":
                str(r["trend_direction"]),

            "robust_direction_agreement":
                bool(r["robust_direction_agreement"]),

            "rank_1991":
                float(r["rank_1991"]),

            "rank_2025":
                float(r["rank_2025"]),

            "endpoint_rank_change":
                float(r["endpoint_rank_change"]),

            "mean_percentile":
                float(r["mean_percentile"]),

            "percentile_range":
                float(r["percentile_range"]),
        }

    expected_metric_rows = 3300
    expected_metric_cities = 1100

    if len(metric) != expected_metric_rows:
        raise RuntimeError(
            f"Expected {expected_metric_rows} metric rows, "
            f"found {len(metric)}."
        )

    if len(city_metrics) != expected_metric_cities:
        raise RuntimeError(
            f"Expected metric evidence for {expected_metric_cities} cities, "
            f"found {len(city_metrics)}."
        )

# ---------------------------------------------------------------------
# Typology evidence
# ---------------------------------------------------------------------
typology_summary = []
city_typologies = {}

if typology is not None and len(typology):
    t_cid = find_col(typology, ["city_id", "id"])
    t_cluster = find_col(typology, ["cluster", "cluster_id", "typology", "typology_id"])
    t_conf = find_col(typology, ["confidence", "cluster_confidence", "membership_confidence", "silhouette"])

    if t_cluster:
        g = typology.groupby(t_cluster, dropna=False).size().reset_index(name="n")
        total = max(int(g["n"].sum()), 1)
        for _, r in g.iterrows():
            typology_summary.append({
                "cluster": str(r[t_cluster]),
                "n": int(r["n"]),
                "share_percent": float(r["n"]) / total * 100,
            })

        if t_cid:
            for _, r in typology.iterrows():
                if pd.isna(r[t_cid]) or pd.isna(r[t_cluster]):
                    continue
                city_typologies[str(int(r[t_cid]))] = {
                    "cluster": str(r[t_cluster]),
                    "confidence": None if not t_conf or pd.isna(r[t_conf]) else float(r[t_conf]),
                }

manifest_rows = records(manifest)

facts = {
    "urban_centres": 1100,
    "summer_seasons": 35,
    "study_period": "1991–2025",
    "season": "JJA",
    "thermal_dimensions": 3,
    "city_years": 38500,
    "strict_profiles": 87,
    "strict_night": 68,
    "strict_day": 19,
    "figure_audit_pass": 57,
    "figure_audit_warn": 0,
    "figure_audit_fail": 0,
}

evidence_states = [
    {"label":"European reanalysis evidence","state":"released","note":"1991–2025 multi-metric city evidence"},
    {"label":"Computational QA","state":"released","note":"Frozen publication-figure QA complete"},
    {"label":"Metric/context sensitivity","state":"released","note":"Phase-3 sensitivity evidence"},
    {"label":"Geographic association","state":"released","note":"Strict-profile association analysis"},
    {"label":"Independent station validation","state":"pending","note":"Not part of current frozen release"},
    {"label":"Neighbourhood LST analysis","state":"locked","note":"Future evidence layer"},
    {"label":"Cooling-equity analysis","state":"locked","note":"Future evidence layer"},
    {"label":"Causal intervention evidence","state":"locked","note":"Future evidence layer"},
]

site_data = {
    "facts": facts,
    "cities": cities,
    "city_metrics": city_metrics,
    "crossmetric": records(crossmetric),
    "typology_summary": typology_summary,
    "city_typologies": city_typologies,
    "strict_profiles": records(f6),
    "robustness": {
        "rank_windows": records(f7_rank),
        "top20": records(f7_top20),
        "adjustments": records(f7_adjust),
        "perturbations": records(f7_perturb),
    },
    "evidence_states": evidence_states,
    "figure_available": figure_available,
    "manifest": manifest_rows,
    "release": {"status":"Research release v1.0","date":"August 2026"},
}

(DATADIR / "site_data.json").write_text(
    json.dumps(site_data, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

HTML = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="ORBIDENSE - European Urban Heat Observatory">
<title>ORBIDENSE - European Urban Heat Observatory</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<link rel="stylesheet" href="styles.css">
</head>
<body>
<div class="shell">
<header class="topbar">
  <button class="brand" data-route="overview">
    <span class="brand-mark">◇</span>
    <span><strong>ORBIDENSE</strong><small>EUROPEAN URBAN HEAT OBSERVATORY</small></span>
  </button>
  <nav class="topnav">
    <button class="active" data-route="overview">Overview</button>
    <button data-route="europe">Europe</button>
    <button data-route="city">City Explorer</button>
    <button data-route="typologies">Typologies</button>
    <button data-route="rankings">Rankings</button>
    <button data-route="evidence">Evidence</button>
    <button data-route="methods">Methods</button>
    <button data-route="data">Data</button>
    <button data-route="about">About</button>
  </nav>
  <div class="top-actions">
    <span class="release-pill"><i></i> Release v1.0</span>
    <button id="contrast" class="icon-btn">◐</button>
    <button id="download" class="primary">⇩ Data</button>
  </div>
</header>

<main>
<section id="overview" class="page active">
  <div class="hero panel">
    <div class="hero-copy">
      <span class="eyebrow">EUROPEAN URBAN HEAT · 1991-2025</span>
      <h1>Heat rankings depend on what we measure.</h1>
      <p>ORBIDENSE follows 1,100 European urban centres across 35 summer seasons using UTCI, near-surface air temperature and nighttime heat. It asks where warming is occurring and when city rankings remain stable across metric, time and geographic context.</p>
      <div class="buttons"><button class="primary" data-route="europe">Explore Europe →</button><button class="secondary" data-route="evidence">Research evidence</button></div>
      <div class="metric-key"><span><i class="u"></i>UTCI P95</span><span><i class="t"></i>T2M P95</span><span><i class="n"></i>Night P95</span></div>
    </div>
    <div id="overview-map" class="map hero-map"></div>
  </div>

  <div class="stats">
    <article><span>URBAN CENTRES</span><strong>1,100</strong><small>across Europe</small></article>
    <article><span>TIME</span><strong>35</strong><small>JJA seasons</small></article>
    <article><span>HEAT DIMENSIONS</span><strong>3</strong><small>UTCI · T2M · Night</small></article>
    <article><span>CITY-YEARS</span><strong>38,500</strong><small>analysed</small></article>
    <article><span>STRICT PROFILES</span><strong>87</strong><small>68 NIGHT · 19 DAY</small></article>
    <article><span>FIGURE QA</span><strong>57/57</strong><small>0 warn · 0 fail</small></article>
  </div>

  <div class="section-title"><div><span class="eyebrow">EVIDENCE CHAIN</span><h2>Seven analytical steps, one research story.</h2></div><p>Publication figures remain available, but the observatory exposes the evidence as research modules.</p></div>
  <div class="chain">
    <button data-route="europe"><span>01</span><strong>Study design</strong><small>Scope, coverage, dimensions</small></button>
    <button data-route="europe"><span>02</span><strong>Long-term trends</strong><small>Widespread, heterogeneous</small></button>
    <button data-route="europe"><span>03</span><strong>Regional heterogeneity</strong><small>Ordering differs by metric</small></button>
    <button data-route="evidence"><span>04</span><strong>Metric & context</strong><small>Distinct sensitivities</small></button>
    <button data-route="evidence"><span>05</span><strong>Threshold robustness</strong><small>Prevalence changes</small></button>
    <button data-route="evidence"><span>06</span><strong>Geographic context</strong><small>Strict profiles differ</small></button>
    <button data-route="rankings"><span>07</span><strong>Robustness</strong><small>Direction ≠ membership</small></button>
  </div>

  <div class="overview-status">
    <article class="panel"><span class="state released">RELEASED</span><h3>Historical multi-metric evidence</h3><p>Frozen upstream outputs power the site. The browser does not recompute historical science.</p></article>
    <article class="panel"><span class="state pending">PENDING</span><h3>Independent station validation</h3><p>Not part of the current release and therefore not shown as completed evidence.</p></article>
    <article class="panel"><span class="state locked">LOCKED</span><h3>Neighbourhood and intervention layers</h3><p>LST, cooling equity and causal intervention modules remain future evidence layers.</p></article>
  </div>
</section>

<section id="europe" class="page">
  <div class="page-title"><div><span class="eyebrow">EXPLORE EUROPE</span><h2>Continental heat evidence</h2><p>Explore locations, thermal dimensions and strict disagreement profiles without compressing them into a single score.</p></div><div class="toolbar"><select id="europe-metric"><option value="UTCI">UTCI trend</option><option value="T2M">T2M trend</option><option value="NIGHT">Night trend</option></select><select id="europe-layer"><option value="cities">All urban centres</option><option value="strict">Strict disagreement profiles</option></select></div></div>
  <div class="explorer-grid">
    <div class="panel map-card"><div class="card-head"><strong id="europe-map-title">1,100 urban centres</strong><span class="state released">RELEASED</span></div><div id="europe-map" class="map europe-map"></div><div class="map-note"><span><i class="lc"></i>city</span><span><i class="ln"></i>NIGHT</span><span><i class="ld"></i>DAY</span><small>Basemap is geographic context only; scientific values come from frozen ORBIDENSE outputs.</small></div></div>
    <aside class="panel sidebar"><h3>FILTERS & CONTEXT</h3><label>Find city<input id="city-search" placeholder="e.g. Milan"></label><div id="search-result" class="search-result">1,100 cities in current view</div><dl><div><dt>Study period</dt><dd>1991-2025 (JJA)</dd></div><div><dt>Heat dimensions</dt><dd>UTCI · T2M · Night</dd></div><div><dt>Spatial unit</dt><dd>European urban centres</dd></div></dl><p>Rankings are conditional on metric, time and comparison context.</p><button class="secondary full" data-route="methods">How to interpret</button></aside>
  </div>
</section>

<section id="city" class="page">
  <div class="page-title city-title"><div><span class="eyebrow">CITY EXPLORER</span><h2 id="city-name">Select a city</h2><p id="city-meta">Frozen identity and metric evidence.</p></div><select id="city-select"></select></div>
  <div class="city-metrics">
    <article class="metric utci"><span>UTCI TREND</span><strong id="m-utci">—</strong><small id="s-utci">Current release</small></article>
    <article class="metric t2m"><span>T2M TREND</span><strong id="m-t2m">—</strong><small id="s-t2m">Current release</small></article>
    <article class="metric night"><span>NIGHT TREND</span><strong id="m-night">—</strong><small id="s-night">Current release</small></article>
    <article class="metric type"><span>TYPOLOGY</span><strong id="m-type">—</strong><small id="s-type">Descriptive profile</small></article>
  </div>
  <div class="city-grid">
    <div class="panel"><div class="card-head"><strong id="city-map-title">CITY IN EUROPE</strong><span class="state released">IDENTITY</span></div><div id="city-map" class="map city-map"></div></div>
    <aside class="panel city-facts"><h3>KEY CITY FACTS</h3><dl><div><dt>Country</dt><dd id="f-country">—</dd></div><div><dt>Region</dt><dd id="f-region">—</dd></div><div><dt>Latitude</dt><dd id="f-lat">—</dd></div><div><dt>Longitude</dt><dd id="f-lon">—</dd></div><div><dt>Study period</dt><dd>1991-2025 (JJA)</dd></div></dl><p>City metrics are shown only when present in the frozen metric-evidence table. Missing values are not estimated in the browser.</p></aside>
    <div class="panel"><div class="card-head"><strong>MULTI-METRIC PROFILE</strong><span class="state released">DATA-BOUND</span></div><div id="city-profile" class="profile"></div></div>
    <div class="panel"><div class="card-head"><strong>RANKING INTERPRETATION</strong><button class="link" data-route="rankings">Open full analysis →</button></div><p class="body-copy">Exact extreme-city membership is less stable than broader ordering. The interface therefore avoids presenting one rank as an intrinsic city property.</p></div>
  </div>
</section>

<section id="typologies" class="page">
  <div class="page-title"><div><span class="eyebrow">HEAT TYPOLOGIES</span><h2>Recurring multidimensional trajectories</h2><p>Empirical clusters are descriptive structures. Boundary cities are not treated as archetypes.</p></div></div>
  <div id="typology-summary" class="typology-summary"></div>
  <div class="two-col">
    <div class="panel"><div class="card-head"><strong>TYPOLOGY DISTRIBUTION</strong><span class="state released">PHASE 2</span></div><div id="typology-bars" class="bars"></div></div>
    <aside class="panel guidance"><h3>HOW TO READ THESE CLUSTERS</h3><p>Clusters summarize recurring joint trajectories across the thermal dimensions. They are not fixed physical categories.</p><dl><div><dt>Representative city</dt><dd>Near cluster centre</dd></div><div><dt>Boundary city</dt><dd>Ambiguous membership</dd></div><div><dt>Primary use</dt><dd>Descriptive comparison</dd></div></dl></aside>
  </div>
  <div class="context-links"><button class="secondary" data-figure="1">Study design figure</button><button class="secondary" data-figure="3">Regional context figure</button><span>Typology content above comes from the typology evidence table; publication figures provide context only.</span></div>
</section>

<section id="rankings" class="page">
  <div class="page-title"><div><span class="eyebrow">RANKINGS</span><h2>Stable direction does not mean stable membership.</h2><p>Alternative windows preserve much of the relative ordering, while exact top-city membership remains more sensitive.</p></div></div>
  <div class="two-col"><div class="panel"><div class="card-head"><strong>RANK STABILITY ACROSS WINDOWS</strong><span class="state released">FIGURE 7</span></div><div id="rank-chart" class="bars"></div></div><div class="panel"><div class="card-head"><strong>EXACT TOP-20 MEMBERSHIP</strong><span class="state released">FIGURE 7</span></div><div id="top20-chart" class="bars"></div></div></div>
  <div class="two-col lower"><div class="panel"><div class="card-head"><strong>ALTERNATIVE ADJUSTMENTS</strong></div><div id="adjustment-list" class="list"></div></div><div class="panel"><div class="card-head"><strong>INFLUENCE / GEOGRAPHIC PERTURBATION</strong></div><div id="perturb-list" class="list"></div></div></div>
  <div class="callout"><strong>Interpretation:</strong> rankings are useful summaries, but a city's exact position is not an intrinsic physical property.</div>
</section>

<section id="evidence" class="page">
  <div class="page-title"><div><span class="eyebrow">PHASE 3 EVIDENCE</span><h2>Stress-test the conclusions, not just the graphics.</h2><p>Metric sensitivity, context sensitivity, threshold choice and geographic association are explicit evidence layers.</p></div></div>
  <div class="evidence-grid">
    <article class="panel ev"><span>04</span><h3>Metric & context sensitivity</h3><strong>22.9% metric-sensitive</strong><strong>71.4% context-sensitive</strong><p>Weak association between dimensions (ρ ≈ 0.118).</p><button class="link" data-figure="4">Open publication figure →</button></article>
    <article class="panel ev"><span>05</span><h3>Threshold robustness</h3><p>Stricter thresholds reduce prevalence, while metric/context overlap remains partial.</p><button class="link" data-figure="5">Open publication figure →</button></article>
    <article class="panel ev"><span>06</span><h3>Geographic context</h3><strong>87 strict profiles</strong><strong>68 NIGHT · 19 DAY</strong><p>Ocean-coast distance remains associated after elevation adjustment. Observational, not causal.</p><button class="link" data-figure="6">Open publication figure →</button></article>
    <article class="panel ev"><span>07</span><h3>Multi-layer robustness</h3><p>Directional conclusions survive stress tests better than exact magnitude or membership.</p><button class="link" data-figure="7">Open publication figure →</button></article>
  </div>
  <div class="panel maturity-panel"><div class="card-head"><strong>EVIDENCE MATURITY</strong><small>Unlocked only when supported by the current release</small></div><div id="maturity" class="maturity"></div></div>
</section>

<section id="methods" class="page">
  <div class="page-title"><div><span class="eyebrow">METHODS & PROVENANCE</span><h2>Research pipeline first, interface second.</h2><p>The website exposes frozen results from the analytical workflow. It does not manufacture historical evidence in JavaScript.</p></div></div>
  <div class="methods-grid">
    <article class="panel method"><span>01</span><h3>Scope</h3><p>1,100 European urban centres · JJA · 1991-2025.</p></article>
    <article class="panel method"><span>02</span><h3>Thermal dimensions</h3><p>UTCI P95, T2M P95 and nighttime heat remain complementary.</p></article>
    <article class="panel method"><span>03</span><h3>Long-term change</h3><p>Trend estimation, uncertainty and multiple-testing control are generated upstream.</p></article>
    <article class="panel method"><span>04</span><h3>Rank/context sensitivity</h3><p>Alternative metrics, windows and comparison contexts test analytical dependence.</p></article>
    <article class="panel method"><span>05</span><h3>Typology</h3><p>Empirical trajectories are summarized without treating clusters as immutable physical classes.</p></article>
    <article class="panel method"><span>06</span><h3>Robustness</h3><p>Threshold, adjustment, climate, spatial and influence checks remain visible.</p></article>
  </div>
  <div class="panel guardrail"><span class="state pending">SCIENTIFIC BOUNDARY</span><h3>What the current release does not establish</h3><p>This is continental/city-scale reanalysis screening. It does not establish neighbourhood-scale exposure, mortality effects, adaptation effectiveness, or causal urbanisation mechanisms. Geographic associations are observational.</p></div>
</section>

<section id="data" class="page">
  <div class="page-title"><div><span class="eyebrow">DATA & REPRODUCIBILITY</span><h2>Frozen releases, traceable evidence.</h2><p>The data page exposes provenance and release state rather than serving as a decorative download screen.</p></div></div>
  <div class="data-grid">
    <article class="panel data-card"><span>JSON</span><h3>Website evidence package</h3><p>City identities, metric evidence, typologies, strict profiles and robustness summaries.</p><a class="primary inline" href="assets/data/site_data.json" download>Download JSON</a></article>
    <article class="panel data-card"><span>FIG</span><h3>Publication figures</h3><p>Seven frozen manuscript figures remain linked as publication evidence.</p><button class="secondary" data-figure="7">Open Figure 7</button></article>
    <article class="panel data-card"><span>QA</span><h3>Figure release audit</h3><p>57 PASS · 0 WARN · 0 FAIL.</p><div class="pass">PASS</div></article>
    <article class="panel data-card"><span>PROV</span><h3>Provenance</h3><p>Historical science is generated upstream; front-end values are read from release files.</p><button class="link" data-route="methods">Read methods →</button></article>
  </div>
  <div class="panel manifest"><div class="card-head"><strong>RELEASE MANIFEST</strong><small id="manifest-status">Loading…</small></div><div id="manifest-table"></div></div>
</section>

<section id="about" class="page">
  <div class="about"><span class="eyebrow">ABOUT ORBIDENSE</span><h2>An urban heat observatory built around evidence maturity.</h2><p>ORBIDENSE makes multidimensional European urban heat evidence explorable without pretending that one metric, one rank or one visualization is the complete description of a city.</p><div><span>Evidence first</span><span>Multi-dimensional</span><span>Transparent</span><span>Reproducible</span><span>Progressive disclosure</span></div></div>
</section>
</main>

<footer><div><strong>ORBIDENSE</strong><span>European Urban Heat Observatory</span></div><nav><button data-route="methods">Methods</button><button data-route="data">Data</button><button data-route="evidence">Evidence</button><button data-route="about">About</button></nav><span>Research release v1.0</span></footer>
</div>

<div id="modal" class="modal"><button id="modal-close">×</button><div class="modal-grid"><div class="modal-image"><img id="modal-img" alt=""></div><div class="modal-copy"><span class="eyebrow">PUBLICATION FIGURE</span><h2 id="modal-title">Figure</h2><p id="modal-text"></p></div></div></div>

<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script src="app.js"></script>
</body>
</html>'''

CSS = ''':root{--bg:#03101d;--deep:#020a13;--panel:#081b2e;--line:#173955;--line2:#225274;--text:#f4f8fb;--muted:#91adbf;--cyan:#2edbd3;--utci:#ff6552;--t2m:#ffad38;--night:#4da9ff;--green:#4bdc83;--yellow:#ffd05a}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 50% -15%,#0a2238 0%,var(--bg) 35%,var(--deep) 100%);color:var(--text);font-family:Inter,Segoe UI,Arial,sans-serif}button,select,input{font:inherit;color:inherit}.shell{min-height:100vh}
.topbar{height:74px;display:grid;grid-template-columns:270px minmax(620px,1fr) auto;gap:18px;align-items:center;padding:0 28px;background:rgba(2,10,19,.97);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:100}.brand{border:0;background:transparent;display:flex;gap:12px;align-items:center;text-align:left;cursor:pointer}.brand-mark{font-size:38px;color:var(--cyan)}.brand strong{display:block;letter-spacing:.16em;font-size:18px}.brand small{display:block;color:var(--muted);font-size:8px}.topnav{height:100%;display:flex;justify-content:center}.topnav button{border:0;background:transparent;padding:0 11px;font-size:10px;color:#b9c9d5;white-space:nowrap;position:relative;cursor:pointer}.topnav button.active:after{content:"";position:absolute;bottom:0;left:10px;right:10px;height:2px;background:var(--cyan)}.top-actions{display:flex;gap:8px;align-items:center}.release-pill{border:1px solid var(--line2);border-radius:999px;padding:7px 10px;font-size:9px;color:var(--muted)}.release-pill i{display:inline-block;width:6px;height:6px;background:var(--green);border-radius:50%;margin-right:5px}.icon-btn,.primary,.secondary,select,input{border:1px solid var(--line2);border-radius:5px;background:#061729}.icon-btn{width:35px;height:35px}.primary,.secondary{padding:10px 14px;font-size:11px;font-weight:700;cursor:pointer;text-decoration:none}.primary{background:var(--cyan);border-color:var(--cyan);color:#022126}.primary.inline{display:inline-block}.secondary{background:#061729}.secondary.full{width:100%}
main{max-width:1600px;margin:auto}.page{display:none;padding:28px}.page.active{display:block}.panel{background:linear-gradient(180deg,rgba(9,29,48,.98),rgba(5,19,33,.98));border:1px solid var(--line);border-radius:7px}.eyebrow{font-size:9px;color:var(--cyan);letter-spacing:.14em;font-weight:800}.page-title{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;margin:8px 0 22px}.page-title h2,.section-title h2,.about h2{font-size:36px;line-height:1.06;letter-spacing:-.035em;margin:8px 0 10px}.page-title p,.section-title p,.about p{color:#a7bfd0;line-height:1.55;margin:0;max-width:820px}
.hero{display:grid;grid-template-columns:42% 58%;min-height:430px;overflow:hidden}.hero-copy{padding:42px;display:flex;flex-direction:column;justify-content:center}.hero-copy h1{font-size:46px;line-height:1.02;letter-spacing:-.045em;margin:14px 0 18px}.hero-copy p{font-size:14px;line-height:1.65;color:#aac0d0}.buttons{display:flex;gap:10px;margin-top:20px}.metric-key{display:flex;gap:18px;margin-top:24px;color:var(--muted);font-size:9px}.metric-key i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:5px}.metric-key .u{background:var(--utci)}.metric-key .t{background:var(--t2m)}.metric-key .n{background:var(--night)}
.map{background:#041321}.hero-map{height:430px}.europe-map{height:620px}.city-map{height:430px}.leaflet-container{background:#041321}.leaflet-tile{filter:saturate(.45) brightness(.58) contrast(1.12)}.leaflet-control-attribution{font-size:8px!important}
.stats{display:grid;grid-template-columns:repeat(6,1fr);gap:9px;margin-top:10px}.stats article{padding:17px;background:#07182a;border:1px solid var(--line);border-radius:6px}.stats span{font-size:8px;color:#7490a6}.stats strong{display:block;font-size:21px;margin:12px 0 4px}.stats small{font-size:9px;color:var(--muted)}.section-title{display:flex;justify-content:space-between;align-items:flex-end;gap:22px;margin:40px 0 14px}.section-title p{font-size:10px;max-width:450px}.chain{display:grid;grid-template-columns:repeat(7,1fr);gap:8px}.chain button{min-height:125px;background:#07182a;border:1px solid var(--line);border-radius:6px;text-align:left;padding:14px;cursor:pointer}.chain span{font-size:8px;color:var(--utci);font-weight:800}.chain strong{display:block;margin:18px 0 7px;font-size:11px}.chain small{font-size:9px;color:var(--muted)}.overview-status{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:10px}.overview-status article{padding:18px}.overview-status h3{font-size:13px}.overview-status p{font-size:10px;color:var(--muted);line-height:1.5}.state{font-size:8px;font-weight:800}.state.released{color:var(--green)}.state.pending{color:var(--yellow)}.state.locked{color:#8294a4}
.toolbar{display:flex;gap:8px}.toolbar select,#city-select{padding:10px}.explorer-grid{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:10px}.map-card{overflow:hidden}.card-head{height:47px;display:flex;align-items:center;justify-content:space-between;padding:0 16px;border-bottom:1px solid var(--line);font-size:10px}.map-note{padding:10px 15px;display:flex;align-items:center;gap:15px;color:var(--muted);font-size:9px;border-top:1px solid var(--line)}.map-note small{margin-left:auto}.map-note i{display:inline-block;width:7px;height:7px;border-radius:50%;margin-right:4px}.lc{background:var(--cyan)}.ln{background:var(--night)}.ld{background:var(--t2m)}
.sidebar{padding:18px}.sidebar h3,.city-facts h3,.guidance h3{font-size:11px}.sidebar label{display:grid;gap:6px;margin:18px 0;color:var(--muted);font-size:9px}.sidebar input{padding:10px}.search-result{color:var(--cyan);font-size:9px;margin-bottom:15px}.sidebar dl div,.city-facts dl div,.guidance dl div{border-top:1px solid var(--line);padding:11px 0;display:flex;justify-content:space-between;gap:12px}.sidebar dt,.city-facts dt,.guidance dt{font-size:8px;color:var(--muted)}.sidebar dd,.city-facts dd,.guidance dd{margin:0;font-size:9px;text-align:right}.sidebar p,.city-facts p,.guidance p{font-size:9px;color:var(--muted);line-height:1.5}
.city-title{align-items:center}.city-metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:10px}.metric{padding:17px;min-height:110px;background:#081b2e;border:1px solid var(--line);border-radius:6px}.metric span{font-size:8px;color:var(--muted)}.metric strong{display:block;font-size:20px;margin:15px 0 5px}.metric small{font-size:9px;color:var(--muted)}.metric.utci{border-top:2px solid var(--utci)}.metric.t2m{border-top:2px solid var(--t2m)}.metric.night{border-top:2px solid var(--night)}.metric.type{border-top:2px solid var(--cyan)}.city-grid{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:10px}.city-facts{padding:16px}.body-copy{padding:18px;color:var(--muted);font-size:10px;line-height:1.6}.link{border:0;background:transparent;color:#9edff1;padding:0;cursor:pointer;font-size:10px}.profile{padding:18px}.profile-row{display:grid;grid-template-columns:55px 1fr 90px;gap:10px;align-items:center;margin:12px 0}.profile-row span,.profile-row em{font-size:9px;font-style:normal}.track{height:8px;background:#102a40;border-radius:999px;overflow:hidden}.fill{height:100%;border-radius:999px}
.typology-summary{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:10px}.type-card{padding:18px;background:#081b2e;border:1px solid var(--line);border-radius:6px}.type-card span{font-size:8px;color:var(--cyan)}.type-card strong{display:block;font-size:18px;margin:18px 0 5px}.type-card small{font-size:9px;color:var(--muted)}.two-col{display:grid;grid-template-columns:1fr 1fr;gap:10px}.bars{height:330px;padding:20px;display:flex;align-items:flex-end;gap:10px}.bar{height:100%;flex:1;display:flex;align-items:center;justify-content:flex-end;flex-direction:column;gap:7px}.bar i{width:62%;background:linear-gradient(180deg,var(--cyan),#226f91);border-radius:3px 3px 0 0}.bar strong{font-size:10px}.bar small{font-size:8px;color:var(--muted);text-align:center}.guidance{padding:18px}.context-links{display:flex;gap:9px;align-items:center;margin-top:10px}.context-links span{font-size:9px;color:var(--muted);margin-left:auto}.lower{margin-top:10px}.list{padding:10px 16px}.row{display:grid;grid-template-columns:1.3fr 1fr;gap:12px;padding:11px 0;border-bottom:1px solid var(--line)}.row span{font-size:9px;color:var(--muted)}.row strong{text-align:right;font-size:9px}.callout{margin-top:10px;padding:17px;background:#07182a;border-left:3px solid var(--cyan);font-size:10px;color:var(--muted)}
.evidence-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.ev{padding:19px;min-height:235px}.ev>span{font-size:8px;color:var(--utci);font-weight:800}.ev h3{font-size:16px;margin:22px 0 13px}.ev strong{display:block;margin:7px 0;font-size:11px}.ev p{font-size:9px;color:var(--muted);line-height:1.5}.maturity-panel{margin-top:10px}.maturity{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;padding:15px}.mcard{min-height:115px;padding:13px;border:1px solid var(--line);border-radius:5px}.mcard.locked{opacity:.58}.mcard span{font-size:8px;font-weight:800}.mcard.released span{color:var(--green)}.mcard.pending span{color:var(--yellow)}.mcard strong{display:block;font-size:10px;margin:13px 0 5px}.mcard small{font-size:8px;color:var(--muted)}
.methods-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}.method{padding:20px;min-height:175px}.method span{font-size:8px;color:var(--cyan)}.method h3{margin:26px 0 9px}.method p{font-size:9px;color:var(--muted);line-height:1.5}.guardrail{margin-top:10px;padding:20px;border-left:3px solid var(--yellow)}.guardrail p{font-size:10px;color:var(--muted);line-height:1.6}
.data-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.data-card{padding:20px;min-height:215px}.data-card>span{font-size:8px;color:var(--utci);font-weight:800}.data-card h3{margin:26px 0 10px}.data-card p{font-size:9px;color:var(--muted);line-height:1.5}.pass{font-size:20px;color:var(--green);margin-top:15px}.manifest{margin-top:10px}.manifest-row{display:grid;grid-template-columns:90px 110px 1fr 90px;gap:12px;padding:10px 16px;border-bottom:1px solid var(--line);font-size:9px}.manifest-row span{color:var(--muted)}.manifest-row .file{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.about{max-width:950px;margin:auto;padding:90px 20px}.about h2{font-size:50px}.about p{font-size:14px;line-height:1.7}.about>div{display:flex;gap:9px;flex-wrap:wrap;margin-top:28px}.about>div span{padding:9px 13px;border:1px solid var(--line2);border-radius:999px;color:#afc4d3;font-size:9px}
footer{max-width:1600px;margin:30px auto 0;padding:24px 28px;border-top:1px solid var(--line);display:flex;align-items:center;justify-content:space-between;color:var(--muted);font-size:9px}footer div,footer nav{display:flex;gap:14px}footer nav button{border:0;background:transparent;color:var(--muted);cursor:pointer}
.modal{position:fixed;inset:0;z-index:300;background:rgba(0,5,11,.95);display:none;padding:55px;overflow:auto}.modal.open{display:block}.modal>button{position:fixed;top:18px;right:22px;width:42px;height:42px;border:1px solid var(--line2);background:#07182a;border-radius:5px;font-size:24px}.modal-grid{max-width:1450px;margin:auto;display:grid;grid-template-columns:1.7fr .5fr;gap:28px}.modal-image{background:white}.modal-image img{width:100%;display:block}.modal-copy{padding:22px}.modal-copy p{color:var(--muted);line-height:1.5}
body.contrast{--panel:#09233c;--line:#2c5e80;--muted:#bfd3e0}
@media(max-width:1280px){.topbar{grid-template-columns:230px 1fr auto}.release-pill{display:none}.topnav button{padding:0 7px}.stats{grid-template-columns:repeat(3,1fr)}.chain{grid-template-columns:repeat(4,1fr)}}
@media(max-width:980px){.topnav{display:none}.topbar{grid-template-columns:1fr auto}.hero{grid-template-columns:1fr}.explorer-grid,.city-grid,.two-col{grid-template-columns:1fr}.city-metrics,.evidence-grid,.data-grid,.methods-grid{grid-template-columns:1fr 1fr}.maturity{grid-template-columns:1fr 1fr}}
@media(max-width:680px){.page{padding:15px}.hero-copy h1{font-size:35px}.page-title,.section-title{flex-direction:column;align-items:flex-start}.stats,.chain,.overview-status,.city-metrics,.evidence-grid,.data-grid,.methods-grid,.typology-summary{grid-template-columns:1fr}.maturity{grid-template-columns:1fr}.toolbar{display:grid;width:100%}.toolbar select,#city-select{width:100%}.modal{padding:55px 14px}.modal-grid{grid-template-columns:1fr}.context-links{flex-direction:column;align-items:flex-start}.context-links span{margin-left:0}.manifest-row{grid-template-columns:70px 1fr}}
'''
(SITE / "index.html").write_text(HTML, encoding="utf-8")
(SITE / "styles.css").write_text(CSS, encoding="utf-8")

JS = '''let D=null,maps={},cities=[];
const FIG={1:["Study design","Scope, coverage and analytical framework."],2:["Long-term trends","Spatially widespread warming with heterogeneous magnitude."],3:["Regional heterogeneity","Regional ordering differs across thermal dimensions."],4:["Metric and context sensitivity","Metric and context sensitivity capture distinct ranking instabilities."],5:["Threshold robustness","Prevalence changes with threshold while overlap remains partial."],6:["Geographic context","Strict profiles occupy different geographic contexts. Association is observational."],7:["Multi-layer robustness","Direction is more stable than exact membership or effect magnitude."]};

async function init(){
 D=await fetch("assets/data/site_data.json").then(r=>r.json());
 cities=(D.cities||[]).slice().sort((a,b)=>a.city_name.localeCompare(b.city_name));
 routes();setupModal();setupControls();setupEvidence();setupTypologies();setupRobustness();setupManifest();
 initMap("overview-map","overview");initMap("europe-map","europe");initMap("city-map","city");initialCity();
}
function routes(){document.querySelectorAll("[data-route]").forEach(x=>x.onclick=()=>route(x.dataset.route));route(location.hash.replace("#","")||"overview",false)}
function route(id,h=true){if(!document.getElementById(id))id="overview";document.querySelectorAll(".page").forEach(p=>p.classList.toggle("active",p.id===id));document.querySelectorAll(".topnav button").forEach(b=>b.classList.toggle("active",b.dataset.route===id));if(h)history.replaceState(null,"","#"+id);window.scrollTo({top:0,behavior:"smooth"});setTimeout(()=>Object.values(maps).forEach(m=>m&&m.invalidateSize&&m.invalidateSize()),80)}
function setupModal(){document.querySelectorAll("[data-figure]").forEach(x=>x.onclick=()=>openFig(+x.dataset.figure));document.getElementById("modal-close").onclick=()=>document.getElementById("modal").classList.remove("open");document.getElementById("modal").onclick=e=>{if(e.target.id==="modal")e.currentTarget.classList.remove("open")}}
function openFig(n){let x=FIG[n]||["Figure "+n,"Frozen publication evidence."];document.getElementById("modal-img").src=`assets/figures/figure-${n}.png`;document.getElementById("modal-title").textContent=`Figure ${n} - ${x[0]}`;document.getElementById("modal-text").textContent=x[1];document.getElementById("modal").classList.add("open")}
function setupControls(){document.getElementById("contrast").onclick=()=>document.body.classList.toggle("contrast");document.getElementById("download").onclick=()=>{let a=document.createElement("a");a.href="assets/data/site_data.json";a.download="orbidense_site_data.json";a.click()};
 let s=document.getElementById("city-select");s.innerHTML=cities.map((c,i)=>`<option value="${i}">${esc(c.city_name)}${c.country?`, ${esc(c.country)}`:""}</option>`).join("");s.onchange=()=>setCity(cities[+s.value]);
 document.getElementById("europe-layer").onchange=drawEurope;document.getElementById("europe-metric").onchange=drawEurope;
 document.getElementById("city-search").oninput=e=>{let q=e.target.value.trim().toLowerCase(),h=cities.filter(c=>!q||c.city_name.toLowerCase().includes(q));document.getElementById("search-result").textContent=q?`${h.length} matching ${h.length===1?"city":"cities"}`:`${cities.length.toLocaleString()} cities in current view`;if(h.length===1&&maps.europe&&h[0].latitude!=null&&h[0].longitude!=null)maps.europe.setView([h[0].latitude,h[0].longitude],7)};
}
function initialCity(){let i=cities.findIndex(c=>["milan","milano"].includes(c.city_name.toLowerCase()));i=i<0?0:i;document.getElementById("city-select").value=String(i);if(cities[i])setCity(cities[i])}
function trend(v){if(v==null)return"Not exposed";v=Number(v);return`${v>=0?"+":""}${v.toFixed(2)} °C/decade`}
function setCity(c){document.getElementById("city-name").textContent=`${c.city_name}${c.country?`, ${c.country}`:""}`;document.getElementById("city-meta").textContent=c.region||"European urban centre";document.getElementById("city-map-title").textContent=`${c.city_name.toUpperCase()} · EUROPEAN CONTEXT`;document.getElementById("f-country").textContent=c.country||"—";document.getElementById("f-region").textContent=c.region||"—";document.getElementById("f-lat").textContent=c.latitude==null?"—":Number(c.latitude).toFixed(3)+"°";document.getElementById("f-lon").textContent=c.longitude==null?"—":Number(c.longitude).toFixed(3)+"°";
 let m=D.city_metrics?.[String(c.city_id)]||{};[["UTCI","utci"],["T2M","t2m"],["NIGHT","night"]].forEach(([k,id])=>{let x=m[k];document.getElementById("m-"+id).textContent=x?trend(x.trend_per_decade):"Not exposed";document.getElementById("s-"+id).textContent=x?(x.hac_fdr_significant===true?"HAC-FDR significant":x.hac_fdr_significant===false?"Not HAC-FDR significant":"Frozen metric evidence"):"Not available in current table"});
 let t=D.city_typologies?.[String(c.city_id)];document.getElementById("m-type").textContent=t?`Cluster ${t.cluster}`:"Not exposed";document.getElementById("s-type").textContent=t&&t.confidence!=null?`Confidence ${Number(t.confidence).toFixed(2)}`:"Descriptive profile";profile(m);focusCity(c)}
function profile(m){let el=document.getElementById("city-profile"),vals=["UTCI","T2M","NIGHT"].map(k=>m[k]?.trend_per_decade).filter(v=>v!=null).map(Number);if(!vals.length){el.innerHTML='<p class="body-copy">The current metric-evidence schema does not expose compatible city trend values. No browser-side estimate is substituted.</p>';return}let mx=Math.max(...vals.map(Math.abs),.01),colors={UTCI:"var(--utci)",T2M:"var(--t2m)",NIGHT:"var(--night)"};el.innerHTML=["UTCI","T2M","NIGHT"].map(k=>{let v=m[k]?.trend_per_decade,p=v==null?0:Math.abs(Number(v))/mx*100;return`<div class="profile-row"><span>${k}</span><div class="track"><div class="fill" style="width:${p}%;background:${colors[k]}"></div></div><em>${v==null?"—":trend(v)}</em></div>`}).join("")}
function initMap(id,key){let el=document.getElementById(id);if(!el)return;if(window.L){let m=L.map(el,{zoomControl:true}).setView([50,15],4);L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",{maxZoom:18,attribution:"© OpenStreetMap contributors"}).addTo(m);maps[key]=m;if(key==="overview")drawPoints(m,cities,false,700);if(key==="europe")drawEurope()}else fallback(el,key)}
function drawPoints(m,rows,clear=true,limit=null,metric=null){if(clear&&m._data)m.removeLayer(m._data);let g=L.layerGroup(),arr=rows.filter(c=>c.latitude!=null&&c.longitude!=null);if(limit&&arr.length>limit){let step=Math.ceil(arr.length/limit);arr=arr.filter((_,i)=>i%step===0)}arr.forEach(c=>{let color="#2edbd3";let reg=String(c.regime||"").toUpperCase();if(reg.includes("NIGHT"))color="#4da9ff";else if(reg.includes("DAY"))color="#ffad38";else if(metric&&c.city_id!=null){let v=D.city_metrics?.[String(c.city_id)]?.[metric]?.trend_per_decade;if(v!=null){v=Number(v);color=v<0?"#4da9ff":v<.35?"#ffd07a":v<.7?"#ff9a45":"#ff6552"}}L.circleMarker([c.latitude,c.longitude],{radius:3,weight:.6,color:"#041321",fillColor:color,fillOpacity:.88}).bindTooltip(`${esc(c.city_name)}${c.country?`, ${esc(c.country)}`:""}`).addTo(g)});g.addTo(m);m._data=g}
function drawEurope(){if(!maps.europe)return;let layer=document.getElementById("europe-layer").value,metric=document.getElementById("europe-metric").value;if(layer==="strict"){let r=(D.strict_profiles||[]).map(x=>({city_name:x.city_name,country:x.country,latitude:x.scope_latitude,longitude:x.scope_longitude,regime:x.regime}));drawPoints(maps.europe,r,true);document.getElementById("europe-map-title").textContent=`${r.length} strict disagreement profiles`}else{drawPoints(maps.europe,cities,true,null,metric);document.getElementById("europe-map-title").textContent=`${cities.length.toLocaleString()} urban centres · ${metric}`}maps.europe.setView([50,15],4)}
function focusCity(c){if(!maps.city||c.latitude==null||c.longitude==null)return;maps.city.setView([c.latitude,c.longitude],7);if(maps.city._selected)maps.city.removeLayer(maps.city._selected);maps.city._selected=L.circleMarker([c.latitude,c.longitude],{radius:8,weight:3,color:"#fff",fillColor:"#ff6552",fillOpacity:1}).bindTooltip(esc(c.city_name)).addTo(maps.city)}
function fallback(el,key){el.innerHTML='<div style="height:100%;position:relative;background:#041321"></div>';maps[key]=null}
function setupTypologies(){let s=D.typology_summary||[],cards=document.getElementById("typology-summary"),bars=document.getElementById("typology-bars");if(!s.length){cards.innerHTML='<article class="type-card"><span>TYPOLOGY</span><strong>Not resolved</strong><small>The site will not invent cluster counts.</small></article>';bars.innerHTML='<p class="body-copy">No compatible typology summary was derived from the current schema.</p>';return}cards.innerHTML=s.slice(0,5).map(x=>`<article class="type-card"><span>CLUSTER ${esc(x.cluster)}</span><strong>${x.n.toLocaleString()}</strong><small>${Number(x.share_percent).toFixed(1)}% of cities</small></article>`).join("");let mx=Math.max(...s.map(x=>x.n),1);bars.innerHTML=s.map(x=>`<div class="bar"><strong>${x.n}</strong><i style="height:${x.n/mx*100}%"></i><small>Cluster ${esc(x.cluster)}<br>${Number(x.share_percent).toFixed(1)}%</small></div>`).join("")}
function setupRobustness(){makeBars("rank-chart",D.robustness?.rank_windows||[],["spearman_rho","rank_rho"],1,v=>Number(v).toFixed(2));makeBars("top20-chart",D.robustness?.top20||[],["overlap_percent","top20_overlap"],100,v=>Number(v).toFixed(0)+"%");makeList("adjustment-list",D.robustness?.adjustments||[]);makeList("perturb-list",D.robustness?.perturbations||[])}
function first(r,keys){for(let k of keys)if(r[k]!=null)return r[k];return null}
function makeBars(id,rows,keys,max,fmt){let el=document.getElementById(id);if(!rows.length){el.innerHTML='<p class="body-copy">Frozen source table unavailable.</p>';return}el.innerHTML=rows.map(r=>{let v=Number(first(r,keys)||0),p=Math.max(0,Math.min(100,v/max*100)),lab=[r.dimension,r.comparison_window||r.window].filter(Boolean).join(" ");return`<div class="bar"><strong>${fmt(v)}</strong><i style="height:${p}%"></i><small>${esc(lab)}</small></div>`}).join("")}
function makeList(id,rows){let el=document.getElementById(id);if(!rows.length){el.innerHTML='<p class="body-copy">Frozen source table unavailable.</p>';return}el.innerHTML=rows.map(r=>{let label=r.model||r.adjustment||r.analysis||r.scenario||r.perturbation||Object.values(r).find(v=>typeof v==="string")||"Analysis",nums=Object.entries(r).filter(([k,v])=>typeof v==="number"&&/or|odds|estimate|lower|upper|range/i.test(k)).slice(0,3).map(([k,v])=>`${k}: ${Number(v).toFixed(2)}`).join(" · ")||"See frozen source";return`<div class="row"><span>${esc(label)}</span><strong>${esc(nums)}</strong></div>`}).join("")}
function setupEvidence(){document.getElementById("maturity").innerHTML=(D.evidence_states||[]).map(x=>`<article class="mcard ${esc(x.state)}"><span>${esc(x.state).toUpperCase()}</span><strong>${esc(x.label)}</strong><small>${esc(x.note)}</small></article>`).join("")}
function setupManifest(){let rows=D.manifest||[],el=document.getElementById("manifest-table"),s=document.getElementById("manifest-status");if(!rows.length){s.textContent="Manifest not found in frozen folder";el.innerHTML='<p class="body-copy">Website evidence remains available; manuscript manifest was not found by this build.</p>';return}s.textContent=`${rows.length} frozen artifacts`;el.innerHTML=rows.slice(0,20).map(r=>`<div class="manifest-row"><strong>${esc(r.figure||"GLOBAL")}</strong><span>${esc(r.role||"")}</span><span class="file">${esc(r.filename||"")}</span><span>${r.bytes==null?"—":Number(r.bytes).toLocaleString()+" B"}</span></div>`).join("")}
function esc(x){return String(x??"").replace(/[&<>"']/g,m=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[m]))}
init().catch(e=>{console.error(e);document.body.insertAdjacentHTML("beforeend",`<div style="position:fixed;bottom:12px;right:12px;background:#5a1818;color:white;padding:12px;z-index:999">ORBIDENSE load error: ${esc(e.message)}</div>`)});
'''
(SITE / "app.js").write_text(JS, encoding="utf-8")

QA = r"""from pathlib import Path
import json
import sys

R = Path(__file__).resolve().parent
errors = []
passes = []

def ok(condition, message):
    (passes if condition else errors).append(message)
    print(("PASS  " if condition else "FAIL  ") + message)

index = R / "index.html"
css = R / "styles.css"
js = R / "app.js"
data = R / "assets" / "data" / "site_data.json"

for p in [index, css, js, data]:
    ok(
        p.exists() and p.stat().st_size > 100,
        f"{p.relative_to(R)} exists and is non-empty"
    )

D = json.loads(
    data.read_text(
        encoding="utf-8"
    )
)

facts = D.get(
    "facts",
    {}
)

for k, v in {
    "urban_centres": 1100,
    "summer_seasons": 35,
    "thermal_dimensions": 3,
    "city_years": 38500,
    "strict_profiles": 87,
    "strict_night": 68,
    "strict_day": 19,
}.items():
    ok(
        facts.get(k) == v,
        f"{k} = {v}"
    )

cities = D.get(
    "cities",
    []
)

metrics = D.get(
    "city_metrics",
    {}
)

strict_profiles = D.get(
    "strict_profiles",
    []
)

typologies = D.get(
    "typology_summary",
    []
)

ok(
    len(cities) == 1100,
    "1,100 cities bound"
)

ok(
    len(metrics) == 1100,
    "1,100 cities have metric evidence"
)

ok(
    len(strict_profiles) == 87,
    "87 strict profiles bound"
)

ok(
    len(typologies) == 5,
    "5 typology clusters resolved"
)

metric_dimensions = {
    key
    for city in metrics.values()
    for key in city.keys()
}

ok(
    metric_dimensions == {"UTCI", "T2M", "NIGHT"},
    "UTCI, T2M and NIGHT metric dimensions present"
)

# End-to-end Milan source validation.
milan = next(
    (
        c for c in cities
        if str(c.get("city_name", "")).lower() == "milan"
    ),
    None
)

ok(
    milan is not None,
    "Milan city identity present"
)

if milan is not None:

    milan_metrics = metrics.get(
        str(milan.get("city_id")),
        {}
    )

    expected_milan = {
        "UTCI": {
            "trend": 0.377710,
            "q": 0.075849,
            "sig": False,
            "rank_1991": 29.0,
            "rank_2025": 54.0,
            "rank_change": 25.0,
        },
        "T2M": {
            "trend": 0.504730,
            "q": 0.027822,
            "sig": True,
            "rank_1991": 63.0,
            "rank_2025": 125.0,
            "rank_change": 62.0,
        },
        "NIGHT": {
            "trend": 0.477127,
            "q": 0.010496,
            "sig": True,
            "rank_1991": 70.0,
            "rank_2025": 118.0,
            "rank_change": 48.0,
        },
    }

    for dim, expected in expected_milan.items():

        observed = milan_metrics.get(
            dim,
            {}
        )

        ok(
            abs(
                float(
                    observed.get(
                        "trend_per_decade",
                        999
                    )
                )
                -
                expected["trend"]
            ) < 1e-5,
            f"Milan {dim} trend matches frozen Phase-2 source"
        )

        ok(
            abs(
                float(
                    observed.get(
                        "hac_q_value",
                        999
                    )
                )
                -
                expected["q"]
            ) < 1e-5,
            f"Milan {dim} HAC q-value matches frozen source"
        )

        ok(
            observed.get(
                "hac_fdr_significant"
            )
            ==
            expected["sig"],
            f"Milan {dim} HAC-FDR status matches frozen source"
        )

        ok(
            float(
                observed.get(
                    "rank_1991",
                    -999
                )
            )
            ==
            expected["rank_1991"],
            f"Milan {dim} 1991 rank matches frozen source"
        )

        ok(
            float(
                observed.get(
                    "rank_2025",
                    -999
                )
            )
            ==
            expected["rank_2025"],
            f"Milan {dim} 2025 rank matches frozen source"
        )

        ok(
            float(
                observed.get(
                    "endpoint_rank_change",
                    -999
                )
            )
            ==
            expected["rank_change"],
            f"Milan {dim} rank change matches frozen source"
        )

for n in range(1, 8):

    ok(
        (
            R
            / "assets"
            / "figures"
            / f"figure-{n}.png"
        ).exists(),
        f"Figure {n} present"
    )

H = index.read_text(
    encoding="utf-8"
)

J = js.read_text(
    encoding="utf-8"
)

C = css.read_text(
    encoding="utf-8"
)

sections = [
    "overview",
    "europe",
    "city",
    "typologies",
    "rankings",
    "evidence",
    "methods",
    "data",
    "about",
]

for s in sections:

    ok(
        f'id="{s}"' in H,
        f"Section {s}"
    )

    ok(
        f'data-route="{s}"' in H,
        f"Route {s}"
    )

ok(
    "assets/data/site_data.json" in J
    and
    "fetch(" in J,
    "Front-end data binding"
)

ok(
    "L.map(" in J
    and
    "tile.openstreetmap.org" in J,
    "Geographic map layer"
)

ok(
    "city_metrics" in J,
    "City metric binding"
)

ok(
    "typology_summary" in J,
    "Typology binding"
)

ok(
    "manifest" in J,
    "Manifest binding"
)

ok(
    "@media" in C,
    "Responsive CSS"
)

for phrase in [
    "observational",
    "does not establish",
    "continental/city-scale",
]:

    ok(
        phrase in H.lower(),
        f"Scientific guardrail: {phrase}"
    )

for k, n in {
    "rank_windows": 6,
    "top20": 6,
    "adjustments": 3,
    "perturbations": 3,
}.items():

    ok(
        len(
            D.get(
                "robustness",
                {}
            ).get(
                k,
                []
            )
        )
        >=
        n,
        f"Robustness {k}"
    )

states = {
    str(
        x.get(
            "state",
            ""
        )
    ).lower()
    for x in D.get(
        "evidence_states",
        []
    )
}

for state in [
    "released",
    "pending",
    "locked",
]:

    ok(
        state in states,
        f"Evidence state {state}"
    )

for bad in [
    "publication-safe",
    "headline-safe",
    "illustrative only",
    "temporary debug",
]:

    ok(
        bad not in (H + J).lower(),
        f"Internal phrase absent: {bad}"
    )

print()
print("=" * 92)
print("ORBIDENSE STEP 78 — FINAL-CANDIDATE WEBSITE QA")
print("=" * 92)
print("PASS:", len(passes))
print("ERRORS:", len(errors))

if errors:
    print()
    print("FINAL WEBSITE QA: FAIL")
    sys.exit(1)

print()
print("FINAL WEBSITE QA: PASS")
"""

(SITE / "qa_site.py").write_text(QA, encoding="utf-8")

README = '''ORBIDENSE FINAL-CANDIDATE WEBSITE

From project root:
python -m py_compile "scripts\\phase3\\78_build_orbidense_final_candidate.py"
python "scripts\\phase3\\78_build_orbidense_final_candidate.py"

Then:
cd "work\\phase3_europe_release2\\website_final_candidate"
python -m py_compile "qa_site.py"
python "qa_site.py"
python -m http.server 8080 --bind 127.0.0.1

Open:
http://127.0.0.1:8080

Keep website_prototype and website_prototype_v2 as design checkpoints until this version is reviewed.
'''
(SITE / "README.txt").write_text(README, encoding="utf-8")

required_site_files = [
    SITE / "index.html",
    SITE / "styles.css",
    SITE / "app.js",
    DATADIR / "site_data.json",
    SITE / "qa_site.py",
]

missing_site_files = [
    str(p)
    for p in required_site_files
    if not p.exists() or p.stat().st_size == 0
]

if missing_site_files:
    raise RuntimeError(
        "Website build incomplete. Missing/empty files: "
        + " | ".join(missing_site_files)
    )

print("="*104)
print("STEP 78 COMPLETE - ORBIDENSE FINAL-CANDIDATE WEBSITE")
print("="*104)
print("SITE:", SITE)
print("CITIES:", len(cities))
print("CITY METRIC RECORDS:", len(city_metrics), "(expected 1100)")
print("TYPOLOGY CLUSTERS:", len(typology_summary))
print("STRICT PROFILES:", len(records(f6)))
print("FIGURES:", sum(figure_available.values()), "/7")
print("MANIFEST ROWS:", len(manifest_rows))
print("="*104)
