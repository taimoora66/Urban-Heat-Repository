from pathlib import Path
import json

import pandas as pd
import geopandas as gpd
import plotly.graph_objects as go


# =========================================================
# INPUTS
# =========================================================

SUMMARY_FILE = Path(
    r"work\processed\europe\cities"
    r"\europe_city_utci_summary_2024_jja.parquet"
)

CITIES_FILE = Path(
    r"work\processed\world"
    r"\ghsl_europe_urban_centres.gpkg"
)

OUTPUT_DIR = Path(
    r"work\outputs\europe"
)

OUTPUT_HTML = OUTPUT_DIR / (
    "europe_heat_observatory_2024_jja.html"
)

OUTPUT_JSON = OUTPUT_DIR / (
    "europe_heat_observatory_2024_jja.json"
)


# =========================================================
# SETTINGS
# =========================================================

DEFAULT_METRIC = "utci_p95_c"

METRICS = {
    "utci_p95_c": {
        "label": "UTCI P95",
        "unit": "°C",
    },
    "utci_mean_c": {
        "label": "Mean UTCI",
        "unit": "°C",
    },
    "utci_max_c": {
        "label": "Maximum UTCI",
        "unit": "°C",
    },
    "hours_ge_32": {
        "label": "Hours ≥32°C",
        "unit": "hours",
    },
    "hours_ge_38": {
        "label": "Hours ≥38°C",
        "unit": "hours",
    },
}


# =========================================================
# LOAD DATA
# =========================================================

def load_data():

    print("READING EUROPE CITY SUMMARY...")

    summary = pd.read_parquet(
        SUMMARY_FILE
    )

    print(
        "SUMMARY CITIES:",
        len(summary)
    )

    cities = gpd.read_file(
        CITIES_FILE
    )

    print(
        "GHSL CITIES:",
        len(cities)
    )

    summary["city_id"] = (
        summary["city_id"]
        .astype(str)
    )

    cities["city_id"] = (
        cities["city_id"]
        .astype(str)
    )

    # -----------------------------------------------------
    # Representative point for each urban centre
    # -----------------------------------------------------

    cities_projected = cities.to_crs(
        "EPSG:3035"
    )

    points_projected = (
        cities_projected
        .geometry
        .representative_point()
    )

    points = gpd.GeoSeries(
        points_projected,
        crs="EPSG:3035"
    ).to_crs(
        "EPSG:4326"
    )

    city_locations = pd.DataFrame(
        {
            "city_id":
                cities["city_id"].values,

            "latitude":
                points.y.values,

            "longitude":
                points.x.values,
        }
    )

    data = summary.merge(
        city_locations,
        on="city_id",
        how="left",
        validate="one_to_one",
    )

    if data[
        [
            "latitude",
            "longitude"
        ]
    ].isna().any().any():

        raise RuntimeError(
            "Missing city coordinates."
        )

    return data


# =========================================================
# EXPORT WEBSITE JSON
# =========================================================

def export_json(data):

    fields = [
        "city_id",
        "city_name",
        "country",
        "population_2025",
        "latitude",
        "longitude",
        "utci_mean_c",
        "utci_median_c",
        "utci_p90_c",
        "utci_p95_c",
        "utci_p99_c",
        "utci_max_c",
        "hours_ge_26",
        "hours_ge_32",
        "hours_ge_38",
        "hours_ge_46",
        "era5_cells_used",
        "domain_coverage_fraction",
        "rank_p95",
        "rank_mean",
    ]

    records = (
        data[fields]
        .sort_values(
            "rank_p95"
        )
        .to_dict(
            orient="records"
        )
    )

    payload = {
        "metadata": {
            "project":
                "ORBIDENSE European Heat Observatory",

            "release":
                "Europe JJA 2024 v0.1",

            "period":
                "2024-06-01/2024-08-31",

            "metric":
                "Universal Thermal Climate Index",

            "climate_source":
                "ERA5-HEAT",

            "urban_source":
                "GHSL UCDB R2024A",

            "native_resolution":
                "0.25 degree",

            "aggregation":
                "Area-weighted GHSL urban-centre / ERA5-cell overlap",

            "city_count":
                int(len(data)),

            "evidence_status":
                "Reanalysis screening",

            "interpretation":
                "City-scale screening; not neighbourhood-scale",
        },

        "cities":
            records,
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
        )


# =========================================================
# BUILD MAP
# =========================================================

def build_map(data):

    metric = DEFAULT_METRIC

    metric_label = (
        METRICS[metric]["label"]
    )

    metric_unit = (
        METRICS[metric]["unit"]
    )

    # -----------------------------------------------------
    # Size scaling
    # -----------------------------------------------------

    population = (
        data["population_2025"]
        .fillna(1)
        .clip(lower=1)
    )

    marker_size = (
        5
        + 10
        * (
            population
            / population.max()
        ) ** 0.35
    )

    # -----------------------------------------------------
    # Hover text
    # -----------------------------------------------------

    customdata = data[
        [
            "city_name",
            "country",
            "rank_p95",
            "population_2025",
            "utci_mean_c",
            "utci_p95_c",
            "utci_max_c",
            "hours_ge_32",
            "hours_ge_38",
            "era5_cells_used",
            "domain_coverage_fraction",
        ]
    ].values

    fig = go.Figure()

    fig.add_trace(
        go.Scattermap(
            lat=data["latitude"],
            lon=data["longitude"],

            mode="markers",

            customdata=customdata,

            marker={
                "size":
                    marker_size,

                "color":
                    data[metric],

                "colorscale":
                    "Turbo",

                "showscale":
                    True,

                "opacity":
                    0.78,

                "colorbar": {
                    "title":
                        f"{metric_label}<br>{metric_unit}",

                    "thickness":
                        14,

                    "len":
                        0.60,

                    "x":
                        0.73,
                },
            },

            hovertemplate=(
                "<b>%{customdata[0]}</b>"
                "<br>%{customdata[1]}"
                "<br>"
                "<br><b>European P95 rank:</b> "
                "%{customdata[2]}"
                "<br><b>Population:</b> "
                "%{customdata[3]:,.0f}"
                "<br>"
                "<br><b>Mean UTCI:</b> "
                "%{customdata[4]:.1f} °C"
                "<br><b>P95 UTCI:</b> "
                "%{customdata[5]:.1f} °C"
                "<br><b>Maximum UTCI:</b> "
                "%{customdata[6]:.1f} °C"
                "<br><b>Hours ≥32°C:</b> "
                "%{customdata[7]:,.0f}"
                "<br><b>Hours ≥38°C:</b> "
                "%{customdata[8]:,.0f}"
                "<br><b>ERA5 cells:</b> "
                "%{customdata[9]}"
                "<br><b>Spatial coverage:</b> "
                "%{customdata[10]:.3f}"
                "<extra></extra>"
            ),
        )
    )

    # -----------------------------------------------------
    # Map settings
    # -----------------------------------------------------

    fig.update_layout(

        map={
            "style":
                "carto-darkmatter",

            "center": {
                "lat":
                    49,

                "lon":
                    14,
            },

            "zoom":
                2.8,
        },

        paper_bgcolor=
            "#07111f",

        plot_bgcolor=
            "#07111f",

        margin={
            "l": 0,
            "r": 0,
            "t": 0,
            "b": 0,
        },

        height=
            760,

        font={
            "family":
                "Arial, sans-serif",

            "color":
                "#dbe7f5",
        },

        showlegend=
            False,
    )

    return fig


# =========================================================
# HTML PAGE
# =========================================================

def build_html(data, fig):

    top = (
        data
        .sort_values(
            "utci_p95_c",
            ascending=False
        )
        .head(10)
    )

    hottest_city = top.iloc[0]

    europe_mean = (
        data["utci_p95_c"]
        .mean()
    )

    cities_ge_38 = int(
        (
            data["hours_ge_38"]
            > 0
        ).sum()
    )

    # -----------------------------------------------------
    # Ranking rows
    # -----------------------------------------------------

    ranking_html = ""

    for _, row in top.iterrows():

        ranking_html += f"""
        <div class="rank-row">

            <div class="rank-number">
                {int(row['rank_p95'])}
            </div>

            <div class="rank-city">

                <div class="rank-name">
                    {row['city_name']}
                </div>

                <div class="rank-country">
                    {row['country']}
                </div>

            </div>

            <div class="rank-value">
                {row['utci_p95_c']:.1f}°C
            </div>

        </div>
        """


    plot_html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        config={
            "displayModeBar":
                False,

            "responsive":
                True,
        }
    )


    html = f"""
<!DOCTYPE html>

<html>

<head>

<meta charset="utf-8">

<meta name="viewport"
      content="width=device-width, initial-scale=1">

<title>
ORBIDENSE European Heat Observatory
</title>


<style>

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    background: #050b14;
    color: #dce7f4;
    font-family:
        Inter,
        Arial,
        Helvetica,
        sans-serif;
}}

.header {{
    height: 76px;

    display: flex;
    align-items: center;
    justify-content: space-between;

    padding:
        0 28px;

    border-bottom:
        1px solid #172639;

    background:
        #07111f;
}}

.brand {{
    display: flex;
    align-items: center;
    gap: 18px;
}}

.brand-title {{
    font-size: 18px;
    letter-spacing: 2px;
    font-weight: 700;
}}

.brand-subtitle {{
    color: #6f89a6;
    font-size: 12px;
}}

.status {{
    padding:
        7px 12px;

    border:
        1px solid #36506b;

    border-radius:
        999px;

    color:
        #a9c3df;

    font-size:
        11px;

    letter-spacing:
        0.8px;
}}

.layout {{
    display: grid;

    grid-template-columns:
        250px
        minmax(500px, 1fr)
        300px;

    min-height:
        calc(100vh - 76px);
}}

.panel {{
    background:
        #07111f;

    border-right:
        1px solid #172639;

    padding:
        22px;
}}

.right-panel {{
    border-right:
        none;

    border-left:
        1px solid #172639;
}}

.section-title {{
    color:
        #7690ad;

    font-size:
        10px;

    font-weight:
        700;

    letter-spacing:
        1.4px;

    margin-bottom:
        14px;

    text-transform:
        uppercase;
}}

.metric {{
    border:
        1px solid #203249;

    border-radius:
        7px;

    padding:
        11px 12px;

    margin-bottom:
        8px;

    font-size:
        13px;

    color:
        #a8bbcf;
}}

.metric.active {{
    background:
        #102437;

    border-color:
        #3c759a;

    color:
        white;
}}

.meta-card {{
    margin-top:
        24px;

    padding:
        15px;

    border:
        1px solid #1d3044;

    border-radius:
        8px;

    background:
        #0a1524;
}}

.meta-label {{
    color:
        #667f9a;

    font-size:
        10px;

    letter-spacing:
        1px;

    text-transform:
        uppercase;
}}

.meta-value {{
    margin-top:
        6px;

    font-size:
        13px;

    color:
        #dce7f4;
}}

.map-column {{
    display:
        flex;

    flex-direction:
        column;

    background:
        #050b14;
}}

.map-header {{
    padding:
        20px 24px 14px 24px;

    background:
        #07111f;

    border-bottom:
        1px solid #172639;
}}

.map-title {{
    font-size:
        21px;

    font-weight:
        600;
}}

.map-description {{
    margin-top:
        5px;

    color:
        #728ba5;

    font-size:
        12px;
}}

.map-container {{
    flex:
        1;
}}

.stats-grid {{
    display:
        grid;

    grid-template-columns:
        repeat(2, 1fr);

    gap:
        10px;

    margin-bottom:
        24px;
}}

.stat-card {{
    padding:
        12px;

    background:
        #0a1524;

    border:
        1px solid #1d3044;

    border-radius:
        7px;
}}

.stat-number {{
    font-size:
        21px;

    font-weight:
        600;

    color:
        white;
}}

.stat-label {{
    margin-top:
        5px;

    font-size:
        10px;

    color:
        #6d86a1;

    text-transform:
        uppercase;

    letter-spacing:
        0.7px;
}}

.rank-row {{
    display:
        grid;

    grid-template-columns:
        28px 1fr auto;

    align-items:
        center;

    padding:
        9px 0;

    border-bottom:
        1px solid #16283a;
}}

.rank-number {{
    color:
        #6285a5;

    font-size:
        11px;
}}

.rank-name {{
    font-size:
        12px;

    color:
        #dce7f4;
}}

.rank-country {{
    font-size:
        10px;

    color:
        #657e99;

    margin-top:
        2px;
}}

.rank-value {{
    font-size:
        12px;

    color:
        #f0c873;
}}

.warning {{
    padding:
        12px;

    margin-top:
        22px;

    border:
        1px solid #604b2f;

    border-radius:
        7px;

    color:
        #c8ac7b;

    font-size:
        11px;

    line-height:
        1.5;
}}

.footer-note {{
    margin-top:
        20px;

    color:
        #58718b;

    font-size:
        10px;

    line-height:
        1.5;
}}

</style>

</head>


<body>


<div class="header">

    <div class="brand">

        <div>

            <div class="brand-title">
                ORBIDENSE
            </div>

            <div class="brand-subtitle">
                EUROPEAN HEAT OBSERVATORY
            </div>

        </div>

    </div>


    <div class="status">
        REANALYSIS · JJA 2024 · PRE-RELEASE
    </div>

</div>


<div class="layout">


<!-- LEFT -->

<div class="panel">

    <div class="section-title">
        Heat metric
    </div>

    <div class="metric active">
        UTCI P95
    </div>

    <div class="metric">
        Mean UTCI
    </div>

    <div class="metric">
        Maximum UTCI
    </div>

    <div class="metric">
        Hours ≥ 32°C
    </div>

    <div class="metric">
        Hours ≥ 38°C
    </div>


    <div class="meta-card">

        <div class="meta-label">
            Period
        </div>

        <div class="meta-value">
            1 Jun – 31 Aug 2024
        </div>

    </div>


    <div class="meta-card">

        <div class="meta-label">
            Climate source
        </div>

        <div class="meta-value">
            ERA5-HEAT
        </div>

    </div>


    <div class="meta-card">

        <div class="meta-label">
            Native resolution
        </div>

        <div class="meta-value">
            0.25°
        </div>

    </div>


    <div class="meta-card">

        <div class="meta-label">
            Urban geography
        </div>

        <div class="meta-value">
            GHSL Urban Centre Database
        </div>

    </div>


    <div class="warning">

        City-scale screening product.

        <br><br>

        Area-weighted aggregation does not
        increase the native spatial resolution
        of ERA5-HEAT.

    </div>

</div>


<!-- CENTRE -->

<div class="map-column">

    <div class="map-header">

        <div class="map-title">
            Europe · UTCI Heat Stress
        </div>

        <div class="map-description">
            1,165 GHSL urban centres ·
            area-weighted ERA5-HEAT aggregation
        </div>

    </div>

    <div class="map-container">

        {plot_html}

    </div>

</div>


<!-- RIGHT -->

<div class="panel right-panel">

    <div class="section-title">
        European screening
    </div>


    <div class="stats-grid">

        <div class="stat-card">

            <div class="stat-number">
                1,165
            </div>

            <div class="stat-label">
                Urban centres
            </div>

        </div>


        <div class="stat-card">

            <div class="stat-number">
                2,208
            </div>

            <div class="stat-label">
                Hours
            </div>

        </div>


        <div class="stat-card">

            <div class="stat-number">
                {europe_mean:.1f}°
            </div>

            <div class="stat-label">
                Mean city P95
            </div>

        </div>


        <div class="stat-card">

            <div class="stat-number">
                {cities_ge_38}
            </div>

            <div class="stat-label">
                Cities ≥38°C
            </div>

        </div>

    </div>


    <div class="section-title">
        Highest P95 UTCI
    </div>

    {ranking_html}


    <div class="footer-note">

        Evidence status:
        ERA5-HEAT reanalysis screening.

        <br><br>

        Independent observational validation
        has not yet been completed for the
        European release.

        <br><br>

        Global coverage is intentionally
        outside the current project scope.

    </div>

</div>


</div>

</body>

</html>
"""


    OUTPUT_HTML.write_text(
        html,
        encoding="utf-8"
    )


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=============================================="
    )

    print(
        "BUILDING EUROPEAN HEAT OBSERVATORY"
    )

    print(
        "=============================================="
    )

    data = load_data()

    print(
        "BUILDING WEBSITE JSON..."
    )

    export_json(
        data
    )

    print(
        "BUILDING EUROPE MAP..."
    )

    fig = build_map(
        data
    )

    print(
        "BUILDING OBSERVATORY HTML..."
    )

    build_html(
        data,
        fig
    )

    print(
        "\nCITIES VISUALISED:",
        len(data)
    )

    print(
        "P95 MIN:",
        round(
            data[
                "utci_p95_c"
            ].min(),
            2
        ),
        "°C"
    )

    print(
        "P95 MAX:",
        round(
            data[
                "utci_p95_c"
            ].max(),
            2
        ),
        "°C"
    )

    print(
        "\nHTML:"
    )

    print(
        OUTPUT_HTML
    )

    print(
        "\nJSON:"
    )

    print(
        OUTPUT_JSON
    )

    print(
        "\nEUROPE HEAT OBSERVATORY 2024: PASS"
    )


if __name__ == "__main__":
    main()