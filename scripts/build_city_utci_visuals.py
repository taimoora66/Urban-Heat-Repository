from pathlib import Path

import pandas as pd
import geopandas as gpd
import plotly.express as px


# =========================================================
# PATHS
# =========================================================

SUMMARY = Path(
    r"work\processed\city_utci_summary_2024_07.parquet"
)

CITIES = Path(
    r"work\boundaries\ghsl_heat_pilot_urban_centres.gpkg"
)

OUTPUT_HTML = Path(
    r"work\outputs\city_utci_pilot_map_2024_07.html"
)

OUTPUT_CSV = Path(
    r"work\outputs\city_utci_pilot_summary_2024_07.csv"
)


def main():

    # =====================================================
    # 1. READ UTCI RESULTS
    # =====================================================

    print("READING CITY UTCI SUMMARY...")

    summary = pd.read_parquet(SUMMARY)

    print("SUMMARY ROWS:", len(summary))


    # =====================================================
    # 2. READ GHSL CITY BOUNDARIES
    # =====================================================

    print("\nREADING GHSL CITY BOUNDARIES...")

    cities = gpd.read_file(CITIES)

    if cities.crs is None:
        raise ValueError(
            "GHSL city boundary file has no CRS."
        )

    cities = cities.to_crs("EPSG:4326")

    print("CITY BOUNDARIES:", len(cities))


    # =====================================================
    # 3. STANDARDISE CITY IDS
    # =====================================================

    cities["city_id"] = (
        cities["city_id"]
        .astype(str)
    )

    summary["city_id"] = (
        summary["city_id"]
        .astype(str)
    )


    # =====================================================
    # 4. REMOVE DUPLICATED POPULATION COLUMN BEFORE MERGE
    #
    # Population already exists in the UTCI summary.
    # We therefore keep the summary version and avoid
    # creating population_2025_x / population_2025_y.
    # =====================================================

    city_columns = [
        "city_id",
        "city_name",
        "geometry",
    ]

    # Keep country if available
    if "country" in cities.columns:
        city_columns.append("country")

    cities_for_merge = cities[
        city_columns
    ].copy()


    # =====================================================
    # 5. MERGE GEOMETRY + UTCI RESULTS
    # =====================================================

    merged = cities_for_merge.merge(
        summary,
        on=[
            "city_id",
            "city_name",
        ],
        how="inner",
        validate="one_to_one",
    )

    print("MERGED CITIES:", len(merged))

    if merged.empty:
        raise RuntimeError(
            "No GHSL cities matched UTCI results."
        )

    if len(merged) != len(summary):
        raise RuntimeError(
            f"Expected {len(summary)} matched cities "
            f"but obtained {len(merged)}."
        )


    # =====================================================
    # 6. CHECK REQUIRED VARIABLES
    # =====================================================

    required_columns = [
        "city_id",
        "city_name",
        "population_2025",
        "utci_mean_degC",
        "utci_p95_degC",
        "utci_max_degC",
        "hours_utci_ge_32",
        "hours_utci_ge_38",
        "geometry",
    ]

    missing_columns = [
        col
        for col in required_columns
        if col not in merged.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )


    # =====================================================
    # 7. CREATE REPRESENTATIVE CITY POINTS
    #
    # First project polygons into EPSG:3035 so that
    # geometric operations are performed in a projected CRS.
    # =====================================================

    print("\nCREATING CITY MAP POINTS...")

    projected = merged.to_crs(
        "EPSG:3035"
    )

    representative_points = (
        projected.geometry
        .representative_point()
    )

    point_gdf = gpd.GeoDataFrame(
        projected.drop(
            columns="geometry"
        ),
        geometry=representative_points,
        crs="EPSG:3035",
    )

    point_gdf = point_gdf.to_crs(
        "EPSG:4326"
    )

    point_gdf["lon"] = (
        point_gdf.geometry.x
    )

    point_gdf["lat"] = (
        point_gdf.geometry.y
    )


    # =====================================================
    # 8. QA MAP COORDINATES
    # =====================================================

    if point_gdf["lon"].isna().any():
        raise ValueError(
            "Missing longitude values."
        )

    if point_gdf["lat"].isna().any():
        raise ValueError(
            "Missing latitude values."
        )

    if not point_gdf[
        "lon"
    ].between(-180, 180).all():
        raise ValueError(
            "Invalid longitude detected."
        )

    if not point_gdf[
        "lat"
    ].between(-90, 90).all():
        raise ValueError(
            "Invalid latitude detected."
        )


    # =====================================================
    # 9. BUILD HOVER VARIABLES
    # =====================================================

    hover_data = {
        "population_2025": ":,.0f",
        "utci_mean_degC": ":.2f",
        "utci_p95_degC": ":.2f",
        "utci_max_degC": ":.2f",
        "hours_utci_ge_32": True,
        "hours_utci_ge_38": True,
        "lat": False,
        "lon": False,
    }

    # Add these only if they actually exist
    if "era5_cells" in point_gdf.columns:
        hover_data["era5_cells"] = True

    if "aggregation_method" in point_gdf.columns:
        hover_data["aggregation_method"] = True

    if "domain_coverage_fraction" in point_gdf.columns:
        hover_data[
            "domain_coverage_fraction"
        ] = ":.2f"

    if "partial_domain" in point_gdf.columns:
        hover_data[
            "partial_domain"
        ] = True


    # =====================================================
    # 10. BUILD INTERACTIVE MAP
    # =====================================================

    print("\nBUILDING INTERACTIVE MAP...")

    fig = px.scatter_map(
        point_gdf,
        lat="lat",
        lon="lon",

        # Colour represents thermal stress
        color="utci_p95_degC",

        # Marker size represents population
        size="population_2025",

        hover_name="city_name",

        hover_data=hover_data,

        map_style="carto-positron",

        center={
            "lat": 45.0,
            "lon": 10.0,
        },

        zoom=5,

        title=(
            "ERA5-HEAT UTCI P95 — "
            "Northern/Central Italy Pilot, July 2024"
        ),

        labels={
            "utci_p95_degC":
                "UTCI P95 (°C)",

            "utci_mean_degC":
                "Mean UTCI (°C)",

            "utci_max_degC":
                "Maximum UTCI (°C)",

            "population_2025":
                "Population (2025)",

            "hours_utci_ge_32":
                "Hours UTCI ≥ 32°C",

            "hours_utci_ge_38":
                "Hours UTCI ≥ 38°C",
        },
    )


    # =====================================================
    # 11. CLEAN MAP LAYOUT
    # =====================================================

    fig.update_layout(

        margin={
            "l": 0,
            "r": 0,
            "t": 60,
            "b": 0,
        },

        height=800,
    )


    # =====================================================
    # 12. CREATE OUTPUT DIRECTORY
    # =====================================================

    OUTPUT_HTML.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    # =====================================================
    # 13. SAVE INTERACTIVE MAP
    # =====================================================

    fig.write_html(
        OUTPUT_HTML,
        include_plotlyjs="cdn",
    )


    # =====================================================
    # 14. SAVE WEBSITE-READY TABLE
    # =====================================================

    export_columns = [
        "city_id",
        "city_name",
        "population_2025",
        "utci_mean_degC",
        "utci_p95_degC",
        "utci_max_degC",
        "hours_utci_ge_32",
        "hours_utci_ge_38",
    ]

    optional_columns = [
        "era5_cells",
        "aggregation_method",
        "domain_coverage_fraction",
        "partial_domain",
    ]

    for column in optional_columns:

        if column in summary.columns:
            export_columns.append(column)


    export_table = (
        summary[
            export_columns
        ]
        .sort_values(
            "utci_p95_degC",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )

    export_table.to_csv(
        OUTPUT_CSV,
        index=False,
    )


    # =====================================================
    # 15. FINAL QA REPORT
    # =====================================================

    print("\nOUTPUTS")
    print("-------")

    print(
        "MAP:",
        OUTPUT_HTML
    )

    print(
        "TABLE:",
        OUTPUT_CSV
    )

    print(
        "\nCITIES VISUALISED:",
        len(point_gdf)
    )

    print(
        "UTCI P95 MIN:",
        round(
            point_gdf[
                "utci_p95_degC"
            ].min(),
            2,
        ),
        "°C",
    )

    print(
        "UTCI P95 MAX:",
        round(
            point_gdf[
                "utci_p95_degC"
            ].max(),
            2,
        ),
        "°C",
    )

    print(
        "\nCITY UTCI VISUALS: PASS"
    )


if __name__ == "__main__":
    main()