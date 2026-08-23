from pathlib import Path

import geopandas as gpd
import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

CITIES_FILE = Path(
    r"work\processed\world\ghsl_europe_urban_centres.gpkg"
)

GRID_FILE = Path(
    r"work\interim\world\europe_required_era5_cells.gpkg"
)

OUTPUT_DIR = Path(
    r"work\processed\europe\spatial"
)

OUTPUT_WEIGHTS = OUTPUT_DIR / (
    "europe_city_era5_weights.parquet"
)

OUTPUT_COVERAGE = OUTPUT_DIR / (
    "europe_city_spatial_coverage.parquet"
)

OUTPUT_GPKG = OUTPUT_DIR / (
    "europe_city_era5_intersections.gpkg"
)

AREA_CRS = "EPSG:3035"

EXPECTED_CITIES = 1165
EXPECTED_GRID_CELLS = 1963


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=============================================="
    )

    print(
        "EUROPE CITY ↔ ERA5 SPATIAL WEIGHTS"
    )

    print(
        "=============================================="
    )


    # -----------------------------------------------------
    # Read cities
    # -----------------------------------------------------

    print(
        "\nREADING GHSL CITIES..."
    )

    cities = gpd.read_file(
        CITIES_FILE
    )

    print(
        "CITIES:",
        len(cities)
    )

    if len(cities) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} cities "
            f"but found {len(cities)}."
        )


    # -----------------------------------------------------
    # Read ERA5 grid
    # -----------------------------------------------------

    print(
        "\nREADING ERA5 GRID..."
    )

    grid = gpd.read_file(
        GRID_FILE
    )

    print(
        "GRID CELLS:",
        len(grid)
    )

    if len(grid) != EXPECTED_GRID_CELLS:

        raise RuntimeError(
            f"Expected {EXPECTED_GRID_CELLS} cells "
            f"but found {len(grid)}."
        )


    # -----------------------------------------------------
    # Standardise IDs
    # -----------------------------------------------------

    cities["city_id"] = (
        cities["city_id"]
        .astype(str)
    )

    grid["cell_id"] = (
        grid["cell_id"]
        .astype(float)
        .astype(int)
    )


    # -----------------------------------------------------
    # Reproject for area calculation
    # -----------------------------------------------------

    print(
        "\nREPROJECTING TO EPSG:3035..."
    )

    cities_area = cities.to_crs(
        AREA_CRS
    )

    grid_area = grid.to_crs(
        AREA_CRS
    )


    # -----------------------------------------------------
    # Calculate city areas
    # -----------------------------------------------------

    cities_area[
        "city_area_m2"
    ] = (
        cities_area.geometry.area
    )


    # -----------------------------------------------------
    # Candidate spatial join
    # -----------------------------------------------------

    print(
        "\nFINDING CITY-GRID INTERSECTIONS..."
    )

    candidates = gpd.sjoin(
        grid_area[
            [
                "cell_id",
                "lat",
                "lon",
                "geometry",
            ]
        ],
        cities_area[
            [
                "city_id",
                "city_name",
                "country",
                "population_2025",
                "city_area_m2",
                "geometry",
            ]
        ],
        how="inner",
        predicate="intersects",
    )

    print(
        "CANDIDATE INTERSECTIONS:",
        len(candidates)
    )


    # -----------------------------------------------------
    # Rebuild paired geometries
    # -----------------------------------------------------

    grid_geom = (
        grid_area
        .set_index("cell_id")
        .geometry
    )

    city_geom = (
        cities_area
        .set_index("city_id")
        .geometry
    )


    rows = []


    print(
        "\nCALCULATING EXACT OVERLAP AREAS..."
    )


    for number, row in enumerate(
        candidates.itertuples(),
        start=1
    ):

        if (
            number == 1
            or number % 500 == 0
            or number == len(candidates)
        ):

            print(
                f"INTERSECTION {number}/"
                f"{len(candidates)}"
            )

        cell_id = int(
            row.cell_id
        )

        city_id = str(
            row.city_id
        )

        g_geom = grid_geom.loc[
            cell_id
        ]

        c_geom = city_geom.loc[
            city_id
        ]

        intersection = (
            g_geom.intersection(
                c_geom
            )
        )

        if (
            intersection.is_empty
            or intersection.area <= 0
        ):
            continue

        overlap_area_m2 = float(
            intersection.area
        )

        city_area_m2 = float(
            row.city_area_m2
        )

        coverage_fraction = (
            overlap_area_m2
            / city_area_m2
        )

        rows.append(
            {
                "city_id":
                    city_id,

                "city_name":
                    row.city_name,

                "country":
                    row.country,

                "population_2025":
                    row.population_2025,

                "cell_id":
                    cell_id,

                "cell_lat":
                    float(
                        row.lat
                    ),

                "cell_lon":
                    float(
                        row.lon
                    ),

                "city_area_m2":
                    city_area_m2,

                "overlap_area_m2":
                    overlap_area_m2,

                "coverage_fraction":
                    coverage_fraction,

                "geometry":
                    intersection,
            }
        )


    intersections = gpd.GeoDataFrame(
        rows,
        geometry="geometry",
        crs=AREA_CRS,
    )


    print(
        "\nEXACT INTERSECTIONS:",
        len(intersections)
    )


    # -----------------------------------------------------
    # Calculate weights within each city
    # -----------------------------------------------------

    total_overlap = (
        intersections
        .groupby(
            "city_id"
        )[
            "overlap_area_m2"
        ]
        .transform(
            "sum"
        )
    )

    intersections[
        "weight"
    ] = (
        intersections[
            "overlap_area_m2"
        ]
        / total_overlap
    )


    # -----------------------------------------------------
    # City coverage summary
    # -----------------------------------------------------

    coverage = (
        intersections
        .groupby(
            [
                "city_id",
                "city_name",
                "country",
            ],
            as_index=False
        )
        .agg(
            population_2025=(
                "population_2025",
                "first"
            ),

            city_area_m2=(
                "city_area_m2",
                "first"
            ),

            covered_area_m2=(
                "overlap_area_m2",
                "sum"
            ),

            era5_cells_used=(
                "cell_id",
                "nunique"
            ),

            weight_sum=(
                "weight",
                "sum"
            ),
        )
    )


    coverage[
        "domain_coverage_fraction"
    ] = (
        coverage[
            "covered_area_m2"
        ]
        / coverage[
            "city_area_m2"
        ]
    )


    coverage[
        "partial_domain"
    ] = (
        coverage[
            "domain_coverage_fraction"
        ]
        < 0.999
    )


    # -----------------------------------------------------
    # QA
    # -----------------------------------------------------

    cities_with_overlap = (
        coverage[
            "city_id"
        ]
        .nunique()
    )

    missing_cities = (
        EXPECTED_CITIES
        - cities_with_overlap
    )

    min_weight_sum = float(
        coverage[
            "weight_sum"
        ].min()
    )

    max_weight_sum = float(
        coverage[
            "weight_sum"
        ].max()
    )

    min_coverage = float(
        coverage[
            "domain_coverage_fraction"
        ].min()
    )

    max_coverage = float(
        coverage[
            "domain_coverage_fraction"
        ].max()
    )


    print(
        "\n=============================================="
    )

    print(
        "SPATIAL WEIGHT QA"
    )

    print(
        "=============================================="
    )

    print(
        "CITIES WITH OVERLAP:",
        cities_with_overlap
    )

    print(
        "MISSING CITIES:",
        missing_cities
    )

    print(
        "MIN WEIGHT SUM:",
        min_weight_sum
    )

    print(
        "MAX WEIGHT SUM:",
        max_weight_sum
    )

    print(
        "MIN DOMAIN COVERAGE:",
        min_coverage
    )

    print(
        "MAX DOMAIN COVERAGE:",
        max_coverage
    )

    print(
        "PARTIAL-DOMAIN CITIES:",
        int(
            coverage[
                "partial_domain"
            ].sum()
        )
    )

    print(
        "MAX CELLS PER CITY:",
        int(
            coverage[
                "era5_cells_used"
            ].max()
        )
    )

    print(
        "MEAN CELLS PER CITY:",
        float(
            coverage[
                "era5_cells_used"
            ].mean()
        )
    )


    # -----------------------------------------------------
    # Hard QA
    # -----------------------------------------------------

    if missing_cities != 0:

        raise RuntimeError(
            f"{missing_cities} cities have "
            f"no ERA5 overlap."
        )


    if (
        abs(
            min_weight_sum
            - 1.0
        )
        > 1e-6
        or abs(
            max_weight_sum
            - 1.0
        )
        > 1e-6
    ):

        raise RuntimeError(
            "City weights do not sum to 1."
        )


    # -----------------------------------------------------
    # Save outputs
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    weights = pd.DataFrame(
        intersections.drop(
            columns="geometry"
        )
    )


    weights.to_parquet(
        OUTPUT_WEIGHTS,
        index=False,
        compression="zstd",
    )


    coverage.to_parquet(
        OUTPUT_COVERAGE,
        index=False,
        compression="zstd",
    )


    intersections_wgs84 = (
        intersections
        .to_crs(
            "EPSG:4326"
        )
    )


    if OUTPUT_GPKG.exists():
        OUTPUT_GPKG.unlink()


    intersections_wgs84.to_file(
        OUTPUT_GPKG,
        layer="city_era5_intersections",
        driver="GPKG",
    )


    # -----------------------------------------------------
    # Final report
    # -----------------------------------------------------

    print(
        "\nWEIGHTS OUTPUT:"
    )

    print(
        OUTPUT_WEIGHTS
    )

    print(
        "\nCOVERAGE OUTPUT:"
    )

    print(
        OUTPUT_COVERAGE
    )

    print(
        "\nINTERSECTION GPKG:"
    )

    print(
        OUTPUT_GPKG
    )

    print(
        "\nEUROPE CITY-GRID WEIGHTS: PASS"
    )


if __name__ == "__main__":
    main()