from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr

from shapely.geometry import box


# =========================================================
# PATHS
# =========================================================

HEAT_FILE = Path(
    r"work\processed\era5_heat_italy_2024_07_hourly.nc"
)

CITY_FILE = Path(
    r"work\boundaries\ghsl_heat_pilot_urban_centres.gpkg"
)

OUTPUT_HOURLY = Path(
    r"work\processed\city_utci_hourly_2024_07.parquet"
)

OUTPUT_SUMMARY = Path(
    r"work\processed\city_utci_summary_2024_07.parquet"
)

OUTPUT_COVERAGE = Path(
    r"work\processed\city_utci_spatial_coverage_2024_07.parquet"
)

OUTPUT_GRID = Path(
    r"work\boundaries\era5_heat_grid_2024_07.gpkg"
)

VARIABLE = "utci"

KELVIN_OFFSET = 273.15

# European equal-area CRS.
# We use this CRS for overlap-area calculations.
AREA_CRS = "EPSG:3035"


# =========================================================
# HELPER: BUILD CELL EDGES
# =========================================================

def coordinate_edges(values):
    """
    Convert regular grid-centre coordinates to cell edges.

    Example:
        centres: 6.00, 6.25, 6.50
        edges:   5.875, 6.125, 6.375, 6.625
    """

    values = np.asarray(values, dtype=float)

    if len(values) < 2:
        raise ValueError(
            "At least two coordinate values are required."
        )

    values = np.sort(values)

    midpoints = (
        values[:-1] + values[1:]
    ) / 2.0

    first = (
        values[0]
        - (midpoints[0] - values[0])
    )

    last = (
        values[-1]
        + (values[-1] - midpoints[-1])
    )

    return np.concatenate(
        [
            [first],
            midpoints,
            [last],
        ]
    )


# =========================================================
# MAIN
# =========================================================

def main():

    # -----------------------------------------------------
    # 1. READ ERA5-HEAT
    # -----------------------------------------------------

    print("READING ERA5-HEAT...")

    ds = xr.open_dataset(HEAT_FILE)

    if VARIABLE not in ds.data_vars:
        raise ValueError(
            f"{VARIABLE!r} not found. "
            f"Available variables: "
            f"{list(ds.data_vars)}"
        )

    utci = ds[VARIABLE]

    print(
        "ERA5 SHAPE:",
        utci.shape,
    )

    # ---------------------------------------------
    # UTCI conversion
    # ---------------------------------------------

    utci_c = utci - KELVIN_OFFSET

    print(
        "UTCI CELSIUS RANGE:",
        float(utci_c.min()),
        "to",
        float(utci_c.max()),
    )

    if (
        float(utci_c.min()) < -80
        or float(utci_c.max()) > 80
    ):
        raise ValueError(
            "Converted UTCI range appears implausible. "
            "Check source units before continuing."
        )

    # -----------------------------------------------------
    # 2. READ GHSL
    # -----------------------------------------------------

    print("\nREADING GHSL CITIES...")

    cities = gpd.read_file(
        CITY_FILE
    )

    if cities.crs is None:
        raise ValueError(
            "GHSL city file has no CRS."
        )

    cities = cities.to_crs(
        "EPSG:4326"
    )

    required_city_columns = {
        "city_id",
        "city_name",
        "population_2025",
        "area_km2",
        "geometry",
    }

    missing = (
        required_city_columns
        - set(cities.columns)
    )

    if missing:
        raise ValueError(
            f"Missing city columns: {missing}"
        )

    print(
        "CITIES:",
        len(cities),
    )

    # -----------------------------------------------------
    # 3. BUILD ERA5 GRID-CELL POLYGONS
    # -----------------------------------------------------

    print(
        "\nBUILDING ERA5 GRID-CELL POLYGONS..."
    )

    lon_values = np.asarray(
        ds["lon"].values,
        dtype=float,
    )

    lat_values = np.asarray(
        ds["lat"].values,
        dtype=float,
    )

    # Preserve original xarray index locations.
    lon_lookup = {
        float(value): index
        for index, value
        in enumerate(lon_values)
    }

    lat_lookup = {
        float(value): index
        for index, value
        in enumerate(lat_values)
    }

    lon_sorted = np.sort(
        lon_values
    )

    lat_sorted = np.sort(
        lat_values
    )

    lon_edges = coordinate_edges(
        lon_sorted
    )

    lat_edges = coordinate_edges(
        lat_sorted
    )

    grid_rows = []

    cell_id = 0

    for lat_pos, lat_center in enumerate(
        lat_sorted
    ):

        south = lat_edges[lat_pos]
        north = lat_edges[lat_pos + 1]

        for lon_pos, lon_center in enumerate(
            lon_sorted
        ):

            west = lon_edges[lon_pos]
            east = lon_edges[lon_pos + 1]

            grid_rows.append(
                {
                    "cell_id": cell_id,
                    "lat_center": float(
                        lat_center
                    ),
                    "lon_center": float(
                        lon_center
                    ),
                    "lat_index": int(
                        lat_lookup[
                            float(lat_center)
                        ]
                    ),
                    "lon_index": int(
                        lon_lookup[
                            float(lon_center)
                        ]
                    ),
                    "geometry": box(
                        west,
                        south,
                        east,
                        north,
                    ),
                }
            )

            cell_id += 1

    grid = gpd.GeoDataFrame(
        grid_rows,
        geometry="geometry",
        crs="EPSG:4326",
    )

    print(
        "ERA5 GRID CELLS:",
        len(grid),
    )

    if len(grid) != (
        len(lat_values)
        * len(lon_values)
    ):
        raise RuntimeError(
            "ERA5 grid construction failed."
        )

    # Save for inspection / reproducibility.
    if OUTPUT_GRID.exists():
        OUTPUT_GRID.unlink()

    grid.to_file(
        OUTPUT_GRID,
        layer="era5_heat_grid",
        driver="GPKG",
    )

    print(
        "ERA5 GRID FILE:",
        OUTPUT_GRID,
    )

    # -----------------------------------------------------
    # 4. REPROJECT FOR AREA CALCULATION
    # -----------------------------------------------------

    cities_area = cities.to_crs(
        AREA_CRS
    )

    grid_area = grid.to_crs(
        AREA_CRS
    )

    cities_area[
        "city_geometry_area_m2"
    ] = cities_area.geometry.area

    # Entire spatial domain represented
    # by downloaded ERA5 cells.
    domain_geometry = (
        grid_area.geometry
        .union_all()
    )

    # -----------------------------------------------------
    # 5. CALCULATE DOMAIN COVERAGE
    # -----------------------------------------------------

    domain_rows = []

    for _, city in cities_area.iterrows():

        city_geom = city.geometry

        inside_area = (
            city_geom
            .intersection(domain_geometry)
            .area
        )

        total_area = (
            city[
                "city_geometry_area_m2"
            ]
        )

        coverage_fraction = (
            inside_area / total_area
            if total_area > 0
            else np.nan
        )

        domain_rows.append(
            {
                "city_id": str(
                    city["city_id"]
                ),
                "domain_coverage_fraction":
                    float(
                        coverage_fraction
                    ),
            }
        )

    domain_coverage = pd.DataFrame(
        domain_rows
    )

    # -----------------------------------------------------
    # 6. INTERSECT CITIES WITH ERA5 CELLS
    # -----------------------------------------------------

    print(
        "\nINTERSECTING GHSL CITIES "
        "WITH ERA5 CELLS..."
    )

    intersections = gpd.overlay(
        cities_area[
            [
                "city_id",
                "city_name",
                "population_2025",
                "area_km2",
                "city_geometry_area_m2",
                "geometry",
            ]
        ],
        grid_area[
            [
                "cell_id",
                "lat_index",
                "lon_index",
                "lat_center",
                "lon_center",
                "geometry",
            ]
        ],
        how="intersection",
        keep_geom_type=False,
    )

    intersections[
        "overlap_area_m2"
    ] = intersections.geometry.area

    intersections = intersections[
        intersections[
            "overlap_area_m2"
        ] > 0
    ].copy()

    print(
        "CITY-CELL INTERSECTIONS:",
        len(intersections),
    )

    # -----------------------------------------------------
    # 7. CALCULATE OVERLAP WEIGHTS
    # -----------------------------------------------------

    if not intersections.empty:

        overlap_totals = (
            intersections
            .groupby(
                "city_id"
            )[
                "overlap_area_m2"
            ]
            .transform("sum")
        )

        intersections[
            "spatial_weight"
        ] = (
            intersections[
                "overlap_area_m2"
            ]
            / overlap_totals
        )

    # -----------------------------------------------------
    # 8. IDENTIFY CITIES WITH NO OVERLAP
    # -----------------------------------------------------

    matched_ids = set(
        intersections[
            "city_id"
        ].astype(str)
    )

    all_ids = set(
        cities[
            "city_id"
        ].astype(str)
    )

    unmatched_ids = (
        all_ids - matched_ids
    )

    print(
        "CITIES WITH AREA OVERLAP:",
        len(matched_ids),
    )

    print(
        "CITIES REQUIRING "
        "NEAREST-CELL FALLBACK:",
        len(unmatched_ids),
    )

    # -----------------------------------------------------
    # 9. NEAREST-CELL FALLBACK
    # -----------------------------------------------------

    fallback_rows = []

    if unmatched_ids:

        unmatched = cities_area[
            cities_area[
                "city_id"
            ]
            .astype(str)
            .isin(unmatched_ids)
        ].copy()

        # Use representative_point rather than centroid:
        # guaranteed to fall inside polygon.
        unmatched[
            "geometry"
        ] = (
            unmatched
            .geometry
            .representative_point()
        )

        nearest = gpd.sjoin_nearest(
            unmatched[
                [
                    "city_id",
                    "city_name",
                    "population_2025",
                    "area_km2",
                    "geometry",
                ]
            ],
            grid_area[
                [
                    "cell_id",
                    "lat_index",
                    "lon_index",
                    "lat_center",
                    "lon_center",
                    "geometry",
                ]
            ],
            how="left",
            distance_col=(
                "fallback_distance_m"
            ),
        )

        for _, row in nearest.iterrows():

            fallback_rows.append(
                {
                    "city_id": str(
                        row["city_id"]
                    ),
                    "city_name":
                        row["city_name"],
                    "population_2025":
                        float(
                            row[
                                "population_2025"
                            ]
                        ),
                    "area_km2":
                        float(
                            row["area_km2"]
                        ),
                    "cell_id":
                        int(
                            row["cell_id"]
                        ),
                    "lat_index":
                        int(
                            row["lat_index"]
                        ),
                    "lon_index":
                        int(
                            row["lon_index"]
                        ),
                    "lat_center":
                        float(
                            row["lat_center"]
                        ),
                    "lon_center":
                        float(
                            row["lon_center"]
                        ),
                    "spatial_weight":
                        1.0,
                    "overlap_area_m2":
                        0.0,
                    "aggregation_method":
                        (
                            "nearest_grid_fallback"
                        ),
                    "fallback_distance_m":
                        float(
                            row[
                                "fallback_distance_m"
                            ]
                        ),
                }
            )

    fallback = pd.DataFrame(
        fallback_rows
    )

    # -----------------------------------------------------
    # 10. BUILD ASSIGNMENT TABLE
    # -----------------------------------------------------

    overlap_assignments = (
        intersections[
            [
                "city_id",
                "city_name",
                "population_2025",
                "area_km2",
                "cell_id",
                "lat_index",
                "lon_index",
                "lat_center",
                "lon_center",
                "spatial_weight",
                "overlap_area_m2",
            ]
        ]
        .copy()
    )

    overlap_assignments[
        "city_id"
    ] = (
        overlap_assignments[
            "city_id"
        ]
        .astype(str)
    )

    overlap_assignments[
        "aggregation_method"
    ] = "area_weighted_overlap"

    overlap_assignments[
        "fallback_distance_m"
    ] = np.nan

    if fallback.empty:

        assignments = (
            overlap_assignments
            .copy()
        )

    else:

        assignments = pd.concat(
            [
                overlap_assignments,
                fallback,
            ],
            ignore_index=True,
        )

    # -----------------------------------------------------
    # 11. VERIFY ALL CITIES HAVE ASSIGNMENTS
    # -----------------------------------------------------

    assigned_city_count = (
        assignments[
            "city_id"
        ]
        .nunique()
    )

    print(
        "\nASSIGNED CITIES:",
        assigned_city_count,
        "/",
        len(cities),
    )

    if assigned_city_count != len(
        cities
    ):
        raise RuntimeError(
            "Not every city received "
            "an ERA5 assignment."
        )

    # -----------------------------------------------------
    # 12. SPATIAL COVERAGE TABLE
    # -----------------------------------------------------

    coverage = (
        assignments
        .groupby(
            [
                "city_id",
                "city_name",
                "population_2025",
                "aggregation_method",
            ],
            as_index=False,
        )
        .agg(
            era5_cells=(
                "cell_id",
                "nunique",
            ),
            total_overlap_area_m2=(
                "overlap_area_m2",
                "sum",
            ),
            max_fallback_distance_m=(
                "fallback_distance_m",
                "max",
            ),
        )
    )

    coverage = coverage.merge(
        domain_coverage,
        on="city_id",
        how="left",
    )

    coverage[
        "partial_domain"
    ] = (
        coverage[
            "domain_coverage_fraction"
        ] < 0.99
    )

    coverage.to_parquet(
        OUTPUT_COVERAGE,
        index=False,
    )

    print(
        "\nSPATIAL COVERAGE SUMMARY"
    )

    print(
        coverage[
            [
                "city_name",
                "aggregation_method",
                "era5_cells",
                "domain_coverage_fraction",
                "partial_domain",
            ]
        ]
        .sort_values(
            [
                "aggregation_method",
                "city_name",
            ]
        )
        .to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # 13. CALCULATE HOURLY CITY UTCI
    # -----------------------------------------------------

    print(
        "\nCALCULATING "
        "AREA-WEIGHTED HOURLY UTCI..."
    )

    times = pd.to_datetime(
        ds["time"].values,
        utc=True,
    )

    rows = []

    for city_id, group in (
        assignments.groupby(
            "city_id"
        )
    ):

        city_name = (
            group[
                "city_name"
            ]
            .iloc[0]
        )

        population = float(
            group[
                "population_2025"
            ]
            .iloc[0]
        )

        method = (
            group[
                "aggregation_method"
            ]
            .iloc[0]
        )

        lat_idx = (
            group[
                "lat_index"
            ]
            .astype(int)
            .to_numpy()
        )

        lon_idx = (
            group[
                "lon_index"
            ]
            .astype(int)
            .to_numpy()
        )

        weights = (
            group[
                "spatial_weight"
            ]
            .astype(float)
            .to_numpy()
        )

        # Shape:
        # time x selected ERA5 cells
        values = utci_c.values[
            :,
            lat_idx,
            lon_idx,
        ]

        if values.ndim == 1:
            values = values[
                :, np.newaxis
            ]

        # Handle possible NaN values safely.
        valid = np.isfinite(
            values
        )

        weighted_values = np.where(
            valid,
            values * weights,
            0.0,
        )

        effective_weights = np.where(
            valid,
            weights,
            0.0,
        )

        numerator = (
            weighted_values.sum(
                axis=1
            )
        )

        denominator = (
            effective_weights.sum(
                axis=1
            )
        )

        city_hourly = np.divide(
            numerator,
            denominator,
            out=np.full(
                numerator.shape,
                np.nan,
                dtype=float,
            ),
            where=denominator > 0,
        )

        for timestamp, value in zip(
            times,
            city_hourly,
        ):

            rows.append(
                {
                    "city_id":
                        str(city_id),
                    "city_name":
                        city_name,
                    "timestamp":
                        timestamp,
                    "utci_degC":
                        float(value),
                    "population_2025":
                        population,
                    "era5_cells":
                        int(
                            group[
                                "cell_id"
                            ].nunique()
                        ),
                    "aggregation_method":
                        method,
                    "native_resolution":
                        "0.25 degree",
                    "evidence_status":
                        (
                            "ERA5-HEAT "
                            "reanalysis"
                        ),
                }
            )

    hourly = pd.DataFrame(
        rows
    )

    print(
        "CITY-HOUR ROWS:",
        len(hourly),
    )

    expected_rows = (
        len(cities)
        * len(times)
    )

    print(
        "EXPECTED CITY-HOUR ROWS:",
        expected_rows,
    )

    if len(hourly) != expected_rows:
        raise RuntimeError(
            "Unexpected number of "
            "city-hour rows."
        )

    hourly.to_parquet(
        OUTPUT_HOURLY,
        index=False,
    )

    # -----------------------------------------------------
    # 14. CREATE SUMMARY INDICATORS
    # -----------------------------------------------------

    summary = (
        hourly
        .groupby(
            [
                "city_id",
                "city_name",
                "population_2025",
                "era5_cells",
                "aggregation_method",
            ],
            as_index=False,
        )
        .agg(
            utci_mean_degC=(
                "utci_degC",
                "mean",
            ),
            utci_min_degC=(
                "utci_degC",
                "min",
            ),
            utci_max_degC=(
                "utci_degC",
                "max",
            ),
            utci_p95_degC=(
                "utci_degC",
                lambda x:
                np.nanpercentile(
                    x,
                    95,
                ),
            ),
            valid_hours=(
                "utci_degC",
                "count",
            ),
        )
    )

    # -----------------------------------------------------
    # 15. THRESHOLD HOURS
    # -----------------------------------------------------

    threshold_32 = (
        hourly.assign(
            exceed=(
                hourly[
                    "utci_degC"
                ] >= 32
            )
        )
        .groupby(
            "city_id"
        )[
            "exceed"
        ]
        .sum()
    )

    threshold_38 = (
        hourly.assign(
            exceed=(
                hourly[
                    "utci_degC"
                ] >= 38
            )
        )
        .groupby(
            "city_id"
        )[
            "exceed"
        ]
        .sum()
    )

    summary[
        "hours_utci_ge_32"
    ] = (
        summary[
            "city_id"
        ]
        .map(
            threshold_32
        )
        .astype(int)
    )

    summary[
        "hours_utci_ge_38"
    ] = (
        summary[
            "city_id"
        ]
        .map(
            threshold_38
        )
        .astype(int)
    )

    # -----------------------------------------------------
    # 16. MERGE DOMAIN-COVERAGE INFORMATION
    # -----------------------------------------------------

    summary = summary.merge(
        coverage[
            [
                "city_id",
                "domain_coverage_fraction",
                "partial_domain",
            ]
        ],
        on="city_id",
        how="left",
    )

    # -----------------------------------------------------
    # 17. DATA QUALITY CHECKS
    # -----------------------------------------------------

    if (
        summary[
            "valid_hours"
        ] != 744
    ).any():

        print(
            "WARNING: Some cities "
            "have fewer than 744 valid hours."
        )

    summary = summary.sort_values(
        "utci_p95_degC",
        ascending=False,
    )

    summary.to_parquet(
        OUTPUT_SUMMARY,
        index=False,
    )

    # -----------------------------------------------------
    # 18. REPORT
    # -----------------------------------------------------

    print(
        "\nTOP CITIES BY UTCI P95"
    )

    print(
        "----------------------"
    )

    print(
        summary[
            [
                "city_name",
                "aggregation_method",
                "era5_cells",
                "utci_mean_degC",
                "utci_p95_degC",
                "utci_max_degC",
                "hours_utci_ge_32",
                "hours_utci_ge_38",
                "partial_domain",
            ]
        ]
        .head(30)
        .to_string(
            index=False
        )
    )

    print(
        "\nOUTPUT FILES"
    )

    print(
        "------------"
    )

    print(
        OUTPUT_GRID
    )

    print(
        OUTPUT_COVERAGE
    )

    print(
        OUTPUT_HOURLY
    )

    print(
        OUTPUT_SUMMARY
    )

    print(
        "\nCITY UTCI PILOT: PASS"
    )


if __name__ == "__main__":
    main()