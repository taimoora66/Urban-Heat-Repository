from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box


CITIES_FILE = Path(
    r"work\processed\world\ghsl_europe_urban_centres.gpkg"
)

OUTPUT_GRID = Path(
    r"work\interim\world\europe_required_era5_cells.gpkg"
)

OUTPUT_TABLE = Path(
    r"work\interim\world\europe_required_era5_cells.parquet"
)

AREA_CRS = "EPSG:3035"

RESOLUTION = 0.25


def snap_centres(min_value, max_value, step):

    start = np.floor(
        min_value / step
    ) * step

    end = np.ceil(
        max_value / step
    ) * step

    return np.arange(
        start,
        end + step / 2,
        step,
    )


def main():

    print("READING EUROPEAN URBAN CENTRES...")

    cities = gpd.read_file(
        CITIES_FILE
    ).to_crs("EPSG:4326")

    print(
        "CITIES:",
        len(cities)
    )

    # -------------------------------------------------
    # Europe bounding extent
    # -------------------------------------------------

    minx, miny, maxx, maxy = (
        cities.total_bounds
    )

    print(
        "EUROPE CITY EXTENT:",
        minx,
        miny,
        maxx,
        maxy,
    )

    lon_centres = snap_centres(
        minx - RESOLUTION,
        maxx + RESOLUTION,
        RESOLUTION,
    )

    lat_centres = snap_centres(
        miny - RESOLUTION,
        maxy + RESOLUTION,
        RESOLUTION,
    )

    half = RESOLUTION / 2.0

    rows = []

    cell_id = 0

    for lat in lat_centres:

        for lon in lon_centres:

            rows.append(
                {
                    "cell_id": cell_id,
                    "lat": float(lat),
                    "lon": float(lon),
                    "geometry": box(
                        lon - half,
                        lat - half,
                        lon + half,
                        lat + half,
                    ),
                }
            )

            cell_id += 1

    grid = gpd.GeoDataFrame(
        rows,
        geometry="geometry",
        crs="EPSG:4326",
    )

    print(
        "CANDIDATE ERA5 CELLS:",
        len(grid)
    )

    # -------------------------------------------------
    # Spatial filtering
    # -------------------------------------------------

    cities_area = cities.to_crs(
        AREA_CRS
    )

    grid_area = grid.to_crs(
        AREA_CRS
    )

    joined = gpd.sjoin(
        grid_area,
        cities_area[
            [
                "city_id",
                "geometry",
            ]
        ],
        how="inner",
        predicate="intersects",
    )

    required_ids = (
        joined["cell_id"]
        .unique()
    )

    required = grid[
        grid["cell_id"].isin(
            required_ids
        )
    ].copy()

    print(
        "REQUIRED ERA5 CELLS:",
        len(required)
    )

    # -------------------------------------------------
    # Save
    # -------------------------------------------------

    OUTPUT_GRID.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if OUTPUT_GRID.exists():
        OUTPUT_GRID.unlink()

    required.to_file(
        OUTPUT_GRID,
        layer="required_era5_cells",
        driver="GPKG",
    )

    required[
        [
            "cell_id",
            "lat",
            "lon",
        ]
    ].to_parquet(
        OUTPUT_TABLE,
        index=False,
    )

    print(
        "\nOUTPUT GRID:",
        OUTPUT_GRID
    )

    print(
        "OUTPUT TABLE:",
        OUTPUT_TABLE
    )

    print(
        "\nERA5 CELL REQUIREMENTS: PASS"
    )


if __name__ == "__main__":
    main()