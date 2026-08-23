from pathlib import Path
import json
import math

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

CELLS_FILE = (
    PHASE2_ROOT
    / "config"
    / "phase2_required_era5_cells.parquet"
)

PLAN_FILE = (
    PHASE2_ROOT
    / "config"
    / "phase2_acquisition_plan.json"
)


START_YEAR = 1991
END_YEAR = 2025

MONTHS = [
    6,
    7,
    8,
]

PILOT_YEARS = [
    1991,
    2005,
    2020,
]


# Tile dimensions in degrees.
# This prevents requesting one enormous rectangle full of
# irrelevant ocean and non-city territory.

TILE_LAT_SIZE = 10.0
TILE_LON_SIZE = 10.0

GRID_STEP = 0.25


def floor_to_tile(
    value,
    size,
):

    return math.floor(
        value /
        size
    ) * size


def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2 HISTORICAL ACQUISITION PLAN")
    print("=" * 80)


    if not CELLS_FILE.exists():

        raise FileNotFoundError(
            f"Run Step 4 first:\n{CELLS_FILE}"
        )


    cells = pd.read_parquet(
        CELLS_FILE
    )


    print(
        "\nREQUIRED ERA5 CELLS:",
        len(cells),
    )


    cells[
        "tile_south"
    ] = (
        cells[
            "cell_lat"
        ]
        .apply(
            lambda value:
                floor_to_tile(
                    value,
                    TILE_LAT_SIZE,
                )
        )
    )


    cells[
        "tile_west"
    ] = (
        cells[
            "cell_lon"
        ]
        .apply(
            lambda value:
                floor_to_tile(
                    value,
                    TILE_LON_SIZE,
                )
        )
    )


    tiles = []


    grouped = cells.groupby(
        [
            "tile_south",
            "tile_west",
        ],
        sort=True,
    )


    for (
        index,
        (
            (
                tile_south,
                tile_west,
            ),
            group,
        )
    ) in enumerate(
        grouped,
        start=1,
    ):

        lat_min = (
            group[
                "cell_lat"
            ]
            .min()
        )

        lat_max = (
            group[
                "cell_lat"
            ]
            .max()
        )

        lon_min = (
            group[
                "cell_lon"
            ]
            .min()
        )

        lon_max = (
            group[
                "cell_lon"
            ]
            .max()
        )


        north = (
            lat_max +
            GRID_STEP /
            2
        )

        south = (
            lat_min -
            GRID_STEP /
            2
        )

        west = (
            lon_min -
            GRID_STEP /
            2
        )

        east = (
            lon_max +
            GRID_STEP /
            2
        )


        tiles.append(
            {
                "tile_id":
                    f"T{index:02d}",

                "north":
                    round(
                        float(north),
                        3,
                    ),

                "west":
                    round(
                        float(west),
                        3,
                    ),

                "south":
                    round(
                        float(south),
                        3,
                    ),

                "east":
                    round(
                        float(east),
                        3,
                    ),

                "required_cells":
                    int(
                        len(group)
                    ),
            }
        )


    full_years = list(
        range(
            START_YEAR,
            END_YEAR + 1,
        )
    )


    pilot_requests_per_dataset = (
        len(
            PILOT_YEARS
        )
        *
        len(
            MONTHS
        )
        *
        len(
            tiles
        )
    )


    full_requests_per_dataset = (
        len(
            full_years
        )
        *
        len(
            MONTHS
        )
        *
        len(
            tiles
        )
    )


    plan = {

        "analysis_years": {
            "start":
                START_YEAR,

            "end":
                END_YEAR,

            "count":
                len(
                    full_years
                ),
        },

        "pilot_years":
            PILOT_YEARS,

        "months":
            MONTHS,

        "required_cell_count":
            int(
                len(cells)
            ),

        "tile_strategy": {
            "latitude_size_degrees":
                TILE_LAT_SIZE,

            "longitude_size_degrees":
                TILE_LON_SIZE,

            "tile_count":
                len(
                    tiles
                ),

            "tiles":
                tiles,
        },

        "requests": {

            "pilot_per_dataset":
                pilot_requests_per_dataset,

            "pilot_total_utci_plus_t2m":
                pilot_requests_per_dataset
                *
                2,

            "full_per_dataset":
                full_requests_per_dataset,

            "full_total_utci_plus_t2m":
                full_requests_per_dataset
                *
                2,
        },
    }


    with PLAN_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            plan,
            file,
            indent=2,
        )


    print("\nTILES:", len(tiles))

    print(
        "PILOT YEARS:",
        PILOT_YEARS,
    )

    print(
        "MONTHS/YEAR:",
        len(MONTHS),
    )

    print(
        "\nPILOT REQUESTS PER DATASET:",
        pilot_requests_per_dataset,
    )

    print(
        "PILOT TOTAL REQUESTS:",
        pilot_requests_per_dataset
        *
        2,
    )

    print(
        "\nFULL REQUESTS PER DATASET:",
        full_requests_per_dataset,
    )

    print(
        "FULL UTCI + T2M REQUESTS:",
        full_requests_per_dataset
        *
        2,
    )


    print("\nTILE DEFINITIONS")
    print("-" * 80)


    for tile in tiles:

        print(
            tile
        )


    print("\nOUTPUT:")
    print(
        PLAN_FILE
    )


    print("\n" + "=" * 80)
    print("PHASE 2 ACQUISITION PLAN: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()