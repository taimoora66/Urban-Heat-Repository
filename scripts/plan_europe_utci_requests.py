from pathlib import Path
import json

import pandas as pd


# =========================================================
# CONFIGURATION
# =========================================================

INPUT_FILE = Path(
    r"work\interim\world\europe_required_era5_cells.parquet"
)

OUTPUT_DIR = Path(
    r"work\metadata\requests\europe_utci_2024_jja"
)

OUTPUT_PLAN = OUTPUT_DIR / "request_plan.json"

OUTPUT_TABLE = OUTPUT_DIR / "request_plan.csv"


# ERA5-HEAT native grid
RESOLUTION = 0.25

# CDS time-series product allows small area retrieval.
# We deliberately use 2.5° tiles rather than pushing
# right to the maximum size.
TILE_SIZE = 2.5

START_DATE = "2024-06-01"
END_DATE = "2024-08-31"

DATASET = "derived-utci-historical-timeseries"


# =========================================================
# TILE INDEX
# =========================================================

def tile_index(value, tile_size):

    return int(
        value // tile_size
    )


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=========================================="
    )

    print(
        "EUROPE ERA5-HEAT REQUEST PLANNER"
    )

    print(
        "=========================================="
    )


    # -----------------------------------------------------
    # READ REQUIRED CELLS
    # -----------------------------------------------------

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Required-cell file not found: "
            f"{INPUT_FILE}"
        )

    cells = pd.read_parquet(
        INPUT_FILE
    )

    print(
        "\nREQUIRED ERA5 CELLS:",
        len(cells)
    )


    required_columns = {
        "cell_id",
        "lat",
        "lon",
    }

    missing_columns = (
        required_columns
        - set(cells.columns)
    )

    if missing_columns:

        raise RuntimeError(
            "Missing required columns: "
            f"{sorted(missing_columns)}"
        )


    # -----------------------------------------------------
    # ASSIGN CELLS TO SPATIAL TILES
    # -----------------------------------------------------

    cells["tile_x"] = cells["lon"].apply(
        lambda value:
            tile_index(
                value,
                TILE_SIZE
            )
    )

    cells["tile_y"] = cells["lat"].apply(
        lambda value:
            tile_index(
                value,
                TILE_SIZE
            )
    )

    cells["tile_id"] = (
        cells["tile_x"].astype(str)
        + "_"
        + cells["tile_y"].astype(str)
    )


    # -----------------------------------------------------
    # BUILD REQUESTS
    # -----------------------------------------------------

    requests = []

    grouped = cells.groupby(
        "tile_id"
    )

    for number, (
        tile_id,
        group,
    ) in enumerate(
        grouped,
        start=1,
    ):

        west = float(
            group["lon"].min()
        )

        east = float(
            group["lon"].max()
        )

        south = float(
            group["lat"].min()
        )

        north = float(
            group["lat"].max()
        )


        # Add half a grid-cell around cell centres.
        half = (
            RESOLUTION / 2
        )

        west -= half
        east += half
        south -= half
        north += half


        request_id = (
            f"eu_utci_2024_jja_"
            f"{number:04d}"
        )


        record = {

            "request_id":
                request_id,

            "tile_id":
                tile_id,

            "number_of_required_cells":
                int(len(group)),

            "west":
                west,

            "east":
                east,

            "south":
                south,

            "north":
                north,

            "start_date":
                START_DATE,

            "end_date":
                END_DATE,

            "dataset":
                DATASET,

            "variable":
                "universal_thermal_climate_index",

            "data_format":
                "netcdf",
        }

        requests.append(
            record
        )


    request_df = pd.DataFrame(
        requests
    )


    # -----------------------------------------------------
    # QA
    # -----------------------------------------------------

    print(
        "REQUEST TILES:",
        len(request_df)
    )

    print(
        "TOTAL CELLS IN PLAN:",
        request_df[
            "number_of_required_cells"
        ].sum()
    )


    max_width = (
        request_df["east"]
        - request_df["west"]
    ).max()

    max_height = (
        request_df["north"]
        - request_df["south"]
    ).max()


    print(
        "\nMAX TILE WIDTH:",
        max_width,
        "degrees"
    )

    print(
        "MAX TILE HEIGHT:",
        max_height,
        "degrees"
    )


    if max_width > 3.0:

        raise RuntimeError(
            "A request exceeds "
            "3 degrees longitude."
        )

    if max_height > 3.0:

        raise RuntimeError(
            "A request exceeds "
            "3 degrees latitude."
        )


    planned_cells = int(
        request_df[
            "number_of_required_cells"
        ].sum()
    )


    if planned_cells != len(cells):

        raise RuntimeError(
            "Request plan cell-count "
            "reconciliation failed."
        )


    # -----------------------------------------------------
    # SAVE REQUEST PLAN
    # -----------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    request_df.to_csv(
        OUTPUT_TABLE,
        index=False,
    )


    manifest = {

        "project":
            "ORBIDENSE World Heat Observatory",

        "stage":
            "Europe UTCI Summer 2024",

        "dataset":
            DATASET,

        "variable":
            "universal_thermal_climate_index",

        "period": {
            "start":
                START_DATE,

            "end":
                END_DATE,
        },

        "native_resolution_degrees":
            RESOLUTION,

        "tile_size_degrees":
            TILE_SIZE,

        "required_cells":
            int(
                len(cells)
            ),

        "number_of_requests":
            int(
                len(request_df)
            ),

        "request_table":
            str(
                OUTPUT_TABLE
            ),

        "requests":
            requests,
    }


    with OUTPUT_PLAN.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
        )


    # -----------------------------------------------------
    # REPORT DISTRIBUTION
    # -----------------------------------------------------

    print(
        "\nCELLS PER REQUEST"
    )

    print(
        "-----------------"
    )


    print(
        request_df[
            "number_of_required_cells"
        ].describe()
    )


    print(
        "\nTOP 10 LARGEST REQUESTS"
    )

    print(
        "-----------------------"
    )


    print(
        request_df[
            [
                "request_id",
                "number_of_required_cells",
                "west",
                "east",
                "south",
                "north",
            ]
        ]
        .sort_values(
            "number_of_required_cells",
            ascending=False,
        )
        .head(10)
        .to_string(
            index=False
        )
    )


    # -----------------------------------------------------
    # FINAL
    # -----------------------------------------------------

    print(
        "\nOUTPUT TABLE:"
    )

    print(
        OUTPUT_TABLE
    )

    print(
        "\nOUTPUT MANIFEST:"
    )

    print(
        OUTPUT_PLAN
    )

    print(
        "\nEUROPE REQUEST PLAN: PASS"
    )


if __name__ == "__main__":

    main()