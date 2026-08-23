from pathlib import Path
import json
import shutil

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

CONFIG_FILE = (
    PHASE2_ROOT
    / "config"
    / "phase2_scope.json"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "config"
)


SEARCH_ROOT = (
    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
)


def find_column(
    columns,
    candidates,
):

    lower_map = {
        column.lower():
            column
        for column in columns
    }


    for candidate in candidates:

        if candidate in lower_map:

            return lower_map[
                candidate
            ]


    return None


def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2 SPATIAL INPUT FREEZE")
    print("=" * 80)


    if not SEARCH_ROOT.exists():

        raise FileNotFoundError(
            SEARCH_ROOT
        )


    valid_candidates = []


    for path in SEARCH_ROOT.rglob(
        "*.parquet"
    ):

        try:

            frame = pd.read_parquet(
                path
            )

        except Exception:

            continue


        columns = list(
            frame.columns
        )


        city_col = find_column(
            columns,
            [
                "city_id",
                "id_uc_g0",
            ],
        )


        weight_col = find_column(
            columns,
            [
                "weight",
                "area_weight",
                "overlap_weight",
                "spatial_weight",
            ],
        )


        lat_col = find_column(
            columns,
            [
                "cell_lat",
                "lat_key",
                "grid_lat",
            ],
        )


        lon_col = find_column(
            columns,
            [
                "cell_lon",
                "lon_key",
                "grid_lon",
            ],
        )


        if all(
            [
                city_col,
                weight_col,
                lat_col,
                lon_col,
            ]
        ):

            valid_candidates.append(
                {
                    "path":
                        path,

                    "frame":
                        frame,

                    "city_col":
                        city_col,

                    "weight_col":
                        weight_col,

                    "lat_col":
                        lat_col,

                    "lon_col":
                        lon_col,
                }
            )


    if not valid_candidates:

        raise RuntimeError(
            "No valid Scope V2 city-to-ERA5 weight file found."
        )


    valid_candidates.sort(
        key=lambda row:
            (
                row[
                    "frame"
                ][
                    row[
                        "city_col"
                    ]
                ]
                .astype(str)
                .nunique(),
                len(
                    row[
                        "frame"
                    ]
                ),
            ),
        reverse=True,
    )


    selected = valid_candidates[
        0
    ]


    frame = selected[
        "frame"
    ].copy()


    city_col = selected[
        "city_col"
    ]

    weight_col = selected[
        "weight_col"
    ]

    lat_col = selected[
        "lat_col"
    ]

    lon_col = selected[
        "lon_col"
    ]


    frame[
        city_col
    ] = (
        frame[
            city_col
        ]
        .astype(str)
    )


    city_count = (
        frame[
            city_col
        ]
        .nunique()
    )


    required_cells = (
        frame[
            [
                lat_col,
                lon_col,
            ]
        ]
        .drop_duplicates()
        .shape[
            0
        ]
    )


    weight_sums = (
        frame
        .groupby(
            city_col
        )[
            weight_col
        ]
        .sum()
    )


    print("\nSELECTED SOURCE")
    print("-" * 80)

    print(
        selected[
            "path"
        ]
    )


    print(
        "\nCITY COUNT:",
        city_count,
    )

    print(
        "REQUIRED ERA5 CELLS:",
        required_cells,
    )

    print(
        "MIN WEIGHT SUM:",
        weight_sums.min(),
    )

    print(
        "MAX WEIGHT SUM:",
        weight_sums.max(),
    )


    if city_count != 1100:

        raise RuntimeError(
            f"Expected 1100 cities, found {city_count}."
        )


    if not (
        abs(
            weight_sums.min() -
            1.0
        ) < 1e-6
        and
        abs(
            weight_sums.max() -
            1.0
        ) < 1e-6
    ):

        raise RuntimeError(
            "Spatial weights do not sum to 1 within tolerance."
        )


    # --------------------------------------------------------
    # Standardise
    # --------------------------------------------------------

    standardised = (
        frame[
            [
                city_col,
                lat_col,
                lon_col,
                weight_col,
            ]
        ]
        .rename(
            columns={
                city_col:
                    "city_id",

                lat_col:
                    "cell_lat",

                lon_col:
                    "cell_lon",

                weight_col:
                    "weight",
            }
        )
        .copy()
    )


    standardised[
        "city_id"
    ] = (
        standardised[
            "city_id"
        ]
        .astype(str)
    )


    weights_output = (
        OUTPUT_DIR
        / "phase2_city_era5_weights.parquet"
    )


    cells_output = (
        OUTPUT_DIR
        / "phase2_required_era5_cells.parquet"
    )


    standardised.to_parquet(
        weights_output,
        index=False,
    )


    (
        standardised[
            [
                "cell_lat",
                "cell_lon",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "cell_lat",
                "cell_lon",
            ]
        )
        .to_parquet(
            cells_output,
            index=False,
        )
    )


    print("\nOUTPUT WEIGHTS:")
    print(
        weights_output
    )

    print("\nOUTPUT REQUIRED CELLS:")
    print(
        cells_output
    )


    print("\n" + "=" * 80)
    print("PHASE 2 SPATIAL INPUT FREEZE: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()