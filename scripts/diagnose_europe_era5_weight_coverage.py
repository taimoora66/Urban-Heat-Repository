"""
ORBIDENSE
European Heat Research Platform

DIAGNOSTIC
ERA5 DOWNLOAD DOMAIN vs EXISTING CITY-GRID WEIGHTS

Purpose
-------
Determine whether every ERA5 grid cell referenced by the
existing validated city-weight table exists inside the
downloaded ERA5 air-temperature domain.

The script reports:

- required weighted cell count
- downloaded ERA5 cell count
- required latitude / longitude extent
- downloaded latitude / longitude extent
- missing weighted cells
- cities affected
- recommended corrected CDS bounding box

No files are modified.
"""

from pathlib import Path
import math

import pandas as pd
import xarray as xr


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


WEIGHTS_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe"
    / "spatial"
    / "europe_city_era5_weights.parquet"
)


ERA5_FILE = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
    / "era5_t2m_europe_2024_06.nc"
)


# ============================================================
# SETTINGS
# ============================================================

GRID_STEP = 0.25

ROUND_DECIMALS = 6


# ============================================================
# HELPERS
# ============================================================

def floor_to_grid(value: float) -> float:
    """
    Round downward to the nearest ERA5 0.25 degree coordinate.
    """

    return (
        math.floor(
            value / GRID_STEP
        )
        *
        GRID_STEP
    )


def ceil_to_grid(value: float) -> float:
    """
    Round upward to the nearest ERA5 0.25 degree coordinate.
    """

    return (
        math.ceil(
            value / GRID_STEP
        )
        *
        GRID_STEP
    )


# ============================================================
# READ WEIGHTS
# ============================================================

print()
print("=" * 76)
print("ORBIDENSE")
print("ERA5 WEIGHT-COVERAGE DIAGNOSTIC")
print("=" * 76)
print()

if not WEIGHTS_FILE.exists():
    raise FileNotFoundError(
        f"Missing weights file:\n{WEIGHTS_FILE}"
    )

if not ERA5_FILE.exists():
    raise FileNotFoundError(
        f"Missing ERA5 file:\n{ERA5_FILE}"
    )


weights = pd.read_parquet(
    WEIGHTS_FILE
)


required_columns = {
    "city_id",
    "cell_lat",
    "cell_lon",
}


missing_columns = (
    required_columns
    -
    set(
        weights.columns
    )
)


if missing_columns:

    raise RuntimeError(
        "Weights table is missing required columns: "
        +
        ", ".join(
            sorted(
                missing_columns
            )
        )
    )


print("WEIGHTS FILE:")
print(WEIGHTS_FILE)
print()

print(
    "WEIGHT ROWS:",
    f"{len(weights):,}",
)

print(
    "UNIQUE CITIES:",
    f"{weights['city_id'].nunique():,}",
)


# ============================================================
# REQUIRED ERA5 CELLS
# ============================================================

required_cells = (
    weights[
        [
            "cell_lat",
            "cell_lon",
        ]
    ]
    .drop_duplicates()
    .copy()
)


required_cells[
    "lat_key"
] = required_cells[
    "cell_lat"
].round(
    ROUND_DECIMALS
)


required_cells[
    "lon_key"
] = required_cells[
    "cell_lon"
].round(
    ROUND_DECIMALS
)


required_cells = (
    required_cells[
        [
            "lat_key",
            "lon_key",
        ]
    ]
    .drop_duplicates()
)


print(
    "REQUIRED UNIQUE ERA5 CELLS:",
    f"{len(required_cells):,}",
)


required_lat_min = float(
    required_cells[
        "lat_key"
    ].min()
)

required_lat_max = float(
    required_cells[
        "lat_key"
    ].max()
)

required_lon_min = float(
    required_cells[
        "lon_key"
    ].min()
)

required_lon_max = float(
    required_cells[
        "lon_key"
    ].max()
)


print()
print("-" * 76)
print("REQUIRED WEIGHT DOMAIN")
print("-" * 76)

print(
    "LAT MIN:",
    required_lat_min,
)

print(
    "LAT MAX:",
    required_lat_max,
)

print(
    "LON MIN:",
    required_lon_min,
)

print(
    "LON MAX:",
    required_lon_max,
)


# ============================================================
# READ DOWNLOADED ERA5 GRID
# ============================================================

print()
print("-" * 76)
print("DOWNLOADED ERA5 DOMAIN")
print("-" * 76)


ds = xr.open_dataset(
    ERA5_FILE
)


latitude_name = (
    "latitude"
    if "latitude" in ds.coords
    else "lat"
)


longitude_name = (
    "longitude"
    if "longitude" in ds.coords
    else "lon"
)


latitudes = (
    ds[
        latitude_name
    ]
    .values
)


longitudes = (
    ds[
        longitude_name
    ]
    .values
)


downloaded_cells = pd.MultiIndex.from_product(
    [
        [
            round(
                float(value),
                ROUND_DECIMALS,
            )
            for value in latitudes
        ],

        [
            round(
                float(value),
                ROUND_DECIMALS,
            )
            for value in longitudes
        ],
    ],
    names=[
        "lat_key",
        "lon_key",
    ],
).to_frame(
    index=False
)


print(
    "DOWNLOADED LAT COUNT:",
    len(
        latitudes
    ),
)

print(
    "DOWNLOADED LON COUNT:",
    len(
        longitudes
    ),
)

print(
    "DOWNLOADED GRID CELLS:",
    f"{len(downloaded_cells):,}",
)


download_lat_min = round(
    float(
        min(
            latitudes
        )
    ),
    ROUND_DECIMALS,
)

download_lat_max = round(
    float(
        max(
            latitudes
        )
    ),
    ROUND_DECIMALS,
)

download_lon_min = round(
    float(
        min(
            longitudes
        )
    ),
    ROUND_DECIMALS,
)

download_lon_max = round(
    float(
        max(
            longitudes
        )
    ),
    ROUND_DECIMALS,
)


print()
print(
    "ERA5 LAT MIN:",
    download_lat_min,
)

print(
    "ERA5 LAT MAX:",
    download_lat_max,
)

print(
    "ERA5 LON MIN:",
    download_lon_min,
)

print(
    "ERA5 LON MAX:",
    download_lon_max,
)


ds.close()


# ============================================================
# FIND MISSING CELLS
# ============================================================

print()
print("-" * 76)
print("CELL COVERAGE")
print("-" * 76)


comparison = required_cells.merge(
    downloaded_cells.assign(
        downloaded=True
    ),
    on=[
        "lat_key",
        "lon_key",
    ],
    how="left",
)


missing_cells = comparison[
    comparison[
        "downloaded"
    ].isna()
][
    [
        "lat_key",
        "lon_key",
    ]
].copy()


matched_cells = (
    len(
        required_cells
    )
    -
    len(
        missing_cells
    )
)


print(
    "REQUIRED CELLS:",
    len(
        required_cells
    ),
)

print(
    "MATCHED CELLS:",
    matched_cells,
)

print(
    "MISSING CELLS:",
    len(
        missing_cells
    ),
)


coverage = (
    matched_cells
    /
    len(
        required_cells
    )
)


print(
    "CELL COVERAGE:",
    f"{coverage * 100:.4f}%",
)


# ============================================================
# AFFECTED CITIES
# ============================================================

affected_cities = pd.DataFrame()


if not missing_cells.empty:

    affected_cities = (
        weights
        .assign(
            lat_key=weights[
                "cell_lat"
            ].round(
                ROUND_DECIMALS
            ),

            lon_key=weights[
                "cell_lon"
            ].round(
                ROUND_DECIMALS
            ),
        )
        .merge(
            missing_cells,
            on=[
                "lat_key",
                "lon_key",
            ],
            how="inner",
        )
    )


    print()
    print("-" * 76)
    print("MISSING CELL SAMPLE")
    print("-" * 76)

    print(
        missing_cells
        .sort_values(
            [
                "lat_key",
                "lon_key",
            ]
        )
        .head(
            30
        )
        .to_string(
            index=False
        )
    )


    print()
    print(
        "AFFECTED CITIES:",
        affected_cities[
            "city_id"
        ].nunique(),
    )


    city_columns = [
        column
        for column in [
            "city_id",
            "city_name",
            "country",
            "cell_lat",
            "cell_lon",
        ]
        if column
        in affected_cities.columns
    ]


    print()
    print("-" * 76)
    print("AFFECTED CITY SAMPLE")
    print("-" * 76)

    print(
        affected_cities[
            city_columns
        ]
        .drop_duplicates()
        .head(
            30
        )
        .to_string(
            index=False
        )
    )


# ============================================================
# COMPUTE SAFE CORRECTED CDS DOMAIN
# ============================================================

print()
print("=" * 76)
print("RECOMMENDED CORRECTED ERA5 DOWNLOAD DOMAIN")
print("=" * 76)


# We add one 0.25 degree cell around the actual required
# weighted-cell footprint.

north = (
    ceil_to_grid(
        required_lat_max
    )
    +
    GRID_STEP
)

south = (
    floor_to_grid(
        required_lat_min
    )
    -
    GRID_STEP
)

west = (
    floor_to_grid(
        required_lon_min
    )
    -
    GRID_STEP
)

east = (
    ceil_to_grid(
        required_lon_max
    )
    +
    GRID_STEP
)


print()
print(
    "CDS AREA FORMAT:"
)

print(
    "[North, West, South, East]"
)

print()

print(
    [
        north,
        west,
        south,
        east,
    ]
)

print()

print(
    "NORTH:",
    north,
)

print(
    "WEST:",
    west,
)

print(
    "SOUTH:",
    south,
)

print(
    "EAST:",
    east,
)


# ============================================================
# FINAL STATUS
# ============================================================

print()
print("=" * 76)

if missing_cells.empty:

    print(
        "ALL REQUIRED ERA5 CELLS ARE PRESENT: PASS"
    )

else:

    print(
        "ERA5 DOWNLOAD DOMAIN IS INCOMPLETE: CONFIRMED"
    )

    print()
    print(
        "DO NOT CHANGE THE CITY WEIGHTS."
    )

    print(
        "THE ERA5 DOWNLOAD DOMAIN MUST BE EXPANDED."
    )

print("=" * 76)