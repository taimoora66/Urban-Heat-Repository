"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
ERA5 WEIGHTS + REQUIRED CELL AUDIT

Purpose
-------
1. Read the corrected Europe Scope V2 urban-centre universe.
2. Filter the existing validated city-to-ERA5 weight table.
3. Validate weight completeness for every retained city.
4. Determine the exact ERA5 cells required by Scope V2.
5. Compare those cells with the ERA5 air-temperature domain
   already downloaded for JJA 2024.
6. Identify ONLY the additional ERA5 cells that still need
   to be downloaded.
7. Automatically create supplemental CDS bounding boxes.

Important
---------
- Existing release v0.1 is NOT modified.
- Existing original spatial weights are NOT modified.
- Existing ERA5 downloads are NOT modified.
- No data are downloaded by this script.

Outputs
-------
work/processed/europe_scope_v2/spatial/
    europe_city_era5_weights_scope_v2.parquet
    europe_required_era5_cells_scope_v2.csv
    europe_missing_era5_cells_scope_v2.csv
    europe_missing_era5_affected_cities_scope_v2.csv

work/metadata/requests/europe_air_temperature_2024_jja_scope_v2/
    supplemental_regions.json
"""

from __future__ import annotations

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# INPUTS
# ============================================================

SCOPE_V2_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)

ORIGINAL_WEIGHTS_FILE = (
    ROOT
    / "work"
    / "processed"
    / "europe"
    / "spatial"
    / "europe_city_era5_weights.parquet"
)

CURRENT_ERA5_FILE = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
    / "era5_t2m_europe_2024_06.nc"
)


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

SPATIAL_OUTPUT_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "spatial"
)

REQUEST_OUTPUT_DIR = (
    ROOT
    / "work"
    / "metadata"
    / "requests"
    / "europe_air_temperature_2024_jja_scope_v2"
)

SPATIAL_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REQUEST_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# OUTPUT FILES
# ============================================================

FILTERED_WEIGHTS_OUTPUT = (
    SPATIAL_OUTPUT_DIR
    / "europe_city_era5_weights_scope_v2.parquet"
)

REQUIRED_CELLS_OUTPUT = (
    SPATIAL_OUTPUT_DIR
    / "europe_required_era5_cells_scope_v2.csv"
)

MISSING_CELLS_OUTPUT = (
    SPATIAL_OUTPUT_DIR
    / "europe_missing_era5_cells_scope_v2.csv"
)

AFFECTED_CITIES_OUTPUT = (
    SPATIAL_OUTPUT_DIR
    / "europe_missing_era5_affected_cities_scope_v2.csv"
)

SUPPLEMENTAL_REGIONS_OUTPUT = (
    REQUEST_OUTPUT_DIR
    / "supplemental_regions.json"
)


# ============================================================
# GRID SETTINGS
# ============================================================

GRID_STEP = 0.25

ROUND_DECIMALS = 6


# ============================================================
# HELPERS
# ============================================================

def floor_grid(value: float) -> float:
    """
    Floor coordinate to ERA5 0.25-degree grid.
    """

    return (
        math.floor(
            value / GRID_STEP
        )
        *
        GRID_STEP
    )


def ceil_grid(value: float) -> float:
    """
    Ceil coordinate to ERA5 0.25-degree grid.
    """

    return (
        math.ceil(
            value / GRID_STEP
        )
        *
        GRID_STEP
    )


def safe_area(
    cells: pd.DataFrame,
) -> list[float] | None:
    """
    Return CDS-style region:
    [North, West, South, East]

    Adds one ERA5 grid cell of padding.
    """

    if cells.empty:
        return None

    north = (
        ceil_grid(
            float(
                cells["lat_key"].max()
            )
        )
        +
        GRID_STEP
    )

    south = (
        floor_grid(
            float(
                cells["lat_key"].min()
            )
        )
        -
        GRID_STEP
    )

    west = (
        floor_grid(
            float(
                cells["lon_key"].min()
            )
        )
        -
        GRID_STEP
    )

    east = (
        ceil_grid(
            float(
                cells["lon_key"].max()
            )
        )
        +
        GRID_STEP
    )

    return [
        round(north, 6),
        round(west, 6),
        round(south, 6),
        round(east, 6),
    ]


def find_coordinate(
    dataset: xr.Dataset,
    candidates: list[str],
) -> str:

    for name in candidates:

        if name in dataset.coords:
            return name

        if name in dataset.dims:
            return name

    raise RuntimeError(
        "Coordinate not found. "
        f"Candidates: {candidates}"
    )


# ============================================================
# HEADER
# ============================================================

print()
print("=" * 80)
print("ORBIDENSE")
print("EUROPE SCOPE V2 — ERA5 REQUIREMENTS")
print("=" * 80)


# ============================================================
# INPUT CHECK
# ============================================================

for path in [
    SCOPE_V2_FILE,
    ORIGINAL_WEIGHTS_FILE,
    CURRENT_ERA5_FILE,
]:

    if not path.exists():

        raise FileNotFoundError(
            f"Required input missing:\n{path}"
        )


# ============================================================
# READ SCOPE V2
# ============================================================

print()
print("-" * 80)
print("1. READING EUROPE SCOPE V2")
print("-" * 80)

scope = pd.read_parquet(
    SCOPE_V2_FILE
)

if "city_id" not in scope.columns:

    raise RuntimeError(
        "Scope V2 has no city_id column."
    )

scope["city_id"] = (
    scope["city_id"]
    .astype(str)
)

scope_city_ids = set(
    scope["city_id"]
)

print(
    "SCOPE V2 CITIES:",
    f"{len(scope_city_ids):,}",
)


# ============================================================
# READ ORIGINAL WEIGHTS
# ============================================================

print()
print("-" * 80)
print("2. READING ORIGINAL VALIDATED ERA5 WEIGHTS")
print("-" * 80)

weights = pd.read_parquet(
    ORIGINAL_WEIGHTS_FILE
)

required_weight_columns = {
    "city_id",
    "cell_lat",
    "cell_lon",
    "weight",
}

missing_columns = (
    required_weight_columns
    -
    set(weights.columns)
)

if missing_columns:

    raise RuntimeError(
        "Weight table missing columns: "
        +
        ", ".join(
            sorted(missing_columns)
        )
    )

weights["city_id"] = (
    weights["city_id"]
    .astype(str)
)

print(
    "ORIGINAL WEIGHT ROWS:",
    f"{len(weights):,}",
)

print(
    "ORIGINAL CITIES:",
    f"{weights['city_id'].nunique():,}",
)

print(
    "ORIGINAL CELLS:",
    f"{weights[['cell_lat','cell_lon']].drop_duplicates().shape[0]:,}",
)


# ============================================================
# FILTER WEIGHTS TO SCOPE V2
# ============================================================

print()
print("-" * 80)
print("3. FILTERING WEIGHTS TO SCOPE V2")
print("-" * 80)

weights_v2 = (
    weights[
        weights["city_id"].isin(
            scope_city_ids
        )
    ]
    .copy()
)

print(
    "SCOPE V2 WEIGHT ROWS:",
    f"{len(weights_v2):,}",
)

print(
    "SCOPE V2 WEIGHT CITIES:",
    f"{weights_v2['city_id'].nunique():,}",
)

if (
    weights_v2["city_id"].nunique()
    !=
    len(scope_city_ids)
):

    missing_weight_city_ids = sorted(
        scope_city_ids
        -
        set(
            weights_v2["city_id"]
        )
    )

    raise RuntimeError(
        "Some Scope V2 cities have no spatial weights. "
        f"Missing IDs: {missing_weight_city_ids[:20]}"
    )


# ============================================================
# VALIDATE WEIGHT SUMS
# ============================================================

print()
print("-" * 80)
print("4. VALIDATING CITY WEIGHT SUMS")
print("-" * 80)

weight_sums = (
    weights_v2
    .groupby("city_id")["weight"]
    .sum()
)

minimum_weight_sum = float(
    weight_sums.min()
)

maximum_weight_sum = float(
    weight_sums.max()
)

print(
    "MIN WEIGHT SUM:",
    minimum_weight_sum,
)

print(
    "MAX WEIGHT SUM:",
    maximum_weight_sum,
)

bad_weight_sums = (
    ~np.isclose(
        weight_sums.to_numpy(),
        1.0,
        atol=1e-9,
    )
)

bad_weight_count = int(
    bad_weight_sums.sum()
)

print(
    "INVALID CITY WEIGHT SUMS:",
    bad_weight_count,
)

if bad_weight_count > 0:

    raise RuntimeError(
        "Scope V2 contains invalid city spatial weights."
    )


# ============================================================
# WRITE FILTERED WEIGHTS
# ============================================================

weights_v2.to_parquet(
    FILTERED_WEIGHTS_OUTPUT,
    index=False,
)

print()
print(
    "FILTERED WEIGHTS OUTPUT:"
)

print(
    FILTERED_WEIGHTS_OUTPUT
)


# ============================================================
# REQUIRED CELLS
# ============================================================

print()
print("-" * 80)
print("5. BUILDING SCOPE V2 REQUIRED ERA5 CELL SET")
print("-" * 80)

required_cells = (
    weights_v2[
        [
            "cell_lat",
            "cell_lon",
        ]
    ]
    .drop_duplicates()
    .copy()
)

required_cells["lat_key"] = (
    required_cells["cell_lat"]
    .round(ROUND_DECIMALS)
)

required_cells["lon_key"] = (
    required_cells["cell_lon"]
    .round(ROUND_DECIMALS)
)

required_cells = (
    required_cells[
        [
            "lat_key",
            "lon_key",
        ]
    ]
    .drop_duplicates()
    .sort_values(
        [
            "lat_key",
            "lon_key",
        ]
    )
    .reset_index(drop=True)
)

print(
    "REQUIRED UNIQUE ERA5 CELLS:",
    f"{len(required_cells):,}",
)

print(
    "REQUIRED LAT MIN/MAX:",
    required_cells["lat_key"].min(),
    "/",
    required_cells["lat_key"].max(),
)

print(
    "REQUIRED LON MIN/MAX:",
    required_cells["lon_key"].min(),
    "/",
    required_cells["lon_key"].max(),
)

required_cells.to_csv(
    REQUIRED_CELLS_OUTPUT,
    index=False,
    encoding="utf-8",
)


# ============================================================
# READ CURRENT ERA5 DOMAIN
# ============================================================

print()
print("-" * 80)
print("6. READING CURRENT ERA5 DOWNLOAD DOMAIN")
print("-" * 80)

ds = xr.open_dataset(
    CURRENT_ERA5_FILE
)

lat_name = find_coordinate(
    ds,
    [
        "latitude",
        "lat",
    ],
)

lon_name = find_coordinate(
    ds,
    [
        "longitude",
        "lon",
    ],
)

latitudes = [
    round(
        float(value),
        ROUND_DECIMALS,
    )
    for value in ds[lat_name].values
]

longitudes = [
    round(
        float(value),
        ROUND_DECIMALS,
    )
    for value in ds[lon_name].values
]

print(
    "CURRENT ERA5 LAT MIN/MAX:",
    min(latitudes),
    "/",
    max(latitudes),
)

print(
    "CURRENT ERA5 LON MIN/MAX:",
    min(longitudes),
    "/",
    max(longitudes),
)

print(
    "CURRENT LAT COUNT:",
    len(latitudes),
)

print(
    "CURRENT LON COUNT:",
    len(longitudes),
)

downloaded_cells = (
    pd.MultiIndex.from_product(
        [
            latitudes,
            longitudes,
        ],
        names=[
            "lat_key",
            "lon_key",
        ],
    )
    .to_frame(index=False)
)

ds.close()


# ============================================================
# COMPARE REQUIRED VS DOWNLOADED
# ============================================================

print()
print("-" * 80)
print("7. COMPARING REQUIRED AND DOWNLOADED CELLS")
print("-" * 80)

coverage = required_cells.merge(
    downloaded_cells.assign(
        available=True
    ),
    on=[
        "lat_key",
        "lon_key",
    ],
    how="left",
)

missing_cells = (
    coverage[
        coverage["available"].isna()
    ]
    [
        [
            "lat_key",
            "lon_key",
        ]
    ]
    .copy()
)

matched_count = (
    len(required_cells)
    -
    len(missing_cells)
)

coverage_fraction = (
    matched_count
    /
    len(required_cells)
)

print(
    "REQUIRED CELLS:",
    f"{len(required_cells):,}",
)

print(
    "ALREADY AVAILABLE:",
    f"{matched_count:,}",
)

print(
    "STILL MISSING:",
    f"{len(missing_cells):,}",
)

print(
    "CURRENT COVERAGE:",
    f"{coverage_fraction * 100:.4f}%",
)

missing_cells.to_csv(
    MISSING_CELLS_OUTPUT,
    index=False,
    encoding="utf-8",
)


# ============================================================
# IDENTIFY AFFECTED CITIES
# ============================================================

weights_keys = weights_v2.copy()

weights_keys["lat_key"] = (
    weights_keys["cell_lat"]
    .round(ROUND_DECIMALS)
)

weights_keys["lon_key"] = (
    weights_keys["cell_lon"]
    .round(ROUND_DECIMALS)
)

affected = weights_keys.merge(
    missing_cells,
    on=[
        "lat_key",
        "lon_key",
    ],
    how="inner",
)

affected_city_count = (
    affected["city_id"].nunique()
    if not affected.empty
    else 0
)

print(
    "AFFECTED CITIES:",
    affected_city_count,
)


# ============================================================
# ATTACH CITY NAMES
# ============================================================

metadata_columns = [
    column
    for column in [
        "city_id",
        "city_name",
        "country",
        "population_2025",
        "scope_latitude",
        "scope_longitude",
    ]
    if column in scope.columns
]

city_metadata = (
    scope[
        metadata_columns
    ]
    .drop_duplicates(
        subset=[
            "city_id"
        ]
    )
)

affected = affected.merge(
    city_metadata,
    on="city_id",
    how="left",
    suffixes=(
        "",
        "_scope",
    ),
)

affected_output_columns = [
    column
    for column in [
        "city_id",
        "city_name",
        "country",
        "cell_lat",
        "cell_lon",
        "weight",
        "population_2025",
        "scope_latitude",
        "scope_longitude",
    ]
    if column in affected.columns
]

affected[
    affected_output_columns
].to_csv(
    AFFECTED_CITIES_OUTPUT,
    index=False,
    encoding="utf-8",
)


# ============================================================
# CLASSIFY MISSING REGIONS
# ============================================================

print()
print("-" * 80)
print("8. CLASSIFYING SUPPLEMENTAL ERA5 REGIONS")
print("-" * 80)

current_north = max(
    latitudes
)

current_south = min(
    latitudes
)

current_west = min(
    longitudes
)

current_east = max(
    longitudes
)


def classify_missing(row):

    lat = row["lat_key"]
    lon = row["lon_key"]

    # Priority classification prevents duplicates.

    if lat < current_south:
        return "south"

    if lon > current_east:
        return "east"

    if lon < current_west:
        return "west"

    if lat > current_north:
        return "north"

    return "internal"


if not missing_cells.empty:

    missing_cells = missing_cells.copy()

    missing_cells[
        "supplement_region"
    ] = missing_cells.apply(
        classify_missing,
        axis=1,
    )

else:

    missing_cells[
        "supplement_region"
    ] = pd.Series(
        dtype=str
    )


region_counts = (
    missing_cells[
        "supplement_region"
    ]
    .value_counts()
)

print(
    region_counts.to_string()
    if not region_counts.empty
    else "NO SUPPLEMENTAL CELLS REQUIRED"
)


# ============================================================
# BUILD CDS SUPPLEMENTAL BOXES
# ============================================================

regions = {}

for region_name in [
    "south",
    "east",
    "west",
    "north",
    "internal",
]:

    region_cells = (
        missing_cells[
            missing_cells[
                "supplement_region"
            ]
            ==
            region_name
        ]
        .copy()
    )

    if region_cells.empty:
        continue

    regions[
        region_name
    ] = {
        "missing_cell_count":
            int(
                len(region_cells)
            ),

        "cds_area_north_west_south_east":
            safe_area(
                region_cells
            ),

        "cell_lat_min":
            float(
                region_cells[
                    "lat_key"
                ].min()
            ),

        "cell_lat_max":
            float(
                region_cells[
                    "lat_key"
                ].max()
            ),

        "cell_lon_min":
            float(
                region_cells[
                    "lon_key"
                ].min()
            ),

        "cell_lon_max":
            float(
                region_cells[
                    "lon_key"
                ].max()
            ),
    }


# ============================================================
# MANIFEST
# ============================================================

manifest = {

    "scope_version":
        "europe_scope_v2",

    "scope_city_count":
        int(
            len(scope_city_ids)
        ),

    "required_era5_cell_count":
        int(
            len(required_cells)
        ),

    "currently_available_cell_count":
        int(
            matched_count
        ),

    "missing_cell_count":
        int(
            len(missing_cells)
        ),

    "current_cell_coverage_fraction":
        float(
            coverage_fraction
        ),

    "affected_city_count":
        int(
            affected_city_count
        ),

    "current_download_domain": {
        "north":
            float(current_north),

        "west":
            float(current_west),

        "south":
            float(current_south),

        "east":
            float(current_east),
    },

    "supplemental_regions":
        regions,

    "note": (
        "Supplemental regions are derived from the exact "
        "Scope V2 ERA5 cell requirements. Existing JJA files "
        "should be retained and supplemented rather than "
        "redownloaded in full."
    ),
}


SUPPLEMENTAL_REGIONS_OUTPUT.write_text(
    json.dumps(
        manifest,
        indent=2,
    ),
    encoding="utf-8",
)


# ============================================================
# DISPLAY SUPPLEMENTAL REQUEST PLAN
# ============================================================

print()
print("=" * 80)
print("SUPPLEMENTAL ERA5 REQUEST PLAN")
print("=" * 80)

if not regions:

    print()
    print(
        "NO SUPPLEMENTAL DOWNLOAD IS REQUIRED."
    )

else:

    for name, info in regions.items():

        print()
        print(
            name.upper()
        )

        print(
            "MISSING CELLS:",
            info[
                "missing_cell_count"
            ],
        )

        print(
            "CDS AREA:",
            info[
                "cds_area_north_west_south_east"
            ],
        )

        print(
            "CELL LAT RANGE:",
            info[
                "cell_lat_min"
            ],
            "to",
            info[
                "cell_lat_max"
            ],
        )

        print(
            "CELL LON RANGE:",
            info[
                "cell_lon_min"
            ],
            "to",
            info[
                "cell_lon_max"
            ],
        )


# ============================================================
# OUTPUTS
# ============================================================

print()
print("=" * 80)
print("OUTPUTS")
print("=" * 80)

print()
print(
    "FILTERED WEIGHTS:"
)
print(
    FILTERED_WEIGHTS_OUTPUT
)

print()
print(
    "REQUIRED CELLS:"
)
print(
    REQUIRED_CELLS_OUTPUT
)

print()
print(
    "MISSING CELLS:"
)
print(
    MISSING_CELLS_OUTPUT
)

print()
print(
    "AFFECTED CITIES:"
)
print(
    AFFECTED_CITIES_OUTPUT
)

print()
print(
    "SUPPLEMENTAL REGIONS:"
)
print(
    SUPPLEMENTAL_REGIONS_OUTPUT
)


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 80)

print(
    "EUROPE SCOPE V2 ERA5 REQUIREMENTS: PASS"
)

print("=" * 80)