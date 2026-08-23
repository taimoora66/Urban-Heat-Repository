"""
ORBIDENSE
European Heat Research Platform

EUROPE GEOGRAPHIC SCOPE V2

Purpose
-------
Create a corrected European urban-centre universe for the
research platform.

Starting universe
-----------------
UN M49 Europe urban centres from release v0.1.

Correction
----------
UN M49 classifies the Russian Federation within Eastern Europe
as a whole. For this Europe-focused spatial analysis, Russian
urban centres east of 60 degrees E are excluded from the
operational study domain.

Other current UN-M49 Europe urban centres are retained,
including Madeira and Canary Islands.

IMPORTANT
---------
This script DOES NOT overwrite release v0.1.

Outputs
-------
work/processed/europe_scope_v2/
    europe_urban_centres_scope_v2.parquet
    europe_urban_centres_scope_v2.gpkg
    europe_scope_v2_excluded_cities.csv
    europe_scope_v2_summary.csv
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_GPKG = (
    ROOT
    / "work"
    / "releases"
    / "europe_utci_2024_v0_1"
    / "europe_urban_centres_final.gpkg"
)

OUTPUT_DIR = (
    ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_PARQUET = (
    OUTPUT_DIR
    / "europe_urban_centres_scope_v2.parquet"
)

OUTPUT_GPKG = (
    OUTPUT_DIR
    / "europe_urban_centres_scope_v2.gpkg"
)

EXCLUDED_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_excluded_cities.csv"
)

SUMMARY_CSV = (
    OUTPUT_DIR
    / "europe_scope_v2_summary.csv"
)


# ============================================================
# SETTINGS
# ============================================================

RUSSIA_EAST_LIMIT = 60.0


# ============================================================
# READ
# ============================================================

print()
print("=" * 78)
print("ORBIDENSE")
print("BUILD EUROPE GEOGRAPHIC SCOPE V2")
print("=" * 78)

if not INPUT_GPKG.exists():
    raise FileNotFoundError(
        f"Input GeoPackage not found:\n{INPUT_GPKG}"
    )

gdf = gpd.read_file(
    INPUT_GPKG
)

print()
print(
    "INPUT URBAN CENTRES:",
    f"{len(gdf):,}",
)

print(
    "INPUT CRS:",
    gdf.crs,
)


# ============================================================
# CRS
# ============================================================

if gdf.crs is None:

    raise RuntimeError(
        "Input GeoPackage has no CRS."
    )

gdf = gdf.to_crs(
    4326
)


# ============================================================
# REPRESENTATIVE POINT
# ============================================================

representative = (
    gdf.geometry
    .representative_point()
)

gdf[
    "scope_latitude"
] = representative.y

gdf[
    "scope_longitude"
] = representative.x


# ============================================================
# NORMALISE COUNTRY
# ============================================================

country_norm = (
    gdf[
        "country"
    ]
    .astype(str)
    .str.strip()
    .str.casefold()
)


# ============================================================
# SCOPE RULE
# ============================================================

is_russia = (
    country_norm
    ==
    "russia"
)

russia_far_east = (
    is_russia
    &
    (
        gdf[
            "scope_longitude"
        ]
        >
        RUSSIA_EAST_LIMIT
    )
)

gdf[
    "scope_v2_include"
] = ~russia_far_east


# ============================================================
# REASON
# ============================================================

gdf[
    "scope_v2_reason"
] = "UN M49 Europe retained"

gdf.loc[
    russia_far_east,
    "scope_v2_reason",
] = (
    "Excluded: Russian urban centre east of "
    "operational Europe boundary 60E"
)


# ============================================================
# SPLIT
# ============================================================

included = gdf[
    gdf[
        "scope_v2_include"
    ]
].copy()

excluded = gdf[
    ~gdf[
        "scope_v2_include"
    ]
].copy()


# ============================================================
# SUMMARY
# ============================================================

print()
print("-" * 78)
print("SCOPE RESULT")
print("-" * 78)

print(
    "ORIGINAL CITIES:",
    f"{len(gdf):,}",
)

print(
    "INCLUDED CITIES:",
    f"{len(included):,}",
)

print(
    "EXCLUDED CITIES:",
    f"{len(excluded):,}",
)

print()

if not excluded.empty:

    print(
        "EXCLUDED LONGITUDE MIN:",
        round(
            excluded[
                "scope_longitude"
            ].min(),
            4,
        ),
    )

    print(
        "EXCLUDED LONGITUDE MAX:",
        round(
            excluded[
                "scope_longitude"
            ].max(),
            4,
        ),
    )


# ============================================================
# EXCLUDED CITIES
# ============================================================

print()
print("-" * 78)
print("EXCLUDED CITIES")
print("-" * 78)

show_columns = [
    column
    for column in [
        "city_id",
        "city_name",
        "country",
        "scope_latitude",
        "scope_longitude",
        "population_2025",
        "scope_v2_reason",
    ]
    if column in excluded.columns
]

if excluded.empty:

    print(
        "NONE"
    )

else:

    print(
        excluded[
            show_columns
        ]
        .sort_values(
            "scope_longitude"
        )
        .to_string(
            index=False
        )
    )


# ============================================================
# SOUTHERN ISLAND CHECK
# ============================================================

print()
print("-" * 78)
print("SOUTHERN / ATLANTIC RETENTION CHECK")
print("-" * 78)

southern = included[
    included[
        "scope_latitude"
    ]
    <
    34
].copy()

southern_columns = [
    column
    for column in [
        "city_id",
        "city_name",
        "country",
        "scope_latitude",
        "scope_longitude",
    ]
    if column in southern.columns
]

print(
    southern[
        southern_columns
    ]
    .sort_values(
        [
            "country",
            "city_name",
        ]
    )
    .to_string(
        index=False
    )
)


# ============================================================
# WRITE GEOMETRY PRODUCTS
# ============================================================

included.to_file(
    OUTPUT_GPKG,
    driver="GPKG",
)

included.to_parquet(
    OUTPUT_PARQUET,
    index=False,
)


# ============================================================
# WRITE EXCLUSIONS
# ============================================================

excluded[
    show_columns
].to_csv(
    EXCLUDED_CSV,
    index=False,
    encoding="utf-8",
)


# ============================================================
# COUNTRY SUMMARY
# ============================================================

summary = (
    included
    .groupby(
        "country",
        dropna=False,
    )
    .size()
    .rename(
        "urban_centres"
    )
    .reset_index()
    .sort_values(
        [
            "urban_centres",
            "country",
        ],
        ascending=[
            False,
            True,
        ],
    )
)

summary.to_csv(
    SUMMARY_CSV,
    index=False,
    encoding="utf-8",
)


# ============================================================
# EXTENT
# ============================================================

print()
print("-" * 78)
print("CORRECTED DOMAIN EXTENT")
print("-" * 78)

print(
    "LAT MIN:",
    round(
        included[
            "scope_latitude"
        ].min(),
        4,
    ),
)

print(
    "LAT MAX:",
    round(
        included[
            "scope_latitude"
        ].max(),
        4,
    ),
)

print(
    "LON MIN:",
    round(
        included[
            "scope_longitude"
        ].min(),
        4,
    ),
)

print(
    "LON MAX:",
    round(
        included[
            "scope_longitude"
        ].max(),
        4,
    ),
)


# ============================================================
# OUTPUT
# ============================================================

print()
print("=" * 78)
print("OUTPUTS")
print("=" * 78)

print()
print(
    "PARQUET:"
)
print(
    OUTPUT_PARQUET
)

print()
print(
    "GPKG:"
)
print(
    OUTPUT_GPKG
)

print()
print(
    "EXCLUDED:"
)
print(
    EXCLUDED_CSV
)

print()
print(
    "COUNTRY SUMMARY:"
)
print(
    SUMMARY_CSV
)

print()
print(
    "ORIGINAL RELEASE v0.1 WAS NOT MODIFIED."
)

print()
print("=" * 78)
print(
    "EUROPE GEOGRAPHIC SCOPE V2: PASS"
)
print("=" * 78)