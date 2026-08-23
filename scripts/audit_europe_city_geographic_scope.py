"""
ORBIDENSE
European Heat Research Platform

EUROPE GEOGRAPHIC SCOPE AUDIT — GEOMETRY VERSION

Purpose
-------
Audit the current European urban-centre universe using the actual
urban-centre geometries stored in the release parquet.

This script DOES NOT modify any project data.

It:
1. reads the release urban-centre parquet;
2. converts WKB geometry bytes to Shapely geometry;
3. calculates representative-point coordinates;
4. audits geographic extent;
5. examines Russian cities separately;
6. identifies extreme east/west/north/south locations;
7. writes a CSV audit table for inspection.

Important
---------
This is diagnostic only. It does NOT decide the final Europe boundary.
"""

from pathlib import Path

import pandas as pd
from shapely import wkb


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT
    / "work"
    / "releases"
    / "europe_utci_2024_v0_1"
    / "europe_urban_centres_final.parquet"
)

OUTPUT_DIR = (
    ROOT
    / "work"
    / "qa"
    / "europe_scope"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT = (
    OUTPUT_DIR
    / "europe_city_geographic_scope_audit.csv"
)


# ============================================================
# LOAD
# ============================================================

if not INPUT.exists():

    raise FileNotFoundError(
        f"Input not found:\n{INPUT}"
    )


df = pd.read_parquet(INPUT)


print()
print("=" * 78)
print("ORBIDENSE")
print("EUROPE GEOGRAPHIC SCOPE AUDIT")
print("=" * 78)

print()
print("SOURCE:")
print(INPUT)

print()
print(
    "TOTAL CURRENT URBAN CENTRES:",
    f"{len(df):,}",
)

print()
print("COLUMNS:")
print(df.columns.tolist())


# ============================================================
# REQUIRED COLUMNS
# ============================================================

required = {
    "city_id",
    "city_name",
    "country",
    "geometry",
}

missing = required - set(df.columns)

if missing:

    raise RuntimeError(
        "Missing required columns: "
        + ", ".join(sorted(missing))
    )


# ============================================================
# CONVERT WKB GEOMETRY
# ============================================================

def decode_geometry(value):

    if value is None:
        return None

    if hasattr(value, "geom_type"):
        return value

    if isinstance(
        value,
        (bytes, bytearray, memoryview),
    ):

        return wkb.loads(
            bytes(value)
        )

    if isinstance(value, str):

        try:
            return wkb.loads(
                value,
                hex=True,
            )

        except Exception:
            pass

    raise TypeError(
        "Unsupported geometry value type: "
        f"{type(value)}"
    )


print()
print("DECODING GEOMETRIES...")

df["geometry_decoded"] = (
    df["geometry"]
    .apply(decode_geometry)
)


invalid_geometry = (
    df["geometry_decoded"]
    .isna()
    .sum()
)

print(
    "NULL / UNREADABLE GEOMETRIES:",
    invalid_geometry,
)


if invalid_geometry:

    raise RuntimeError(
        "Some geometries could not be decoded."
    )


# ============================================================
# REPRESENTATIVE POINT
# ============================================================
#
# representative_point() is deliberately used rather than
# blindly relying on polygon centroid. It guarantees that
# the resulting point lies within the geometry.
#
# For this geographic-scope audit either would generally work,
# but representative points are safer for irregular polygons.
# ============================================================

print(
    "CALCULATING REPRESENTATIVE POINTS..."
)

points = (
    df["geometry_decoded"]
    .apply(
        lambda geom:
        geom.representative_point()
    )
)

df["latitude"] = (
    points.apply(
        lambda point:
        float(point.y)
    )
)

df["longitude"] = (
    points.apply(
        lambda point:
        float(point.x)
    )
)


# ============================================================
# SANITY CHECK
# ============================================================

if not df["latitude"].between(
    -90,
    90,
).all():

    raise RuntimeError(
        "Latitude sanity check failed."
    )


if not df["longitude"].between(
    -180,
    180,
).all():

    raise RuntimeError(
        "Longitude sanity check failed."
    )


# ============================================================
# BASIC EXTENT
# ============================================================

print()
print("-" * 78)
print("CURRENT URBAN-CENTRE EXTENT")
print("-" * 78)

print(
    "LAT MIN:",
    round(
        df["latitude"].min(),
        4,
    ),
)

print(
    "LAT MAX:",
    round(
        df["latitude"].max(),
        4,
    ),
)

print(
    "LON MIN:",
    round(
        df["longitude"].min(),
        4,
    ),
)

print(
    "LON MAX:",
    round(
        df["longitude"].max(),
        4,
    ),
)


# ============================================================
# DISPLAY COLUMNS
# ============================================================

display_columns = [
    "city_id",
    "city_name",
    "country",
    "latitude",
    "longitude",
]

if "un_m49_subregion" in df.columns:
    display_columns.append(
        "un_m49_subregion"
    )

if "population_2025" in df.columns:
    display_columns.append(
        "population_2025"
    )


# ============================================================
# EASTERNMOST
# ============================================================

print()
print("-" * 78)
print("40 EASTERNMOST URBAN CENTRES")
print("-" * 78)

print(
    df
    .sort_values(
        "longitude",
        ascending=False,
    )
    [display_columns]
    .head(40)
    .to_string(
        index=False
    )
)


# ============================================================
# WESTERNMOST
# ============================================================

print()
print("-" * 78)
print("25 WESTERNMOST URBAN CENTRES")
print("-" * 78)

print(
    df
    .sort_values(
        "longitude",
        ascending=True,
    )
    [display_columns]
    .head(25)
    .to_string(
        index=False
    )
)


# ============================================================
# SOUTHERNMOST
# ============================================================

print()
print("-" * 78)
print("25 SOUTHERNMOST URBAN CENTRES")
print("-" * 78)

print(
    df
    .sort_values(
        "latitude",
        ascending=True,
    )
    [display_columns]
    .head(25)
    .to_string(
        index=False
    )
)


# ============================================================
# NORTHERNMOST
# ============================================================

print()
print("-" * 78)
print("25 NORTHERNMOST URBAN CENTRES")
print("-" * 78)

print(
    df
    .sort_values(
        "latitude",
        ascending=False,
    )
    [display_columns]
    .head(25)
    .to_string(
        index=False
    )
)


# ============================================================
# RUSSIA AUDIT
# ============================================================

country_norm = (
    df["country"]
    .astype(str)
    .str.strip()
    .str.casefold()
)

russia = df[
    country_norm.eq("russia")
].copy()


print()
print("=" * 78)
print("RUSSIA AUDIT")
print("=" * 78)

print(
    "RUSSIAN URBAN CENTRES:",
    f"{len(russia):,}",
)


if not russia.empty:

    print(
        "LATITUDE RANGE:",
        round(
            russia["latitude"].min(),
            4,
        ),
        "to",
        round(
            russia["latitude"].max(),
            4,
        ),
    )

    print(
        "LONGITUDE RANGE:",
        round(
            russia["longitude"].min(),
            4,
        ),
        "to",
        round(
            russia["longitude"].max(),
            4,
        ),
    )

    thresholds = [
        40,
        45,
        50,
        60,
        80,
        100,
        120,
    ]

    print()
    print("RUSSIAN CITIES BY EASTWARD THRESHOLD")

    for threshold in thresholds:

        count = int(
            (
                russia["longitude"]
                >
                threshold
            ).sum()
        )

        print(
            f"EAST OF {threshold:>3}°E:",
            count,
        )


# ============================================================
# GLOBAL LONGITUDE FLAGS
# ============================================================

df["east_of_45"] = (
    df["longitude"] > 45
)

df["east_of_50"] = (
    df["longitude"] > 50
)

df["east_of_60"] = (
    df["longitude"] > 60
)

df["east_of_80"] = (
    df["longitude"] > 80
)

df["east_of_100"] = (
    df["longitude"] > 100
)


# ============================================================
# LATITUDE FLAGS
# ============================================================

df["south_of_34"] = (
    df["latitude"] < 34
)

df["south_of_30"] = (
    df["latitude"] < 30
)

df["north_of_70"] = (
    df["latitude"] > 70
)


# ============================================================
# CURRENT ERA5 DOMAIN
# ============================================================

#
# Existing downloaded ERA5 domain:
#
# North = 72.5
# West  = -25.5
# South = 34.0
# East  = 45.5
#

ERA5_NORTH = 72.5
ERA5_WEST = -25.5
ERA5_SOUTH = 34.0
ERA5_EAST = 45.5


df["representative_point_inside_current_era5"] = (

    df["latitude"].between(
        ERA5_SOUTH,
        ERA5_NORTH,
    )

    &

    df["longitude"].between(
        ERA5_WEST,
        ERA5_EAST,
    )
)


outside = df[
    ~df[
        "representative_point_inside_current_era5"
    ]
].copy()


print()
print("=" * 78)
print("GEOGRAPHIC FLAGS")
print("=" * 78)

print(
    "CITIES EAST OF 45°E:",
    int(df["east_of_45"].sum()),
)

print(
    "CITIES EAST OF 50°E:",
    int(df["east_of_50"].sum()),
)

print(
    "CITIES EAST OF 60°E:",
    int(df["east_of_60"].sum()),
)

print(
    "CITIES EAST OF 80°E:",
    int(df["east_of_80"].sum()),
)

print(
    "CITIES EAST OF 100°E:",
    int(df["east_of_100"].sum()),
)

print()
print(
    "CITIES SOUTH OF 34°N:",
    int(df["south_of_34"].sum()),
)

print(
    "CITIES SOUTH OF 30°N:",
    int(df["south_of_30"].sum()),
)

print(
    "CITIES NORTH OF 70°N:",
    int(df["north_of_70"].sum()),
)

print()
print(
    "CITY REPRESENTATIVE POINTS OUTSIDE "
    "CURRENT ERA5 DOMAIN:",
    len(outside),
)


# ============================================================
# COUNTRIES OUTSIDE CURRENT DOMAIN
# ============================================================

if not outside.empty:

    print()
    print("-" * 78)
    print(
        "COUNTRIES WITH CITIES OUTSIDE "
        "CURRENT ERA5 DOMAIN"
    )
    print("-" * 78)

    country_counts = (
        outside
        .groupby("country")
        .size()
        .sort_values(
            ascending=False
        )
    )

    print(
        country_counts.to_string()
    )


# ============================================================
# FAR EAST SAMPLE
# ============================================================

far_east = df[
    df["longitude"] > 60
].copy()


if not far_east.empty:

    print()
    print("-" * 78)
    print("ALL URBAN CENTRES EAST OF 60°E")
    print("-" * 78)

    print(
        far_east
        .sort_values(
            "longitude"
        )
        [display_columns]
        .to_string(
            index=False
        )
    )


# ============================================================
# WRITE AUDIT CSV
# ============================================================

output_columns = [
    "city_id",
    "city_name",
    "country",
    "latitude",
    "longitude",
]

for column in [
    "area_km2",
    "population_2025",
    "un_m49_region",
    "un_m49_subregion",
    "scope_note",
    "east_of_45",
    "east_of_50",
    "east_of_60",
    "east_of_80",
    "east_of_100",
    "south_of_34",
    "south_of_30",
    "north_of_70",
    "representative_point_inside_current_era5",
]:

    if column in df.columns:
        output_columns.append(column)


df[
    output_columns
].to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8",
)


# ============================================================
# FINAL
# ============================================================

print()
print("=" * 78)
print("AUDIT OUTPUT")
print("=" * 78)

print(OUTPUT)

print()
print(
    "NO CITY RECORDS OR WEIGHTS WERE MODIFIED."
)

print(
    "DO NOT EXPAND ERA5 TO 159°E YET."
)

print(
    "NEXT STEP: DEFINE THE SCIENTIFIC "
    "GEOGRAPHIC EUROPE DOMAIN."
)

print()
print("=" * 78)
print(
    "EUROPE GEOGRAPHIC SCOPE AUDIT: PASS"
)
print("=" * 78)