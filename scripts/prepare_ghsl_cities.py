from pathlib import Path
import geopandas as gpd

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

INPUT = Path(
    r"work\raw\ghsl\GHS_UCDB_REGION_EUROPE_R2024A_V1_2"
    r"\GHS_UCDB_REGION_EUROPE_R2024A.gpkg"
)

OUTPUT_DIR = Path(r"work\boundaries")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_ALL_ITALY = OUTPUT_DIR / "ghsl_italy_urban_centres.gpkg"
OUTPUT_PILOT = OUTPUT_DIR / "ghsl_heat_pilot_urban_centres.gpkg"

# ---------------------------------------------------------
# GHSL LAYER
# ---------------------------------------------------------

LAYER = "GHSL_UCDB_THEME_GENERAL_CHARACTERISTICS_GLOBE_R2024A"

print("Reading GHSL Urban Centre Database...")
print("Input:", INPUT)

gdf = gpd.read_file(INPUT, layer=LAYER)

print("\nTOTAL EUROPEAN URBAN CENTRES:", len(gdf))
print("SOURCE CRS:", gdf.crs)

# ---------------------------------------------------------
# SELECT REQUIRED VARIABLES
# ---------------------------------------------------------

required = [
    "ID_UC_G0",
    "GC_UCN_MAI_2025",
    "GC_CNT_GAD_2025",
    "GC_UCA_KM2_2025",
    "GC_POP_TOT_2025",
    "geometry",
]

missing = [c for c in required if c not in gdf.columns]

if missing:
    raise ValueError(f"Missing required GHSL columns: {missing}")

gdf = gdf[required].copy()

gdf = gdf.rename(
    columns={
        "ID_UC_G0": "city_id",
        "GC_UCN_MAI_2025": "city_name",
        "GC_CNT_GAD_2025": "country",
        "GC_UCA_KM2_2025": "area_km2",
        "GC_POP_TOT_2025": "population_2025",
    }
)

# ---------------------------------------------------------
# FILTER ITALY
# ---------------------------------------------------------

italy = gdf[
    gdf["country"].astype(str).str.strip().str.casefold() == "italy"
].copy()

print("\nITALIAN URBAN CENTRES:", len(italy))

if italy.empty:
    raise RuntimeError("No Italian urban centres found.")

# ---------------------------------------------------------
# GEOMETRY VALIDATION
# ---------------------------------------------------------

print("Invalid geometries before repair:", (~italy.geometry.is_valid).sum())

italy["geometry"] = italy.geometry.make_valid()

italy = italy[
    italy.geometry.notna()
    & ~italy.geometry.is_empty
].copy()

print("Invalid geometries after repair:", (~italy.geometry.is_valid).sum())

# ---------------------------------------------------------
# REPROJECT TO WGS84
# ERA5 uses geographic longitude/latitude coordinates.
# ---------------------------------------------------------

italy = italy.to_crs("EPSG:4326")

print("OUTPUT CRS:", italy.crs)

# ---------------------------------------------------------
# BASIC DATA VALIDATION
# ---------------------------------------------------------

if italy["city_id"].duplicated().any():
    raise RuntimeError("Duplicate GHSL city IDs detected.")

if italy["city_name"].isna().any():
    print("WARNING: Some urban centres have missing city names.")

# ---------------------------------------------------------
# SAVE ALL ITALIAN URBAN CENTRES
# ---------------------------------------------------------

if OUTPUT_ALL_ITALY.exists():
    OUTPUT_ALL_ITALY.unlink()

italy.to_file(
    OUTPUT_ALL_ITALY,
    layer="italy_urban_centres",
    driver="GPKG",
)

print("\nALL-ITALY FILE WRITTEN:")
print(OUTPUT_ALL_ITALY)

# ---------------------------------------------------------
# PILOT DOMAIN
#
# IMPORTANT:
# This is NOT all Italy.
#
# Our current ERA5-HEAT download covers:
# latitude  = 43 to 47 N
# longitude = 6 to 14 E
#
# We therefore select urban centres intersecting the
# CURRENT HEAT-DATA DOMAIN.
# ---------------------------------------------------------

xmin = 6.0
xmax = 14.0
ymin = 43.0
ymax = 47.0

pilot = italy.cx[xmin:xmax, ymin:ymax].copy()

print("\nURBAN CENTRES INTERSECTING CURRENT ERA5 DOMAIN:", len(pilot))

if pilot.empty:
    raise RuntimeError(
        "No Italian urban centres intersect the current ERA5 domain."
    )

# ---------------------------------------------------------
# SAVE PILOT URBAN CENTRES
# ---------------------------------------------------------

if OUTPUT_PILOT.exists():
    OUTPUT_PILOT.unlink()

pilot.to_file(
    OUTPUT_PILOT,
    layer="heat_pilot_urban_centres",
    driver="GPKG",
)

print("\nPILOT FILE WRITTEN:")
print(OUTPUT_PILOT)

# ---------------------------------------------------------
# REPORT MAJOR CITIES PRESENT
# ---------------------------------------------------------

targets = [
    "Milano",
    "Milan",
    "Torino",
    "Turin",
    "Bologna",
    "Genova",
    "Genoa",
    "Venezia",
    "Venice",
    "Verona",
    "Padova",
    "Parma",
    "Brescia",
]

print("\nTARGET-CITY SEARCH")
print("------------------")

for target in targets:

    match = pilot[
        pilot["city_name"]
        .astype(str)
        .str.contains(target, case=False, na=False)
    ]

    if not match.empty:
        for _, row in match.iterrows():
            print(
                f"{target:10s} -> "
                f"{row['city_name']} | "
                f"ID={row['city_id']} | "
                f"POP={row['population_2025']:.0f}"
            )

# ---------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------

print("\nFIRST 20 PILOT URBAN CENTRES")
print("----------------------------")

print(
    pilot[
        [
            "city_id",
            "city_name",
            "population_2025",
            "area_km2",
        ]
    ]
    .sort_values("population_2025", ascending=False)
    .head(20)
    .to_string(index=False)
)

print("\nGHSL PREPARATION: PASS")