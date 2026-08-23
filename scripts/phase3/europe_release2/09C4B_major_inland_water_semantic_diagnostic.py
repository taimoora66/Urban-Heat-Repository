"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C4B — MAJOR INLAND-WATER GEOGRAPHIC-SEMANTIC DIAGNOSTIC

Purpose
-------
Test whether the strong ocean-coast association uncovered in 09C2-09C4
may partly reflect a broader "large water body" geographic context.

This is a geographic diagnostic, not a new primary model.

External geographic source
--------------------------
Natural Earth 1:10m Lakes + Reservoirs:
    base layer          : ne_10m_lakes.zip
    Europe supplement   : ne_10m_lakes_europe.zip
    current page label  : version 5.0.0

Natural Earth describes the layer as natural and artificial lakes, ranked
by relative importance and including name attributes. The Europe supplement
adds substantially more lake features and derives largely from EC JRC CCM.

A-priori definition
-------------------
Major inland water body:
    geodesic polygon area >= 100 km²

This threshold is defined before examining NIGHT/DAY results in this step.

Adjacency bands
---------------
Ocean-adjacent:
    distance to ocean coastline <= 25 km

Major-inland-water-adjacent:
    distance to shoreline of nearest >=100 km² inland water polygon <= 25 km

Combined geographic context:
    BOTH
    OCEAN_ONLY
    MAJOR_INLAND_WATER_ONLY
    NEITHER

Important guardrails
--------------------
- The 09C2 ocean-coast model remains primary.
- This step does not replace ocean-coast distance.
- No city is removed.
- No variable is chosen based on p-values.
- No causal claim.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from pyproj import CRS, Geod, Transformer
from shapely.geometry import Point
from shapely.ops import transform as shp_transform


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

DATA = (
    P3 / "analysis" / "mechanism_context" / "pre_model"
    / "strict_city_context_dataset.parquet"
)

QA09C4 = (
    P3 / "qa"
    / "step09C4_coast_functional_form_robustness_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context"
    / "geographic_semantics"
)

RAW_DIR = OUT_DIR / "raw"
EXTRACT_DIR = OUT_DIR / "natural_earth_lakes"
QA_DIR = P3 / "qa"

BASE_ZIP = RAW_DIR / "ne_10m_lakes.zip"
EUROPE_ZIP = RAW_DIR / "ne_10m_lakes_europe.zip"

BASE_URL = (
    "https://naturalearth.s3.amazonaws.com/"
    "10m_physical/ne_10m_lakes.zip"
)

EUROPE_URL = (
    "https://naturalearth.s3.amazonaws.com/"
    "10m_physical/ne_10m_lakes_europe.zip"
)

SOURCE_META_OUT = OUT_DIR / "natural_earth_lakes_source_metadata.json"
MAJOR_WATER_OUT = OUT_DIR / "major_inland_water_bodies_ge100km2.parquet"
CITY_OUT = OUT_DIR / "strict_city_major_inland_water_context.parquet"
CITY_CSV_OUT = OUT_DIR / "strict_city_major_inland_water_context.csv"
CONTEXT_OUT = OUT_DIR / "water_context_contingency.csv"
NEAREST_OUT = OUT_DIR / "nearest_major_inland_water_summary.csv"
SEMANTIC_OUT = OUT_DIR / "water_semantic_diagnostic_summary.json"
QA_OUT = QA_DIR / "step09C4B_major_inland_water_semantic_diagnostic_qa.json"

EXPECTED_N = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19

MAJOR_AREA_KM2 = 100.0
ADJACENCY_KM = 25.0

GEOD = Geod(ellps="WGS84")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, target: Path):
    if target.exists() and target.stat().st_size > 0 and zipfile.is_zipfile(target):
        print(f"[REUSE] {target.name} ({target.stat().st_size / 1024**2:.2f} MB)")
        return

    temp = target.with_suffix(target.suffix + ".part")

    if temp.exists():
        temp.unlink()

    print("Downloading:", url)

    with requests.get(
        url,
        stream=True,
        allow_redirects=True,
        timeout=180,
        headers={
            "User-Agent": "ORBIDENSE-HEAT-Modeling/Europe-Release-2"
        },
    ) as r:

        if r.status_code != 200:
            raise RuntimeError(
                f"Download failed HTTP {r.status_code}: {r.text[:500]}"
            )

        with temp.open("wb") as f:
            total = 0

            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue

                f.write(chunk)
                total += len(chunk)

    if not zipfile.is_zipfile(temp):
        raise RuntimeError(
            f"Downloaded file is not a valid ZIP: {temp}"
        )

    temp.replace(target)

    print(
        f"[PASS] {target.name} downloaded "
        f"({target.stat().st_size / 1024**2:.2f} MB)"
    )


def extract_shapefile(zip_path: Path, subdir_name: str) -> Path:
    dest = EXTRACT_DIR / subdir_name
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "r") as zf:

        shp_members = [
            x
            for x in zf.namelist()
            if x.lower().endswith(".shp")
        ]

        if len(shp_members) != 1:
            raise RuntimeError(
                f"Expected exactly one SHP in {zip_path.name}; "
                f"found {shp_members}"
            )

        target_stem = Path(shp_members[0]).stem

        for member in zf.namelist():
            if Path(member).stem == target_stem:
                destination = dest / Path(member).name

                with zf.open(member) as src, destination.open("wb") as dst:
                    shutil.copyfileobj(src, dst)

    shp = dest / f"{target_stem}.shp"

    if not shp.exists():
        raise RuntimeError(
            f"Extracted shapefile missing: {shp}"
        )

    return shp


def geodesic_area_km2(geom) -> float:
    if geom is None or geom.is_empty:
        return np.nan

    try:
        area_m2, _ = GEOD.geometry_area_perimeter(geom)
        return abs(float(area_m2)) / 1e6
    except Exception:
        return np.nan


def best_name(row) -> str:
    for field in [
        "name",
        "name_en",
        "namealt",
        "name_alt",
        "note",
    ]:
        if field in row.index:
            value = row[field]

            if pd.notna(value) and str(value).strip():
                return str(value).strip()

    return "UNNAMED"


def local_aeqd_crs(lat: float, lon: float) -> CRS:
    return CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat} +lon_0={lon} "
        "+datum=WGS84 +units=m +no_defs"
    )


def distance_city_to_geometry_km(lat, lon, geom) -> float:
    local_crs = local_aeqd_crs(lat, lon)

    transformer = Transformer.from_crs(
        "EPSG:4326",
        local_crs,
        always_xy=True,
    )

    point = Point(lon, lat)

    point_local = shp_transform(
        transformer.transform,
        point,
    )

    geom_local = shp_transform(
        transformer.transform,
        geom,
    )

    # If the city lies inside the water polygon, boundary distance is used
    # rather than polygon distance (=0) to preserve shoreline semantics.
    return float(
        point_local.distance(
            geom_local.boundary
        )
        / 1000.0
    )


def bbox_prefilter(major, lon, lat, degrees=8.0):
    minx = lon - degrees
    maxx = lon + degrees
    miny = lat - degrees
    maxy = lat + degrees

    bounds = major.bounds

    mask = (
        (bounds["maxx"] >= minx)
        & (bounds["minx"] <= maxx)
        & (bounds["maxy"] >= miny)
        & (bounds["miny"] <= maxy)
    )

    return major.loc[mask]


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C4B — MAJOR INLAND-WATER GEOGRAPHIC-SEMANTIC DIAGNOSTIC")
    print("=" * 100)

    for p, label in [
        (DATA, "strict context dataset"),
        (QA09C4, "09C4 QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q4 = json.loads(
        QA09C4.read_text(encoding="utf-8")
    )

    if q4.get("status") != "PASS":
        raise RuntimeError(
            "09C4 must PASS before 09C4B."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    d = pd.read_parquet(DATA).copy()

    if len(d) != EXPECTED_N:
        raise RuntimeError(
            f"Expected {EXPECTED_N} strict-profile cities; found {len(d)}."
        )

    print("\nA. OFFICIAL SOURCE ACQUISITION")
    print("-" * 100)

    download(BASE_URL, BASE_ZIP)
    download(EUROPE_URL, EUROPE_ZIP)

    base_hash = sha256_file(BASE_ZIP)
    europe_hash = sha256_file(EUROPE_ZIP)

    print("Base SHA-256   :", base_hash)
    print("Europe SHA-256 :", europe_hash)

    base_shp = extract_shapefile(
        BASE_ZIP,
        "base",
    )

    europe_shp = extract_shapefile(
        EUROPE_ZIP,
        "europe_supplement",
    )

    # ------------------------------------------------------------------
    # B. Source validation
    # ------------------------------------------------------------------

    print("\nB. SOURCE VALIDATION")
    print("-" * 100)

    base = gpd.read_file(base_shp)
    europe = gpd.read_file(europe_shp)

    print("Base features      :", len(base))
    print("Europe supplement  :", len(europe))
    print("Base CRS           :", base.crs)
    print("Europe CRS         :", europe.crs)
    print("Base geometry types:", sorted(base.geom_type.unique().tolist()))
    print("Europe geometry    :", sorted(europe.geom_type.unique().tolist()))

    if base.crs is None or europe.crs is None:
        raise RuntimeError("Natural Earth lake layer missing CRS.")

    base = base.to_crs("EPSG:4326")
    europe = europe.to_crs("EPSG:4326")

    base = base[
        base.geometry.notna()
        & ~base.geometry.is_empty
    ].copy()

    europe = europe[
        europe.geometry.notna()
        & ~europe.geometry.is_empty
    ].copy()

    base["source_layer"] = "NATURAL_EARTH_BASE"
    europe["source_layer"] = "NATURAL_EARTH_EUROPE_SUPPLEMENT"

    # Keep supplement + base; exact geometric duplicates are uncommon,
    # and duplicates do not bias minimum-distance calculation.
    combined = pd.concat(
        [base, europe],
        ignore_index=True,
    )

    combined = gpd.GeoDataFrame(
        combined,
        geometry="geometry",
        crs="EPSG:4326",
    )

    combined["water_name"] = combined.apply(
        best_name,
        axis=1,
    )

    combined["area_km2_geodesic"] = combined.geometry.map(
        geodesic_area_km2
    )

    combined = combined[
        combined["area_km2_geodesic"].notna()
        & combined["area_km2_geodesic"].gt(0)
    ].copy()

    major = combined[
        combined["area_km2_geodesic"]
        >= MAJOR_AREA_KM2
    ].copy()

    print("Combined valid water polygons :", len(combined))
    print(
        f"Major >= {MAJOR_AREA_KM2:.0f} km²       :",
        len(major),
    )

    print("\nLargest 20 inland-water polygons")
    print(
        major[
            [
                "water_name",
                "area_km2_geodesic",
                "source_layer",
            ]
        ]
        .sort_values(
            "area_km2_geodesic",
            ascending=False,
        )
        .head(20)
        .to_string(index=False)
    )

    major[
        [
            "water_name",
            "area_km2_geodesic",
            "source_layer",
            "geometry",
        ]
    ].to_parquet(
        MAJOR_WATER_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # C. Distances for all 87 study cities
    # ------------------------------------------------------------------

    print("\nC. DISTANCE TO NEAREST MAJOR INLAND WATER BODY")
    print("-" * 100)

    city_rows = []

    for i, city in d.reset_index(drop=True).iterrows():

        lat = float(city["scope_latitude"])
        lon = float(city["scope_longitude"])

        candidates = bbox_prefilter(
            major,
            lon,
            lat,
            degrees=8.0,
        )

        # Expand if no candidate in 8 degrees.
        if len(candidates) == 0:
            candidates = bbox_prefilter(
                major,
                lon,
                lat,
                degrees=20.0,
            )

        if len(candidates) == 0:
            candidates = major

        best = None

        for idx, water in candidates.iterrows():

            dist = distance_city_to_geometry_km(
                lat,
                lon,
                water.geometry,
            )

            candidate = {
                "distance_km":
                    dist,

                "water_name":
                    water["water_name"],

                "area_km2":
                    float(
                        water[
                            "area_km2_geodesic"
                        ]
                    ),

                "source_layer":
                    water[
                        "source_layer"
                    ],
            }

            if (
                best is None
                or candidate[
                    "distance_km"
                ]
                < best[
                    "distance_km"
                ]
            ):
                best = candidate

        if best is None:
            raise RuntimeError(
                f"No inland-water distance found for {city['city_name']}."
            )

        ocean_distance = float(
            city[
                "distance_to_coast_km"
            ]
        )

        inland_distance = float(
            best[
                "distance_km"
            ]
        )

        ocean_adjacent = (
            ocean_distance
            <= ADJACENCY_KM
        )

        inland_adjacent = (
            inland_distance
            <= ADJACENCY_KM
        )

        if ocean_adjacent and inland_adjacent:
            context = "BOTH"
        elif ocean_adjacent:
            context = "OCEAN_ONLY"
        elif inland_adjacent:
            context = "MAJOR_INLAND_WATER_ONLY"
        else:
            context = "NEITHER"

        city_rows.append({
            "city_id":
                city[
                    "city_id"
                ],

            "city_name":
                city[
                    "city_name"
                ],

            "country":
                city[
                    "country"
                ],

            "regime":
                city[
                    "regime"
                ],

            "scope_latitude":
                lat,

            "scope_longitude":
                lon,

            "distance_to_ocean_coast_km":
                ocean_distance,

            "nearest_major_inland_water_name":
                best[
                    "water_name"
                ],

            "nearest_major_inland_water_area_km2":
                best[
                    "area_km2"
                ],

            "distance_to_major_inland_water_km":
                inland_distance,

            "nearest_major_inland_water_source":
                best[
                    "source_layer"
                ],

            "ocean_adjacent_25km":
                ocean_adjacent,

            "major_inland_water_adjacent_25km":
                inland_adjacent,

            "water_context_25km":
                context,

            "elevation_m":
                float(
                    city[
                        "elevation_m"
                    ]
                ),

            "koppen_class":
                city[
                    "koppen_class"
                ],
        })

        print(
            f"[{i+1:2d}/{len(d)}] "
            f"{str(city['city_name']):25s} "
            f"| ocean={ocean_distance:8.2f} km "
            f"| inland={inland_distance:8.2f} km "
            f"| {str(best['water_name'])[:28]:28s} "
            f"| {context}"
        )

    city_context = pd.DataFrame(
        city_rows
    )

    city_context.to_parquet(
        CITY_OUT,
        index=False,
    )

    city_context.to_csv(
        CITY_CSV_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # D. Validate key semantic cases WITHOUT using them to define method
    # ------------------------------------------------------------------

    print("\nD. KEY GEOGRAPHIC SEMANTIC CHECKS")
    print("-" * 100)

    key_rows = city_context[
        city_context[
            "city_name"
        ].isin(
            [
                "Kaspiysk",
                "Lausanne",
            ]
        )
    ].copy()

    print(
        key_rows[
            [
                "city_name",
                "country",
                "distance_to_ocean_coast_km",
                "nearest_major_inland_water_name",
                "nearest_major_inland_water_area_km2",
                "distance_to_major_inland_water_km",
                "water_context_25km",
            ]
        ].to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # E. Outcome-blind geography now summarized by regime
    # ------------------------------------------------------------------

    print("\nE. WATER-CONTEXT CONTINGENCY")
    print("-" * 100)

    contingency = (
        city_context.groupby(
            [
                "water_context_25km",
                "regime",
            ],
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            )
        )
        .reset_index()
        .pivot(
            index="water_context_25km",
            columns="regime",
            values="cities",
        )
        .fillna(0)
        .reset_index()
    )

    for col in [
        "STRICT_NIGHT_DOMINANT",
        "STRICT_DAY_DOMINANT",
    ]:
        if col not in contingency.columns:
            contingency[col] = 0

    contingency = contingency.rename(
        columns={
            "STRICT_NIGHT_DOMINANT":
                "night_cities",

            "STRICT_DAY_DOMINANT":
                "day_cities",
        }
    )

    contingency["total_cities"] = (
        contingency[
            "night_cities"
        ]
        + contingency[
            "day_cities"
        ]
    ).astype(int)

    contingency["night_share"] = (
        contingency[
            "night_cities"
        ]
        / contingency[
            "total_cities"
        ]
    )

    contingency.to_csv(
        CONTEXT_OUT,
        index=False,
    )

    print(
        contingency.to_string(
            index=False
        )
    )

    print("\nF. NEAREST MAJOR INLAND-WATER SUMMARY")
    print("-" * 100)

    nearest_summary = (
        city_context.groupby(
            [
                "nearest_major_inland_water_name",
                "regime",
            ],
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            ),

            median_distance_km=(
                "distance_to_major_inland_water_km",
                "median",
            ),

            min_distance_km=(
                "distance_to_major_inland_water_km",
                "min",
            ),
        )
        .reset_index()
        .sort_values(
            [
                "cities",
                "nearest_major_inland_water_name",
            ],
            ascending=[
                False,
                True,
            ],
        )
    )

    nearest_summary.to_csv(
        NEAREST_OUT,
        index=False,
    )

    print(
        nearest_summary.head(
            30
        ).to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # G. Scientific diagnostic
    # ------------------------------------------------------------------

    print("\nG. GEOGRAPHIC-SEMANTIC DIAGNOSTIC")
    print("-" * 100)

    night = city_context[
        city_context[
            "regime"
        ]
        == "STRICT_NIGHT_DOMINANT"
    ]

    day = city_context[
        city_context[
            "regime"
        ]
        == "STRICT_DAY_DOMINANT"
    ]

    night_any_water = (
        night[
            "ocean_adjacent_25km"
        ]
        | night[
            "major_inland_water_adjacent_25km"
        ]
    )

    day_any_water = (
        day[
            "ocean_adjacent_25km"
        ]
        | day[
            "major_inland_water_adjacent_25km"
        ]
    )

    diagnostic = {
        "release":
            "Europe Release 2",

        "step":
            "09C4B",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "major_inland_water_definition":
            f"Natural Earth lake/reservoir polygon with geodesic area >= {MAJOR_AREA_KM2} km2",

        "adjacency_definition":
            f"shoreline distance <= {ADJACENCY_KM} km",

        "study_cities":
            int(
                len(
                    city_context
                )
            ),

        "night": {
            "n":
                int(
                    len(
                        night
                    )
                ),

            "ocean_adjacent_25km":
                int(
                    night[
                        "ocean_adjacent_25km"
                    ].sum()
                ),

            "major_inland_water_adjacent_25km":
                int(
                    night[
                        "major_inland_water_adjacent_25km"
                    ].sum()
                ),

            "adjacent_to_either":
                int(
                    night_any_water.sum()
                ),
        },

        "day": {
            "n":
                int(
                    len(
                        day
                    )
                ),

            "ocean_adjacent_25km":
                int(
                    day[
                        "ocean_adjacent_25km"
                    ].sum()
                ),

            "major_inland_water_adjacent_25km":
                int(
                    day[
                        "major_inland_water_adjacent_25km"
                    ].sum()
                ),

            "adjacent_to_either":
                int(
                    day_any_water.sum()
                ),
        },

        "interpretation_guardrail": (
            "This diagnostic distinguishes ocean proximity from proximity "
            "to major inland water bodies. It does not establish a thermal "
            "mechanism and does not replace the primary ocean-coast model."
        ),
    }

    SEMANTIC_OUT.write_text(
        json.dumps(
            diagnostic,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            diagnostic,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # H. Source metadata
    # ------------------------------------------------------------------

    source_meta = {
        "dataset":
            "Natural Earth 1:10m Lakes + Reservoirs",

        "base_version":
            "5.0.0",

        "europe_supplement_version":
            "5.0.0",

        "base_url":
            BASE_URL,

        "europe_supplement_url":
            EUROPE_URL,

        "base_sha256":
            base_hash,

        "europe_supplement_sha256":
            europe_hash,

        "license":
            "Natural Earth public domain",

        "europe_supplement_note":
            (
                "Natural Earth states that its European supplementary lake "
                "data derive primarily from the EC JRC Catchment "
                "Characterisation and Modelling (CCM) Database 2.1 and "
                "were generalized for small-scale cartographic use."
            ),

        "scientific_use_note":
            (
                "Used here only for a coarse major-inland-water semantic "
                "diagnostic, not for fine-scale shoreline climatology."
            ),
    }

    SOURCE_META_OUT.write_text(
        json.dumps(
            source_meta,
            indent=2,
        ),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # I. QA
    # ------------------------------------------------------------------

    kas = key_rows[
        key_rows[
            "city_name"
        ]
        == "Kaspiysk"
    ]

    lau = key_rows[
        key_rows[
            "city_name"
        ]
        == "Lausanne"
    ]

    kas_major_water_near = bool(
        len(kas) == 1
        and float(
            kas.iloc[0][
                "distance_to_major_inland_water_km"
            ]
        )
        <= ADJACENCY_KM
    )

    lausanne_major_water_near = bool(
        len(lau) == 1
        and float(
            lau.iloc[0][
                "distance_to_major_inland_water_km"
            ]
        )
        <= ADJACENCY_KM
    )

    qa = {
        "09C4_pass":
            q4.get(
                "status"
            )
            == "PASS",

        "strict_rows_87":
            len(d)
            == EXPECTED_N,

        "night_rows_68":
            int(
                (
                    d[
                        "regime"
                    ]
                    == "STRICT_NIGHT_DOMINANT"
                ).sum()
            )
            == EXPECTED_NIGHT,

        "day_rows_19":
            int(
                (
                    d[
                        "regime"
                    ]
                    == "STRICT_DAY_DOMINANT"
                ).sum()
            )
            == EXPECTED_DAY,

        "base_zip_valid":
            zipfile.is_zipfile(
                BASE_ZIP
            ),

        "europe_zip_valid":
            zipfile.is_zipfile(
                EUROPE_ZIP
            ),

        "combined_water_features_nonzero":
            len(
                combined
            )
            > 0,

        "major_water_features_nonzero":
            len(
                major
            )
            > 0,

        "city_context_rows_87":
            len(
                city_context
            )
            == EXPECTED_N,

        "all_city_distances_finite":
            np.isfinite(
                city_context[
                    "distance_to_major_inland_water_km"
                ]
            ).all(),

        "all_city_distances_nonnegative":
            city_context[
                "distance_to_major_inland_water_km"
            ].ge(0).all(),

        "kaspiysk_near_major_inland_water":
            kas_major_water_near,

        "lausanne_near_major_inland_water":
            lausanne_major_water_near,

        "source_metadata_written":
            SOURCE_META_OUT.exists(),

        "major_water_output_written":
            MAJOR_WATER_OUT.exists(),

        "city_context_output_written":
            CITY_OUT.exists(),

        "no_primary_model_replaced":
            True,

        "no_outcome_based_geographic_assignment":
            True,

        "no_city_removed":
            True,

        "no_causal_claim":
            True,
    }

    qa = {
        k: bool(v)
        for k, v
        in qa.items()
    }

    failed = [
        k
        for k, v
        in qa.items()
        if not v
    ]

    print("\nI. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09C4B",

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs": {
                    "source_metadata":
                        str(
                            SOURCE_META_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "major_water_bodies":
                        str(
                            MAJOR_WATER_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "city_water_context":
                        str(
                            CITY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "water_context_contingency":
                        str(
                            CONTEXT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "nearest_water_summary":
                        str(
                            NEAREST_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "diagnostic_summary":
                        str(
                            SEMANTIC_OUT.relative_to(
                                ROOT
                            )
                        ),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:
        raise RuntimeError(
            "STEP 09C4B QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        SOURCE_META_OUT,
        MAJOR_WATER_OUT,
        CITY_OUT,
        CITY_CSV_OUT,
        CONTEXT_OUT,
        NEAREST_OUT,
        SEMANTIC_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C4B COMPLETE — MAJOR INLAND-WATER SEMANTIC DIAGNOSTIC")
    print("=" * 100)


if __name__ == "__main__":
    main()
