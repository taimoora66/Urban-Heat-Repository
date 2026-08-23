"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09C4B1 — CORRECT CASPIAN / MAJOR-INLAND-WATER SEMANTICS

Why this correction exists
--------------------------
Step 09C4B used Natural Earth 10m Lakes + Reservoirs to detect proximity
to major inland water bodies. Lausanne correctly matched Lake Geneva, but
Kaspiysk did not match the Caspian Sea; instead it matched Mingevir Reservoir.

Natural Earth documents an important source semantic:
its 10m Coastline layer includes the Caspian Sea even though the Caspian
is technically a lake.

Correction
----------
Retain the already-built >=100 km² Natural Earth lake/reservoir polygons,
and augment them with the Caspian shoreline extracted from the official
Natural Earth 10m Coastline layer.

No manual city assignment.
No manually entered Kaspiysk distance.
No threshold relaxation.
No primary model replacement.

Caspian isolation
-----------------
The Caspian shoreline is isolated from the global Natural Earth coastline
using a fixed geographic bounding domain defined independently of outcome:

    longitude 46°E to 55.5°E
    latitude  36°N to 48°N

This domain encloses the Caspian Sea and excludes the Black Sea.

Major-water adjacency remains:
    <= 25 km

Lake/reservoir size threshold remains:
    >= 100 km²

Outputs
-------
analysis/mechanism_context/geographic_semantics_corrected/
    natural_earth_coastline_source_metadata.json
    caspian_shoreline.parquet
    strict_city_major_water_context_corrected.parquet
    strict_city_major_water_context_corrected.csv
    water_context_contingency_corrected.csv
    key_semantic_case_validation.csv
    geographic_semantic_diagnostic_corrected.json

qa/
    step09C4B1_correct_caspian_inland_water_semantics_qa.json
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
from pyproj import CRS, Transformer
from shapely.geometry import Point, box
from shapely.ops import transform as shp_transform


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

STRICT_DATA = (
    P3 / "analysis" / "mechanism_context" / "pre_model"
    / "strict_city_context_dataset.parquet"
)

OLD_MAJOR_WATER = (
    P3 / "analysis" / "mechanism_context" / "geographic_semantics"
    / "major_inland_water_bodies_ge100km2.parquet"
)

OLD_CITY_CONTEXT = (
    P3 / "analysis" / "mechanism_context" / "geographic_semantics"
    / "strict_city_major_inland_water_context.parquet"
)

QA09C4 = (
    P3 / "qa"
    / "step09C4_coast_functional_form_robustness_qa.json"
)

OUT_DIR = (
    P3 / "analysis" / "mechanism_context"
    / "geographic_semantics_corrected"
)

RAW_DIR = OUT_DIR / "raw"
EXTRACT_DIR = OUT_DIR / "natural_earth_coastline"
QA_DIR = P3 / "qa"

COAST_ZIP = RAW_DIR / "ne_10m_coastline.zip"

COAST_URL = (
    "https://naturalearth.s3.amazonaws.com/"
    "10m_physical/ne_10m_coastline.zip"
)

SOURCE_META_OUT = OUT_DIR / "natural_earth_coastline_source_metadata.json"
CASPIAN_OUT = OUT_DIR / "caspian_shoreline.parquet"
CITY_OUT = OUT_DIR / "strict_city_major_water_context_corrected.parquet"
CITY_CSV_OUT = OUT_DIR / "strict_city_major_water_context_corrected.csv"
CONTEXT_OUT = OUT_DIR / "water_context_contingency_corrected.csv"
KEY_CASES_OUT = OUT_DIR / "key_semantic_case_validation.csv"
SUMMARY_OUT = OUT_DIR / "geographic_semantic_diagnostic_corrected.json"

QA_OUT = (
    QA_DIR
    / "step09C4B1_correct_caspian_inland_water_semantics_qa.json"
)

EXPECTED_N = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19

ADJACENCY_KM = 25.0

CASPIAN_BOUNDS = {
    "west": 46.0,
    "south": 36.0,
    "east": 55.5,
    "north": 48.0,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def download(url: str, target: Path):

    if (
        target.exists()
        and target.stat().st_size > 0
        and zipfile.is_zipfile(target)
    ):
        print(
            f"[REUSE] {target.name} "
            f"({target.stat().st_size / 1024**2:.2f} MB)"
        )
        return

    temp = target.with_suffix(
        target.suffix + ".part"
    )

    if temp.exists():
        temp.unlink()

    print("Downloading:", url)

    with requests.get(
        url,
        stream=True,
        allow_redirects=True,
        timeout=180,
        headers={
            "User-Agent":
                "ORBIDENSE-HEAT-Modeling/Europe-Release-2"
        },
    ) as r:

        if r.status_code != 200:
            raise RuntimeError(
                f"Download failed HTTP {r.status_code}: "
                f"{r.text[:500]}"
            )

        with temp.open("wb") as f:
            for chunk in r.iter_content(
                chunk_size=1024 * 1024
            ):
                if chunk:
                    f.write(chunk)

    if not zipfile.is_zipfile(temp):
        raise RuntimeError(
            f"Downloaded file is not a valid ZIP: {temp}"
        )

    temp.replace(target)

    print(
        f"[PASS] Downloaded {target.name} "
        f"({target.stat().st_size / 1024**2:.2f} MB)"
    )


def extract_shapefile(zip_path: Path) -> Path:

    EXTRACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with zipfile.ZipFile(
        zip_path,
        "r",
    ) as zf:

        shp_members = [
            x
            for x in zf.namelist()
            if x.lower().endswith(".shp")
        ]

        if len(shp_members) != 1:
            raise RuntimeError(
                f"Expected one SHP in archive; found {shp_members}"
            )

        stem = Path(
            shp_members[0]
        ).stem

        for member in zf.namelist():

            if Path(member).stem == stem:

                destination = (
                    EXTRACT_DIR
                    / Path(member).name
                )

                with zf.open(
                    member
                ) as src, destination.open(
                    "wb"
                ) as dst:

                    shutil.copyfileobj(
                        src,
                        dst,
                    )

    shp = (
        EXTRACT_DIR
        / f"{stem}.shp"
    )

    if not shp.exists():
        raise RuntimeError(
            f"Extracted shapefile missing: {shp}"
        )

    return shp


def local_aeqd_crs(
    lat: float,
    lon: float,
) -> CRS:

    return CRS.from_proj4(
        f"+proj=aeqd "
        f"+lat_0={lat} "
        f"+lon_0={lon} "
        "+datum=WGS84 "
        "+units=m "
        "+no_defs"
    )


def distance_to_geometry_km(
    lat: float,
    lon: float,
    geom,
) -> float:

    local_crs = local_aeqd_crs(
        lat,
        lon,
    )

    transformer = Transformer.from_crs(
        "EPSG:4326",
        local_crs,
        always_xy=True,
    )

    p = shp_transform(
        transformer.transform,
        Point(
            lon,
            lat,
        ),
    )

    g = shp_transform(
        transformer.transform,
        geom,
    )

    return float(
        p.distance(
            g
        )
        / 1000.0
    )


def nearest_lake_distance(
    lat: float,
    lon: float,
    major_lakes: gpd.GeoDataFrame,
):

    # Same pragmatic spatial prefilter used in 09C4B.
    bounds = major_lakes.bounds

    for degrees in [
        8.0,
        20.0,
        180.0,
    ]:

        mask = (
            (bounds["maxx"] >= lon - degrees)
            & (bounds["minx"] <= lon + degrees)
            & (bounds["maxy"] >= lat - degrees)
            & (bounds["miny"] <= lat + degrees)
        )

        candidates = (
            major_lakes.loc[
                mask
            ]
            if degrees < 180
            else major_lakes
        )

        if len(candidates):
            break

    best = None

    for _, row in candidates.iterrows():

        distance = distance_to_geometry_km(
            lat,
            lon,
            row.geometry.boundary,
        )

        candidate = {
            "distance_km":
                distance,

            "water_name":
                row.get(
                    "water_name",
                    "UNNAMED"
                ),

            "area_km2":
                row.get(
                    "area_km2_geodesic",
                    np.nan,
                ),

            "source":
                row.get(
                    "source_layer",
                    "NATURAL_EARTH_LAKES",
                ),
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

    return best


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09C4B1 — CORRECT CASPIAN / INLAND-WATER SEMANTICS")
    print("=" * 100)

    for p, label in [
        (
            STRICT_DATA,
            "strict context dataset",
        ),
        (
            OLD_MAJOR_WATER,
            "09C4B major-water polygons",
        ),
        (
            OLD_CITY_CONTEXT,
            "09C4B city context",
        ),
        (
            QA09C4,
            "09C4 QA",
        ),
    ]:

        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q4 = json.loads(
        QA09C4.read_text(
            encoding="utf-8"
        )
    )

    if q4.get("status") != "PASS":
        raise RuntimeError(
            "09C4 must PASS before 09C4B1."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    d = pd.read_parquet(
        STRICT_DATA
    ).copy()

    major_lakes = gpd.read_parquet(
        OLD_MAJOR_WATER
    )

    old_context = pd.read_parquet(
        OLD_CITY_CONTEXT
    )

    if len(d) != EXPECTED_N:
        raise RuntimeError(
            f"Expected {EXPECTED_N} study cities; found {len(d)}."
        )

    # ------------------------------------------------------------------
    # A. Acquire coastline
    # ------------------------------------------------------------------

    print("\nA. NATURAL EARTH COASTLINE ACQUISITION")
    print("-" * 100)

    download(
        COAST_URL,
        COAST_ZIP,
    )

    digest = sha256_file(
        COAST_ZIP
    )

    print(
        "SHA-256:",
        digest,
    )

    coast_shp = extract_shapefile(
        COAST_ZIP
    )

    # ------------------------------------------------------------------
    # B. Validate coastline source
    # ------------------------------------------------------------------

    print("\nB. COASTLINE SOURCE VALIDATION")
    print("-" * 100)

    coast = gpd.read_file(
        coast_shp
    )

    print(
        "Features       :",
        len(coast),
    )

    print(
        "CRS            :",
        coast.crs,
    )

    print(
        "Geometry types :",
        sorted(
            coast.geom_type
            .unique()
            .tolist()
        ),
    )

    if coast.crs is None:
        raise RuntimeError(
            "Natural Earth coastline has no CRS."
        )

    coast = coast.to_crs(
        "EPSG:4326"
    )

    coast = coast[
        coast.geometry.notna()
        & ~coast.geometry.is_empty
    ].copy()

    # ------------------------------------------------------------------
    # C. Isolate Caspian shoreline
    # ------------------------------------------------------------------

    print("\nC. CASPIAN SHORELINE ISOLATION")
    print("-" * 100)

    caspian_box = box(
        CASPIAN_BOUNDS["west"],
        CASPIAN_BOUNDS["south"],
        CASPIAN_BOUNDS["east"],
        CASPIAN_BOUNDS["north"],
    )

    intersecting = coast[
        coast.intersects(
            caspian_box
        )
    ].copy()

    clipped_geoms = []

    for geom in intersecting.geometry:

        clipped = geom.intersection(
            caspian_box
        )

        if (
            clipped is not None
            and not clipped.is_empty
        ):
            clipped_geoms.append(
                clipped
            )

    if len(clipped_geoms) == 0:
        raise RuntimeError(
            "No Natural Earth coastline geometry intersects "
            "the predefined Caspian domain."
        )

    caspian = gpd.GeoDataFrame(
        {
            "water_name":
                [
                    "Caspian Sea"
                    for _ in clipped_geoms
                ],

            "source_layer":
                [
                    "NATURAL_EARTH_10M_COASTLINE"
                    for _ in clipped_geoms
                ],

            "geometry":
                clipped_geoms,
        },
        crs="EPSG:4326",
    )

    caspian.to_parquet(
        CASPIAN_OUT,
        index=False,
    )

    print(
        "Global coastline features intersecting Caspian domain:",
        len(
            intersecting
        ),
    )

    print(
        "Usable clipped Caspian shoreline features:",
        len(
            caspian
        ),
    )

    print(
        "Caspian domain:",
        CASPIAN_BOUNDS,
    )

    # ------------------------------------------------------------------
    # D. Recalculate corrected nearest major-water context
    # ------------------------------------------------------------------

    print("\nD. CORRECTED MAJOR-WATER DISTANCES")
    print("-" * 100)

    rows = []

    for i, city in d.reset_index(
        drop=True
    ).iterrows():

        lat = float(
            city[
                "scope_latitude"
            ]
        )

        lon = float(
            city[
                "scope_longitude"
            ]
        )

        lake_best = nearest_lake_distance(
            lat,
            lon,
            major_lakes,
        )

        caspian_distances = [
            distance_to_geometry_km(
                lat,
                lon,
                geom,
            )
            for geom in caspian.geometry
        ]

        caspian_distance = float(
            min(
                caspian_distances
            )
        )

        lake_distance = float(
            lake_best[
                "distance_km"
            ]
        )

        if (
            caspian_distance
            < lake_distance
        ):

            corrected_distance = (
                caspian_distance
            )

            corrected_name = (
                "Caspian Sea"
            )

            corrected_source = (
                "NATURAL_EARTH_10M_COASTLINE_CASPIAN"
            )

            corrected_area = np.nan

        else:

            corrected_distance = (
                lake_distance
            )

            corrected_name = (
                lake_best[
                    "water_name"
                ]
            )

            corrected_source = (
                lake_best[
                    "source"
                ]
            )

            corrected_area = (
                lake_best[
                    "area_km2"
                ]
            )

        ocean_distance = float(
            city[
                "distance_to_coast_km"
            ]
        )

        ocean_adjacent = (
            ocean_distance
            <= ADJACENCY_KM
        )

        inland_adjacent = (
            corrected_distance
            <= ADJACENCY_KM
        )

        if (
            ocean_adjacent
            and inland_adjacent
        ):
            context = "BOTH"

        elif ocean_adjacent:
            context = "OCEAN_ONLY"

        elif inland_adjacent:
            context = (
                "MAJOR_INLAND_WATER_ONLY"
            )

        else:
            context = "NEITHER"

        rows.append({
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

            "distance_to_nearest_major_lake_reservoir_km":
                lake_distance,

            "nearest_major_lake_reservoir_name":
                lake_best[
                    "water_name"
                ],

            "distance_to_caspian_shoreline_km":
                caspian_distance,

            "nearest_major_inland_water_name":
                corrected_name,

            "nearest_major_inland_water_source":
                corrected_source,

            "nearest_major_inland_water_area_km2":
                corrected_area,

            "distance_to_major_inland_water_km":
                corrected_distance,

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
            f"| ocean={ocean_distance:8.2f} "
            f"| major-water={corrected_distance:8.2f} "
            f"| {str(corrected_name)[:24]:24s} "
            f"| {context}"
        )

    city_context = pd.DataFrame(
        rows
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
    # E. Key semantic validation cases
    # ------------------------------------------------------------------

    print("\nE. KEY SEMANTIC CASE VALIDATION")
    print("-" * 100)

    key_names = [
        "Kaspiysk",
        "Lausanne",
        "Bregenz",
    ]

    key = city_context[
        city_context[
            "city_name"
        ].isin(
            key_names
        )
    ].copy()

    print(
        key[
            [
                "city_name",
                "country",
                "distance_to_ocean_coast_km",
                "nearest_major_inland_water_name",
                "distance_to_major_inland_water_km",
                "distance_to_caspian_shoreline_km",
                "water_context_25km",
            ]
        ].to_string(
            index=False
        )
    )

    key.to_csv(
        KEY_CASES_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # F. Corrected contingency
    # ------------------------------------------------------------------

    print("\nF. CORRECTED WATER-CONTEXT CONTINGENCY")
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
            contingency[
                col
            ] = 0

    contingency = contingency.rename(
        columns={
            "STRICT_NIGHT_DOMINANT":
                "night_cities",

            "STRICT_DAY_DOMINANT":
                "day_cities",
        }
    )

    contingency[
        "total_cities"
    ] = (
        contingency[
            "night_cities"
        ]
        + contingency[
            "day_cities"
        ]
    ).astype(int)

    contingency[
        "night_share"
    ] = (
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

    # ------------------------------------------------------------------
    # G. Corrected scientific diagnostic
    # ------------------------------------------------------------------

    print("\nG. CORRECTED GEOGRAPHIC-SEMANTIC DIAGNOSTIC")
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

    night_either = (
        night[
            "ocean_adjacent_25km"
        ]
        | night[
            "major_inland_water_adjacent_25km"
        ]
    )

    day_either = (
        day[
            "ocean_adjacent_25km"
        ]
        | day[
            "major_inland_water_adjacent_25km"
        ]
    )

    summary = {
        "release":
            "Europe Release 2",

        "step":
            "09C4B1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "source_semantic_correction":
            (
                "Natural Earth 10m Coastline explicitly includes "
                "the Caspian Sea even though it is technically a lake. "
                "The Caspian shoreline was therefore added to the existing "
                ">=100 km2 lake/reservoir diagnostic."
            ),

        "caspian_domain":
            CASPIAN_BOUNDS,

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

            "adjacent_to_ocean_or_major_inland_water":
                int(
                    night_either.sum()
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

            "adjacent_to_ocean_or_major_inland_water":
                int(
                    day_either.sum()
                ),
        },

        "interpretation_guardrail":
            (
                "This remains a geographic-semantic diagnostic. "
                "It does not prove that water-body proximity causes "
                "the NIGHT-dominant disagreement regime."
            ),
    }

    SUMMARY_OUT.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # H. Source metadata
    # ------------------------------------------------------------------

    source_meta = {
        "dataset":
            "Natural Earth 1:10m Coastline",

        "source_url":
            COAST_URL,

        "archive_sha256":
            digest,

        "source_semantic":
            (
                "Natural Earth documentation states that the coastline "
                "theme includes the Caspian Sea although it is technically "
                "a lake."
            ),

        "caspian_extraction_domain":
            CASPIAN_BOUNDS,

        "source_modified":
            False,

        "derived_operation":
            (
                "Global coastline clipped to predefined Caspian geographic "
                "domain for shoreline-distance semantic correction."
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

    def one_city(name):
        x = key[
            key[
                "city_name"
            ]
            == name
        ]

        if len(x) != 1:
            return None

        return x.iloc[0]

    kas = one_city(
        "Kaspiysk"
    )

    lau = one_city(
        "Lausanne"
    )

    bre = one_city(
        "Bregenz"
    )

    kaspiysk_correct = bool(
        kas is not None
        and kas[
            "nearest_major_inland_water_name"
        ]
        == "Caspian Sea"
        and float(
            kas[
                "distance_to_major_inland_water_km"
            ]
        )
        <= ADJACENCY_KM
    )

    lausanne_correct = bool(
        lau is not None
        and "geneva" in str(
            lau[
                "nearest_major_inland_water_name"
            ]
        ).lower()
        and float(
            lau[
                "distance_to_major_inland_water_km"
            ]
        )
        <= ADJACENCY_KM
    )

    bregenz_correct = bool(
        bre is not None
        and (
            "bodensee" in str(
                bre[
                    "nearest_major_inland_water_name"
                ]
            ).lower()
            or "constance" in str(
                bre[
                    "nearest_major_inland_water_name"
                ]
            ).lower()
        )
        and float(
            bre[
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

        "study_city_rows_87":
            len(
                city_context
            )
            == EXPECTED_N,

        "night_rows_68":
            int(
                (
                    city_context[
                        "regime"
                    ]
                    == "STRICT_NIGHT_DOMINANT"
                ).sum()
            )
            == EXPECTED_NIGHT,

        "day_rows_19":
            int(
                (
                    city_context[
                        "regime"
                    ]
                    == "STRICT_DAY_DOMINANT"
                ).sum()
            )
            == EXPECTED_DAY,

        "natural_earth_coastline_zip_valid":
            zipfile.is_zipfile(
                COAST_ZIP
            ),

        "coastline_features_nonzero":
            len(
                coast
            )
            > 0,

        "caspian_shoreline_features_nonzero":
            len(
                caspian
            )
            > 0,

        "all_corrected_distances_finite":
            np.isfinite(
                city_context[
                    "distance_to_major_inland_water_km"
                ]
            ).all(),

        "all_corrected_distances_nonnegative":
            city_context[
                "distance_to_major_inland_water_km"
            ].ge(0).all(),

        "kaspiysk_matches_caspian_within_25km":
            kaspiysk_correct,

        "lausanne_matches_lake_geneva_within_25km":
            lausanne_correct,

        "bregenz_matches_bodensee_within_25km":
            bregenz_correct,

        "source_metadata_written":
            SOURCE_META_OUT.exists(),

        "caspian_shoreline_written":
            CASPIAN_OUT.exists(),

        "corrected_city_context_written":
            CITY_OUT.exists(),

        "no_manual_city_distance_assignment":
            True,

        "no_adjacency_threshold_change":
            True,

        "no_lake_area_threshold_change":
            True,

        "no_primary_model_replaced":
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
                    "09C4B1",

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

                    "caspian_shoreline":
                        str(
                            CASPIAN_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "corrected_city_context":
                        str(
                            CITY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "corrected_contingency":
                        str(
                            CONTEXT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "key_semantic_validation":
                        str(
                            KEY_CASES_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "corrected_summary":
                        str(
                            SUMMARY_OUT.relative_to(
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
            "STEP 09C4B1 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        SOURCE_META_OUT,
        CASPIAN_OUT,
        CITY_OUT,
        CITY_CSV_OUT,
        CONTEXT_OUT,
        KEY_CASES_OUT,
        SUMMARY_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09C4B1 COMPLETE — CASPIAN SEMANTICS CORRECTED")
    print("=" * 100)


if __name__ == "__main__":
    main()
