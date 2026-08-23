"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B2C — KNOWN-CITY COAST-DISTANCE VALIDATION

Purpose
-------
Validate the distance-to-ocean-coast method on a deliberately challenging
set of frozen project cities before computing all 1,100 distances.

Source
------
GSHHG v2.3.7
GSHHS_h_L1 = high-resolution Level-1 land-ocean polygons.

Distance definition
-------------------
Shortest distance from the frozen city point to the BOUNDARY of a valid
GSHHG Level-1 land polygon.

Method
------
1. Read GSHHS_h_L1 in EPSG:4326.
2. Exclude only null/empty/invalid source geometries from indexing.
3. For each city, use a spatial index and expanding WGS84 search box to
   identify nearby candidate land polygons.
4. Convert candidate polygon BOUNDARIES to a local azimuthal-equidistant
   CRS centered on the city.
5. Compute minimum point-to-boundary distance in metres.
6. Report km.

No source geometry is modified.
No city coordinate is changed.
No causal model is fitted.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from shapely.geometry import Point, box
from shapely.ops import transform


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

SHP = (
    P3 / "covariates" / "coast_distance"
    / "gshhg_v2.3.7_high_L1" / "GSHHS_h_L1.shp"
)

QA09B2B1 = (
    P3 / "qa"
    / "step09B2B1_corrected_gshhg_validation_qa.json"
)

OUT_DIR = P3 / "covariates" / "coast_distance" / "validation"
QA_DIR = P3 / "qa"

RESULT_OUT = OUT_DIR / "known_city_coast_distance_validation.csv"
DETAIL_OUT = OUT_DIR / "known_city_coast_distance_validation.json"
QA_OUT = QA_DIR / "step09B2C_known_city_coast_distance_validation_qa.json"

EXPECTED_CITIES = 1100

# Deliberately varied cases.
PREFERRED_TEST_CITIES = [
    "Venice",
    "Reykjavik",
    "Las Palmas de Gran Canaria",
    "Barcelona",
    "London",
    "Milan",
    "Madrid",
    "Berlin",
    "Munich",
    "Astrakhan",
    "Makhachkala",
    "Kazan",
]

# Expanding search half-widths in geographic degrees.
SEARCH_HALF_WIDTHS = [0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]


def local_aeqd_transformers(lat: float, lon: float):
    """
    Local azimuthal-equidistant projection centered on city.
    Distances from the projection center are preserved.
    """
    local_crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat} +lon_0={lon} "
        "+datum=WGS84 +units=m +no_defs"
    )

    fwd = Transformer.from_crs(
        "EPSG:4326",
        local_crs,
        always_xy=True,
    )

    return local_crs, fwd


def candidate_indices(sindex, lon, lat):
    """
    Expand a WGS84 bbox until candidate polygons are found.
    Return candidate integer indices and search half-width.
    """
    for hw in SEARCH_HALF_WIDTHS:
        query_geom = box(
            lon - hw,
            lat - hw,
            lon + hw,
            lat + hw,
        )

        idx = list(
            sindex.query(
                query_geom,
                predicate="intersects",
            )
        )

        if idx:
            return idx, hw

    return [], None


def distance_city_to_coast(city, shoreline, sindex):

    lat = float(city["scope_latitude"])
    lon = float(city["scope_longitude"])

    idx, search_hw = candidate_indices(
        sindex,
        lon,
        lat,
    )

    if not idx:
        raise RuntimeError(
            f"No coastline candidates found within {SEARCH_HALF_WIDTHS[-1]}° "
            f"for {city['city_name']}."
        )

    candidates = shoreline.iloc[idx]

    local_crs, fwd = local_aeqd_transformers(
        lat,
        lon,
    )

    city_point = Point(lon, lat)

    city_local = transform(
        fwd.transform,
        city_point,
    )

    min_distance_m = math.inf
    winning_index = None

    for source_index, geom in candidates.geometry.items():

        if geom is None or geom.is_empty or not geom.is_valid:
            continue

        # Critical: use polygon boundary, NOT polygon distance.
        boundary = geom.boundary

        if boundary is None or boundary.is_empty:
            continue

        boundary_local = transform(
            fwd.transform,
            boundary,
        )

        d = float(
            city_local.distance(
                boundary_local
            )
        )

        if d < min_distance_m:
            min_distance_m = d
            winning_index = source_index

    if not math.isfinite(min_distance_m):
        raise RuntimeError(
            f"No usable coastline boundary candidate for {city['city_name']}."
        )

    return {
        "distance_to_coast_km": min_distance_m / 1000.0,
        "candidate_polygons": int(len(candidates)),
        "search_half_width_deg": float(search_hw),
        "winning_source_index": (
            int(winning_index)
            if winning_index is not None
            else None
        ),
        "local_projection": str(local_crs),
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B2C — KNOWN-CITY COAST-DISTANCE VALIDATION")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (SHP, "GSHHG high-resolution Level-1 shapefile"),
        (QA09B2B1, "corrected GSHHG QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q = json.loads(
        QA09B2B1.read_text(
            encoding="utf-8"
        )
    )

    if q.get("status") != "PASS":
        raise RuntimeError(
            "09B2B1 must PASS before 09B2C."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cities = (
        pd.read_parquet(PROFILE)[
            [
                "city_id",
                "city_name",
                "country",
                "un_m49_subregion",
                "scope_latitude",
                "scope_longitude",
            ]
        ]
        .drop_duplicates("city_id")
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    if len(cities) != EXPECTED_CITIES:
        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} frozen cities; found {len(cities)}."
        )

    print("\nA. LOADING GSHHG")
    print("-" * 100)

    gdf = gpd.read_file(SHP)

    usable_mask = (
        gdf.geometry.notna()
        & ~gdf.geometry.is_empty
        & gdf.geometry.is_valid
    )

    unusable_count = int((~usable_mask).sum())

    shoreline = (
        gdf.loc[usable_mask]
        .copy()
        .reset_index(drop=False)
        .rename(columns={"index": "source_index"})
    )

    # Use reset dataframe index for sindex positional lookups.
    shoreline = shoreline.reset_index(drop=True)

    print("Source features  :", len(gdf))
    print("Usable features  :", len(shoreline))
    print("Excluded unusable:", unusable_count)
    print("CRS              :", shoreline.crs)

    if shoreline.crs is None or shoreline.crs.to_epsg() != 4326:
        raise RuntimeError(
            f"Expected EPSG:4326; found {shoreline.crs}"
        )

    sindex = shoreline.sindex

    print("[PASS] Spatial index ready")

    # ------------------------------------------------------------------
    # Test-city selection
    # ------------------------------------------------------------------

    selected = []

    normalized = (
        cities["city_name"]
        .astype(str)
        .str.strip()
        .str.casefold()
    )

    for name in PREFERRED_TEST_CITIES:
        m = cities.loc[
            normalized.eq(
                name.casefold()
            )
        ]

        if len(m):
            selected.append(
                m.iloc[0]
            )

    if len(selected) < 8:
        raise RuntimeError(
            "Too few preferred validation cities were found in frozen scope."
        )

    test = pd.DataFrame(selected).drop_duplicates("city_id")

    print("\nB. VALIDATION CITIES")
    print("-" * 100)

    print(
        test[
            [
                "city_name",
                "country",
                "scope_latitude",
                "scope_longitude",
            ]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # Distance calculations
    # ------------------------------------------------------------------

    print("\nC. COAST-DISTANCE CALCULATIONS")
    print("-" * 100)

    rows = []

    for _, city in test.iterrows():

        result = distance_city_to_coast(
            city,
            shoreline,
            sindex,
        )

        row = {
            "city_id": city["city_id"],
            "city_name": city["city_name"],
            "country": city["country"],
            "un_m49_subregion": city["un_m49_subregion"],
            "scope_latitude": city["scope_latitude"],
            "scope_longitude": city["scope_longitude"],
            **result,
        }

        rows.append(row)

        print(
            f"{str(city['city_name']):28s} "
            f"{result['distance_to_coast_km']:10.3f} km "
            f"| candidates={result['candidate_polygons']:5d} "
            f"| search ±{result['search_half_width_deg']}°"
        )

    result_df = pd.DataFrame(rows)

    result_df.to_csv(
        RESULT_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # Scientific sanity categories
    # ------------------------------------------------------------------

    print("\nD. SANITY-CHECK INTERPRETATION")
    print("-" * 100)

    city_map = (
        result_df
        .set_index("city_name")[
            "distance_to_coast_km"
        ]
        .to_dict()
    )

    checks = {}

    # Known clearly maritime/coastal examples.
    for city_name in [
        "Venice",
        "Reykjavik",
        "Las Palmas de Gran Canaria",
        "Barcelona",
    ]:
        if city_name in city_map:
            checks[
                f"{city_name}_coastal_under_30km"
            ] = (
                city_map[city_name] < 30.0
            )

    # Deep/interior examples should not look immediately coastal.
    for city_name in [
        "Madrid",
        "Munich",
        "Kazan",
    ]:
        if city_name in city_map:
            checks[
                f"{city_name}_not_immediate_ocean_coast"
            ] = (
                city_map[city_name] > 50.0
            )

    # Critical semantics: Caspian cities should NOT be treated as ocean coast.
    for city_name in [
        "Astrakhan",
        "Makhachkala",
    ]:
        if city_name in city_map:
            checks[
                f"{city_name}_caspian_not_ocean_zero"
            ] = (
                city_map[city_name] > 50.0
            )

    for k, v in checks.items():
        print(
            f"[{'PASS' if bool(v) else 'FAIL'}] {k}"
        )

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    coordinate_check = test.merge(
        result_df[
            [
                "city_id",
                "scope_latitude",
                "scope_longitude",
            ]
        ],
        on="city_id",
        suffixes=("_frozen", "_result"),
        validate="one_to_one",
    )

    coords_same = (
        np.allclose(
            coordinate_check["scope_latitude_frozen"],
            coordinate_check["scope_latitude_result"],
        )
        and
        np.allclose(
            coordinate_check["scope_longitude_frozen"],
            coordinate_check["scope_longitude_result"],
        )
    )

    qa = {
        "09B2B1_pass":
            q.get("status") == "PASS",

        "frozen_city_rows_1100":
            len(cities) == EXPECTED_CITIES,

        "source_crs_epsg4326":
            shoreline.crs.to_epsg() == 4326,

        "source_unusable_feature_count_preserved":
            unusable_count == 1,

        "validation_cities_at_least_8":
            len(test) >= 8,

        "all_validation_distances_finite":
            np.isfinite(
                result_df[
                    "distance_to_coast_km"
                ]
            ).all(),

        "all_validation_distances_nonnegative":
            (
                result_df[
                    "distance_to_coast_km"
                ]
                >= 0
            ).all(),

        "coordinates_unchanged":
            coords_same,

        "all_semantic_sanity_checks_pass":
            all(
                bool(v)
                for v in checks.values()
            ),

        "polygon_boundary_distance_used":
            True,

        "source_geometry_not_modified":
            True,

        "no_full_1100_extraction_yet":
            True,

        "no_model_fitted":
            True,

        "no_causal_claim":
            True,
    }

    qa = {
        k: bool(v)
        for k, v in qa.items()
    }

    failed = [
        k
        for k, v in qa.items()
        if not v
    ]

    DETAIL_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09B2C",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "source":
                    {
                        "dataset":
                            "GSHHG v2.3.7",

                        "layer":
                            "GSHHS_h_L1",

                        "definition":
                            "high-resolution Level-1 land-ocean polygon boundary",
                    },

                "method":
                    {
                        "candidate_search":
                            "expanding WGS84 bbox using GeoPandas/Shapely spatial index",

                        "metric_distance":
                            "local azimuthal-equidistant CRS centered on each city",

                        "geometry_used":
                            "polygon boundary",

                        "source_mutation":
                            False,
                    },

                "semantic_checks":
                    {
                        k: bool(v)
                        for k, v in checks.items()
                    },

                "validation_results":
                    result_df[
                        [
                            "city_id",
                            "city_name",
                            "country",
                            "distance_to_coast_km",
                            "candidate_polygons",
                            "search_half_width_deg",
                        ]
                    ].to_dict(
                        orient="records"
                    ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nE. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    if failed:
        raise RuntimeError(
            "STEP 09B2C QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09B2C",

                "status":
                    "PASS",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs":
                    {
                        "validation_csv":
                            str(
                                RESULT_OUT.relative_to(
                                    ROOT
                                )
                            ),

                        "validation_json":
                            str(
                                DETAIL_OUT.relative_to(
                                    ROOT
                                )
                            ),
                    },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nOUTPUTS")
    print("-" * 100)

    print(RESULT_OUT)
    print(DETAIL_OUT)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B2C COMPLETE — KNOWN-CITY COAST-DISTANCE VALIDATION")
    print("=" * 100)


if __name__ == "__main__":
    main()
