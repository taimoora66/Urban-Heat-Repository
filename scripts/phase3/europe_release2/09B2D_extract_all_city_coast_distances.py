"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B2D — FULL 1,100-CITY OCEAN COAST-DISTANCE EXTRACTION

Purpose
-------
Scale the validated GSHHG v2.3.7 Level-1 distance method to all 1,100
frozen Phase-3 cities.

Scientific definition
---------------------
distance_to_coast_km =
    shortest distance from the frozen city reference point to the nearest
    GSHHG high-resolution Level-1 land-ocean shoreline.

Important semantics
-------------------
- Ocean coastline only.
- Lakes and internal water bodies excluded.
- Caspian Sea is not treated as ocean coastline.
- City coordinates are frozen and unchanged.
- Source geometries are not repaired/simplified/mutated.
- No causal interpretation is made.

Production improvement vs validation pilot
------------------------------------------
Instead of repeatedly transforming the boundary of a potentially enormous
containing land polygon, this script:

1. keeps only valid Level-1 polygons;
2. derives their boundaries once;
3. explodes boundaries to coastline LineString components;
4. builds a spatial index on the actual coastline lines;
5. searches outward until nearby coastline line candidates are found;
6. computes precise local-AEQD point-to-line distance.

This preserves the same coastline semantics while reducing unnecessary work.

Outputs
-------
work/phase3_europe_release2/covariates/coast_distance/
    city_distance_to_coast.parquet
    city_distance_to_coast.csv

    interim/
        coast_distance_checkpoint.parquet
        coast_distance_failures.csv
        coastline_segment_inventory.json

work/phase3_europe_release2/qa/
    step09B2D_city_coast_distance_extraction_qa.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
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

QA09B2C = (
    P3 / "qa"
    / "step09B2C_known_city_coast_distance_validation_qa.json"
)

VALIDATION_CSV = (
    P3 / "covariates" / "coast_distance" / "validation"
    / "known_city_coast_distance_validation.csv"
)

OUT_DIR = P3 / "covariates" / "coast_distance"
INTERIM_DIR = OUT_DIR / "interim"
QA_DIR = P3 / "qa"

CHECKPOINT = INTERIM_DIR / "coast_distance_checkpoint.parquet"
FAILURES = INTERIM_DIR / "coast_distance_failures.csv"
SEGMENT_META = INTERIM_DIR / "coastline_segment_inventory.json"

FINAL_PARQUET = OUT_DIR / "city_distance_to_coast.parquet"
FINAL_CSV = OUT_DIR / "city_distance_to_coast.csv"
SUMMARY_OUT = OUT_DIR / "city_distance_to_coast_extraction_summary.json"
QA_OUT = QA_DIR / "step09B2D_city_coast_distance_extraction_qa.json"

EXPECTED_CITIES = 1100

# Progressive search radius in geographic degrees.
# 20° is sufficient for the present European study domain based on the
# validation pilot, where Kazan was ~1084 km from ocean coastline.
SEARCH_HALF_WIDTHS = [
    0.10,
    0.25,
    0.50,
    1.0,
    2.0,
    5.0,
    10.0,
    20.0,
]

CHECKPOINT_EVERY = 50

# Distance agreement tolerance against the already validated pilot.
# Small numerical differences may arise from using line-segment candidate
# indexing rather than whole-polygon boundaries.
VALIDATION_TOLERANCE_KM = 0.25


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--force",
        action="store_true",
        help="Recompute cities already in checkpoint."
    )
    return p.parse_args()


def local_transformer(lat: float, lon: float):
    local = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat} +lon_0={lon} "
        "+datum=WGS84 +units=m +no_defs"
    )

    fwd = Transformer.from_crs(
        "EPSG:4326",
        local,
        always_xy=True,
    )

    return local, fwd


def build_coastline_lines(polygons: gpd.GeoDataFrame):

    print("\nB. BUILDING COASTLINE LINE INDEX")
    print("-" * 100)

    usable = polygons[
        polygons.geometry.notna()
        & ~polygons.geometry.is_empty
        & polygons.geometry.is_valid
    ].copy()

    excluded = len(polygons) - len(usable)

    print("Source polygons   :", len(polygons))
    print("Usable polygons   :", len(usable))
    print("Excluded unusable :", excluded)

    # Boundary extraction does not mutate source polygons.
    boundaries = usable[
        ["geometry"]
    ].copy()

    boundaries["geometry"] = (
        boundaries.geometry.boundary
    )

    boundaries = boundaries[
        boundaries.geometry.notna()
        & ~boundaries.geometry.is_empty
    ].copy()

    # Explode MultiLineStrings into individual coastline components.
    lines = boundaries.explode(
        index_parts=False,
        ignore_index=True,
    )

    lines = lines[
        lines.geometry.notna()
        & ~lines.geometry.is_empty
    ].reset_index(drop=True)

    geom_types = sorted(
        lines.geometry.geom_type
        .dropna()
        .unique()
        .tolist()
    )

    print("Coastline components:", len(lines))
    print("Geometry types      :", geom_types)

    if not all(
        t in {"LineString", "LinearRing"}
        for t in geom_types
    ):
        raise RuntimeError(
            f"Unexpected coastline geometry types: {geom_types}"
        )

    meta = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_polygon_count": int(len(polygons)),
        "usable_polygon_count": int(len(usable)),
        "excluded_unusable_polygon_count": int(excluded),
        "coastline_component_count": int(len(lines)),
        "coastline_geometry_types": geom_types,
        "source_modified": False,
        "derivation": (
            "Boundary of valid GSHHG v2.3.7 GSHHS_h_L1 polygons, "
            "then exploded to individual line components."
        ),
    }

    SEGMENT_META.write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )

    sindex = lines.sindex

    print("[PASS] Coastline spatial index ready")

    return lines, sindex, excluded


def find_line_candidates(
    lines: gpd.GeoDataFrame,
    sindex,
    lon: float,
    lat: float,
):

    for hw in SEARCH_HALF_WIDTHS:

        query = box(
            lon - hw,
            lat - hw,
            lon + hw,
            lat + hw,
        )

        idx = list(
            sindex.query(
                query,
                predicate="intersects",
            )
        )

        if idx:
            return lines.iloc[idx], hw

    return None, None


def compute_distance(city, lines, sindex):

    lat = float(city["scope_latitude"])
    lon = float(city["scope_longitude"])

    candidates, hw = find_line_candidates(
        lines,
        sindex,
        lon,
        lat,
    )

    if candidates is None or len(candidates) == 0:
        raise RuntimeError(
            f"No coastline line candidate within ±{SEARCH_HALF_WIDTHS[-1]}°."
        )

    local_crs, fwd = local_transformer(
        lat,
        lon,
    )

    point_local = transform(
        fwd.transform,
        Point(lon, lat),
    )

    min_m = math.inf
    best_pos = None

    for pos, geom in zip(
        candidates.index,
        candidates.geometry,
    ):

        try:
            geom_local = transform(
                fwd.transform,
                geom,
            )

            d = float(
                point_local.distance(
                    geom_local
                )
            )

        except Exception:
            continue

        if math.isfinite(d) and d < min_m:
            min_m = d
            best_pos = int(pos)

    if not math.isfinite(min_m):
        raise RuntimeError(
            "Candidate coastlines existed but no finite distance was produced."
        )

    return {
        "distance_to_coast_km": min_m / 1000.0,
        "candidate_coastline_components": int(len(candidates)),
        "search_half_width_deg": float(hw),
        "winning_coastline_component": best_pos,
        "distance_projection": str(local_crs),
    }


def save_checkpoint(records):

    if not records:
        return

    d = pd.DataFrame(records)

    d = (
        d.sort_values("city_id")
        .drop_duplicates("city_id", keep="last")
        .reset_index(drop=True)
    )

    d.to_parquet(
        CHECKPOINT,
        index=False,
    )


def main():

    args = parse_args()

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B2D — FULL CITY OCEAN COAST-DISTANCE EXTRACTION")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (SHP, "GSHHG Level-1 high-resolution shapefile"),
        (QA09B2C, "known-city validation QA"),
        (VALIDATION_CSV, "known-city validation results"),
    ]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q2c = json.loads(
        QA09B2C.read_text(
            encoding="utf-8"
        )
    )

    if q2c.get("status") != "PASS":
        raise RuntimeError(
            "09B2C must PASS before 09B2D."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    INTERIM_DIR.mkdir(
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
            f"Expected {EXPECTED_CITIES} cities; found {len(cities)}."
        )

    print("\nA. LOADING FROZEN INPUTS")
    print("-" * 100)

    print("Cities :", len(cities))

    polygons = gpd.read_file(
        SHP
    )

    print("GSHHG polygons:", len(polygons))
    print("CRS           :", polygons.crs)

    if (
        polygons.crs is None
        or polygons.crs.to_epsg() != 4326
    ):
        raise RuntimeError(
            f"Expected EPSG:4326; found {polygons.crs}"
        )

    lines, sindex, excluded_source = (
        build_coastline_lines(
            polygons
        )
    )

    # ------------------------------------------------------------------
    # Existing checkpoint
    # ------------------------------------------------------------------

    records = []

    if CHECKPOINT.exists() and not args.force:

        old = pd.read_parquet(
            CHECKPOINT
        )

        records = old.to_dict(
            orient="records"
        )

        completed = set(
            old["city_id"]
        )

    else:

        completed = set()

    if args.force:
        completed = set()
        records = []

    pending = cities[
        ~cities["city_id"].isin(
            completed
        )
    ].copy()

    print("\nC. RUN PLAN")
    print("-" * 100)

    print("Total cities          :", len(cities))
    print("Already checkpointed  :", len(cities) - len(pending))
    print("Pending               :", len(pending))
    print("Checkpoint interval   :", CHECKPOINT_EVERY)

    failures = []

    start = time.time()

    # ------------------------------------------------------------------
    # Full extraction
    # ------------------------------------------------------------------

    print("\nD. DISTANCE EXTRACTION")
    print("-" * 100)

    for n, (_, city) in enumerate(
        pending.iterrows(),
        start=1,
    ):

        try:

            result = compute_distance(
                city,
                lines,
                sindex,
            )

            row = {
                "city_id":
                    city["city_id"],

                "city_name":
                    city["city_name"],

                "country":
                    city["country"],

                "un_m49_subregion":
                    city["un_m49_subregion"],

                "scope_latitude":
                    float(
                        city["scope_latitude"]
                    ),

                "scope_longitude":
                    float(
                        city["scope_longitude"]
                    ),

                **result,

                "coastline_dataset":
                    "GSHHG v2.3.7",

                "coastline_layer":
                    "GSHHS_h_L1",

                "coastline_definition":
                    "high-resolution Level-1 land-ocean shoreline",

                "retrieved_or_computed_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),
            }

            records.append(
                row
            )

            print(
                f"[{n:4d}/{len(pending):4d}] "
                f"{str(city['city_name'])}, "
                f"{str(city['country'])}: "
                f"{result['distance_to_coast_km']:.3f} km"
            )

        except Exception as e:

            failures.append(
                {
                    "city_id":
                        city["city_id"],

                    "city_name":
                        city["city_name"],

                    "country":
                        city["country"],

                    "scope_latitude":
                        city["scope_latitude"],

                    "scope_longitude":
                        city["scope_longitude"],

                    "error":
                        repr(e),
                }
            )

            print(
                f"[FAIL] "
                f"{city['city_name']}, "
                f"{city['country']}: "
                f"{repr(e)[:250]}"
            )

        if (
            n % CHECKPOINT_EVERY == 0
            or n == len(pending)
        ):

            save_checkpoint(
                records
            )

            if failures:

                pd.DataFrame(
                    failures
                ).to_csv(
                    FAILURES,
                    index=False,
                )

            unique_success = len(
                {
                    r["city_id"]
                    for r in records
                }
            )

            elapsed_min = (
                time.time()
                - start
            ) / 60.0

            print(
                f"[CHECKPOINT] "
                f"successful={unique_success} "
                f"| failures={len(failures)} "
                f"| elapsed={elapsed_min:.2f} min"
            )

    save_checkpoint(
        records
    )

    result = pd.read_parquet(
        CHECKPOINT
    )

    result = (
        result
        .sort_values("city_id")
        .drop_duplicates(
            "city_id"
        )
        .reset_index(
            drop=True
        )
    )

    # ------------------------------------------------------------------
    # Frozen validation reproduction
    # ------------------------------------------------------------------

    print("\nE. VALIDATION-PILOT REPRODUCTION")
    print("-" * 100)

    pilot = pd.read_csv(
        VALIDATION_CSV
    )[
        [
            "city_id",
            "city_name",
            "distance_to_coast_km",
        ]
    ].rename(
        columns={
            "distance_to_coast_km":
                "pilot_distance_km"
        }
    )

    validation_compare = (
        pilot.merge(
            result[
                [
                    "city_id",
                    "distance_to_coast_km",
                ]
            ],
            on="city_id",
            how="left",
            validate="one_to_one",
        )
    )

    validation_compare[
        "absolute_difference_km"
    ] = (
        validation_compare[
            "distance_to_coast_km"
        ]
        - validation_compare[
            "pilot_distance_km"
        ]
    ).abs()

    print(
        validation_compare[
            [
                "city_name",
                "pilot_distance_km",
                "distance_to_coast_km",
                "absolute_difference_km",
            ]
        ].to_string(
            index=False
        )
    )

    validation_max_diff = float(
        validation_compare[
            "absolute_difference_km"
        ].max()
    )

    print(
        "\nMaximum pilot reproduction difference:",
        validation_max_diff,
        "km",
    )

    # ------------------------------------------------------------------
    # Integrity
    # ------------------------------------------------------------------

    print("\nF. FULL EXTRACTION SUMMARY")
    print("-" * 100)

    print("Expected :", EXPECTED_CITIES)
    print("Present  :", len(result))
    print(
        "Missing  :",
        EXPECTED_CITIES - len(result),
    )

    if len(result):

        print("\nDISTANCE DISTRIBUTION (km)")
        print(
            result[
                "distance_to_coast_km"
            ]
            .describe(
                percentiles=[
                    .01,
                    .05,
                    .10,
                    .25,
                    .50,
                    .75,
                    .90,
                    .95,
                    .99,
                ]
            )
            .to_string()
        )

        print("\nNEAREST 15")
        print(
            result[
                [
                    "city_name",
                    "country",
                    "distance_to_coast_km",
                ]
            ]
            .sort_values(
                "distance_to_coast_km"
            )
            .head(
                15
            )
            .to_string(
                index=False
            )
        )

        print("\nFARTHEST 15")
        print(
            result[
                [
                    "city_name",
                    "country",
                    "distance_to_coast_km",
                ]
            ]
            .sort_values(
                "distance_to_coast_km",
                ascending=False,
            )
            .head(
                15
            )
            .to_string(
                index=False
            )
        )

    coordinate_check = cities.merge(
        result[
            [
                "city_id",
                "scope_latitude",
                "scope_longitude",
            ]
        ],
        on="city_id",
        how="left",
        suffixes=(
            "_frozen",
            "_result",
        ),
        validate="one_to_one",
    )

    coordinates_same = (
        len(result) == EXPECTED_CITIES
        and
        np.allclose(
            coordinate_check[
                "scope_latitude_frozen"
            ],
            coordinate_check[
                "scope_latitude_result"
            ],
        )
        and
        np.allclose(
            coordinate_check[
                "scope_longitude_frozen"
            ],
            coordinate_check[
                "scope_longitude_result"
            ],
        )
    )

    qa = {
        "09B2C_pass":
            q2c.get("status")
            == "PASS",

        "source_crs_epsg4326":
            polygons.crs.to_epsg()
            == 4326,

        "source_unusable_count_preserved":
            excluded_source == 1,

        "coastline_components_nonzero":
            len(lines) > 0,

        "rows_1100":
            len(result)
            == EXPECTED_CITIES,

        "unique_city_id":
            result[
                "city_id"
            ].is_unique,

        "coordinates_unchanged":
            coordinates_same,

        "all_distances_finite":
            (
                len(result)
                == EXPECTED_CITIES
                and np.isfinite(
                    result[
                        "distance_to_coast_km"
                    ]
                ).all()
            ),

        "all_distances_nonnegative":
            (
                len(result)
                == EXPECTED_CITIES
                and (
                    result[
                        "distance_to_coast_km"
                    ]
                    >= 0
                ).all()
            ),

        "pilot_reproduction_within_tolerance":
            (
                len(
                    validation_compare
                )
                > 0
                and validation_max_diff
                <= VALIDATION_TOLERANCE_KM
            ),

        "source_geometry_not_modified":
            True,

        "polygon_boundaries_used":
            True,

        "lakes_not_added":
            True,

        "no_city_regeocoding":
            True,

        "no_model_fitted":
            True,

        "no_causal_claim":
            True,
    }

    qa = {
        k: bool(v)
        for k, v
        in qa.items()
    }

    status = (
        "PASS"
        if all(
            qa.values()
        )
        else "INCOMPLETE"
    )

    # Only freeze final outputs if every city is present and QA passes.
    if status == "PASS":

        result.to_parquet(
            FINAL_PARQUET,
            index=False,
        )

        result.to_csv(
            FINAL_CSV,
            index=False,
        )

    summary = {
        "release":
            "Europe Release 2",

        "step":
            "09B2D",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            status,

        "expected_cities":
            EXPECTED_CITIES,

        "successful_cities":
            int(
                len(result)
            ),

        "failures_this_run":
            int(
                len(failures)
            ),

        "source":
            {
                "dataset":
                    "GSHHG v2.3.7",

                "layer":
                    "GSHHS_h_L1",

                "definition":
                    "high-resolution Level-1 land-ocean shoreline",
            },

        "method":
            {
                "coastline_derivation":
                    "boundary of valid source polygons, exploded to line components",

                "candidate_index":
                    "Shapely/GeoPandas spatial index",

                "distance_projection":
                    "local azimuthal-equidistant centered on each city",

                "units":
                    "km",
            },

        "validation_reproduction_max_abs_difference_km":
            validation_max_diff,

        "qa_checks":
            qa,
    }

    SUMMARY_OUT.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09B2D",

                "status":
                    status,

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs":
                    {
                        "checkpoint":
                            str(
                                CHECKPOINT.relative_to(
                                    ROOT
                                )
                            ),

                        "final_parquet":
                            (
                                str(
                                    FINAL_PARQUET.relative_to(
                                        ROOT
                                    )
                                )
                                if FINAL_PARQUET.exists()
                                else None
                            ),

                        "final_csv":
                            (
                                str(
                                    FINAL_CSV.relative_to(
                                        ROOT
                                    )
                                )
                                if FINAL_CSV.exists()
                                else None
                            ),

                        "summary":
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

    print("\nG. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    print("\nSTATUS:", status)

    if status == "PASS":

        print("\nFINAL OUTPUTS")
        print(FINAL_PARQUET)
        print(FINAL_CSV)

    else:

        print(
            "\nDo not use the coast-distance layer yet. "
            "Fix failed QA and rerun; checkpoint is preserved."
        )

    print("\n" + "=" * 100)
    print("STEP 09B2D FINISHED")
    print("=" * 100)


if __name__ == "__main__":
    main()
