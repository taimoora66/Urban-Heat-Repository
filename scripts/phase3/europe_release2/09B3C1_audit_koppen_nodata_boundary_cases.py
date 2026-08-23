"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B3C1 — AUDIT KÖPPEN-GEIGER NODATA / COASTAL BOUNDARY CASES

Purpose
-------
Step 09B3C directly sampled the validated historical 1991-2020 0.01°
Köppen-Geiger raster at 1,100 frozen city coordinates.

Most cities received a valid class, but some coastal points returned
nodata (0), which is expected where the exact frozen point lands on an
ocean pixel.

This audit DOES NOT impute or freeze replacement classes.

For each nodata city it:
1. preserves the original frozen coordinate;
2. inspects square raster neighborhoods of increasing size;
3. identifies valid (>0) Köppen cells;
4. computes nearest valid-cell center distance;
5. decodes the nearest valid class;
6. summarizes local class composition;
7. quantifies whether the local valid neighborhood supports a stable class;
8. writes a review table for the later decision step.

No manual override.
No nearest-cell substitution into the authoritative dataset.
No city coordinate change.
No model fitting.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

RASTER = (
    P3 / "covariates" / "koppen_geiger"
    / "historical_1991_2020_0p01"
    / "koppen_geiger_0p01.tif"
)

LEGEND = (
    P3 / "covariates" / "koppen_geiger"
    / "historical_1991_2020_0p01"
    / "legend.txt"
)

FLAGS_09B3C = (
    P3 / "covariates" / "koppen_geiger" / "qa"
    / "koppen_geiger_sampling_flags.csv"
)

SUMMARY_09B3C = (
    P3 / "covariates" / "koppen_geiger" / "qa"
    / "koppen_geiger_sampling_summary.json"
)

QA09B3B2 = (
    P3 / "qa"
    / "step09B3B2_corrected_koppen_crs_validation_qa.json"
)

OUT_DIR = (
    P3 / "covariates" / "koppen_geiger" / "qa"
)
QA_DIR = P3 / "qa"

AUDIT_OUT = OUT_DIR / "koppen_geiger_nodata_boundary_audit.parquet"
AUDIT_CSV = OUT_DIR / "koppen_geiger_nodata_boundary_audit.csv"
NEIGHBORHOOD_OUT = OUT_DIR / "koppen_geiger_nodata_neighborhood_composition.csv"
SUMMARY_OUT = OUT_DIR / "koppen_geiger_nodata_boundary_summary.json"
QA_OUT = QA_DIR / "step09B3C1_koppen_nodata_boundary_audit_qa.json"

EXPECTED_CITIES = 1100

# Pixel half-widths. For a 0.01° raster, these correspond to windows:
# radius 1 -> 3x3
# radius 2 -> 5x5
# radius 5 -> 11x11
# radius 10 -> 21x21
SEARCH_RADII_PIXELS = [1, 2, 5, 10]

# Guardrails for later interpretation only; this step does not impute.
VERY_NEAR_KM = 3.0
NEAR_KM = 10.0
STRONG_LOCAL_SHARE = 0.70


def parse_legend(path: Path) -> pd.DataFrame:
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    pattern = re.compile(
        r"^\s*(\d+)\s*:\s*"
        r"([A-Za-z]+)\s+"
        r"(.+?)\s*"
        r"\[(\d+)\s+(\d+)\s+(\d+)\]\s*$"
    )

    rows = []

    for line in text.splitlines():
        m = pattern.match(line)

        if not m:
            continue

        rows.append({
            "koppen_code": int(m.group(1)),
            "koppen_class": m.group(2).strip(),
            "koppen_description": m.group(3).strip(),
        })

    legend = pd.DataFrame(rows)

    if legend.empty:
        raise RuntimeError("Legend could not be parsed.")

    return legend


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088

    p1 = math.radians(lat1)
    p2 = math.radians(lat2)

    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(p1)
        * math.cos(p2)
        * math.sin(dlambda / 2) ** 2
    )

    return 2 * r * math.asin(math.sqrt(a))


def valid_codes(arr: np.ndarray, nodata):
    flat = arr.ravel()

    mask = np.isfinite(flat)

    if nodata is not None:
        mask &= flat != nodata

    mask &= flat > 0

    return flat[mask].astype(int)


def window_for_center(row, col, radius, width, height):
    r0 = max(0, row - radius)
    r1 = min(height, row + radius + 1)

    c0 = max(0, col - radius)
    c1 = min(width, col + radius + 1)

    return Window(
        col_off=c0,
        row_off=r0,
        width=c1 - c0,
        height=r1 - r0,
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B3C1 — KÖPPEN NODATA / COASTAL BOUNDARY AUDIT")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (RASTER, "validated Köppen raster"),
        (LEGEND, "Köppen legend"),
        (FLAGS_09B3C, "09B3C sampling flags"),
        (SUMMARY_09B3C, "09B3C sampling summary"),
        (QA09B3B2, "09B3B2 QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q3b2 = json.loads(
        QA09B3B2.read_text(encoding="utf-8")
    )

    if q3b2.get("status") != "PASS":
        raise RuntimeError(
            "09B3B2 must PASS before 09B3C1."
        )

    summary_3c = json.loads(
        SUMMARY_09B3C.read_text(encoding="utf-8")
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
                "regime",
            ]
        ]
        .drop_duplicates("city_id")
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    flags = pd.read_csv(
        FLAGS_09B3C
    )

    legend = parse_legend(
        LEGEND
    )

    legend_map = (
        legend
        .set_index("koppen_code")
        .to_dict(orient="index")
    )

    print("\nA. INPUT REVIEW")
    print("-" * 100)

    print("Frozen cities       :", len(cities))
    print("09B3C flagged rows  :", len(flags))
    print(
        "09B3C nodata samples:",
        summary_3c.get("nodata_samples"),
    )
    print(
        "09B3C unknown codes :",
        summary_3c.get("unknown_codes"),
    )

    nodata_flags = flags[
        flags["koppen_is_nodata"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"])
    ].copy()

    if len(nodata_flags) == 0:
        raise RuntimeError(
            "No nodata cases found to audit."
        )

    audit_rows = []
    composition_rows = []

    with rasterio.open(RASTER) as src:

        nodata = src.nodata
        transform = src.transform
        width = src.width
        height = src.height

        print("\nB. NODATA CITY BOUNDARY AUDIT")
        print("-" * 100)

        for _, flag in nodata_flags.iterrows():

            city_match = cities[
                cities["city_id"].astype(str)
                == str(flag["city_id"]).replace(".0", "")
            ]

            if len(city_match) != 1:
                # Fallback by exact city/country if CSV dtype formatting differs.
                city_match = cities[
                    cities["city_name"].astype(str).eq(
                        str(flag["city_name"])
                    )
                    & cities["country"].astype(str).eq(
                        str(flag["country"])
                    )
                ]

            if len(city_match) != 1:
                raise RuntimeError(
                    f"Could not uniquely match flagged city: "
                    f"{flag['city_name']}, {flag['country']}"
                )

            city = city_match.iloc[0]

            lat = float(city["scope_latitude"])
            lon = float(city["scope_longitude"])

            row_idx, col_idx = src.index(
                lon,
                lat,
            )

            direct = src.read(
                1,
                window=Window(
                    col_idx,
                    row_idx,
                    1,
                    1,
                ),
            )[0, 0]

            nearest = None
            selected_radius = None
            stable_radius = None
            stable_mode_code = None
            stable_mode_share = None

            for radius in SEARCH_RADII_PIXELS:

                win = window_for_center(
                    row_idx,
                    col_idx,
                    radius,
                    width,
                    height,
                )

                arr = src.read(
                    1,
                    window=win,
                    boundless=False,
                )

                codes = valid_codes(
                    arr,
                    nodata,
                )

                total_cells = int(
                    arr.size
                )

                valid_count = int(
                    len(codes)
                )

                if valid_count > 0:

                    vc = (
                        pd.Series(codes)
                        .value_counts()
                        .sort_values(
                            ascending=False
                        )
                    )

                    mode_code = int(
                        vc.index[0]
                    )

                    mode_count = int(
                        vc.iloc[0]
                    )

                    mode_share = (
                        mode_count
                        / valid_count
                    )

                    for code, count in vc.items():

                        info = legend_map.get(
                            int(code),
                            {}
                        )

                        composition_rows.append({
                            "city_id":
                                city["city_id"],

                            "city_name":
                                city["city_name"],

                            "country":
                                city["country"],

                            "radius_pixels":
                                radius,

                            "window_size":
                                f"{2*radius+1}x{2*radius+1}",

                            "valid_cells":
                                valid_count,

                            "total_cells":
                                total_cells,

                            "valid_fraction":
                                valid_count
                                / total_cells,

                            "koppen_code":
                                int(code),

                            "koppen_class":
                                info.get(
                                    "koppen_class"
                                ),

                            "koppen_description":
                                info.get(
                                    "koppen_description"
                                ),

                            "cells":
                                int(count),

                            "within_valid_share":
                                float(
                                    count
                                    / valid_count
                                ),
                        })

                    if (
                        stable_radius is None
                        and mode_share
                        >= STRONG_LOCAL_SHARE
                    ):
                        stable_radius = radius
                        stable_mode_code = mode_code
                        stable_mode_share = float(
                            mode_share
                        )

                # Search every cell center in this window for nearest valid cell.
                if nearest is None and valid_count > 0:

                    arr_rows, arr_cols = np.where(
                        np.isfinite(arr)
                        & (arr > 0)
                        & (
                            True
                            if nodata is None
                            else (arr != nodata)
                        )
                    )

                    for rr, cc in zip(
                        arr_rows,
                        arr_cols,
                    ):

                        global_row = int(
                            win.row_off
                            + rr
                        )

                        global_col = int(
                            win.col_off
                            + cc
                        )

                        cell_lon, cell_lat = (
                            rasterio.transform.xy(
                                transform,
                                global_row,
                                global_col,
                                offset="center",
                            )
                        )

                        d = haversine_km(
                            lat,
                            lon,
                            float(cell_lat),
                            float(cell_lon),
                        )

                        code = int(
                            arr[
                                rr,
                                cc
                            ]
                        )

                        candidate = {
                            "distance_km":
                                float(d),

                            "koppen_code":
                                code,

                            "cell_latitude":
                                float(
                                    cell_lat
                                ),

                            "cell_longitude":
                                float(
                                    cell_lon
                                ),
                        }

                        if (
                            nearest is None
                            or candidate[
                                "distance_km"
                            ]
                            < nearest[
                                "distance_km"
                            ]
                        ):
                            nearest = candidate
                            selected_radius = radius

            if nearest is None:
                nearest_code = None
                nearest_class = None
                nearest_desc = None
                nearest_distance = None
                nearest_cell_lat = None
                nearest_cell_lon = None
            else:
                nearest_code = int(
                    nearest["koppen_code"]
                )

                info = legend_map.get(
                    nearest_code,
                    {}
                )

                nearest_class = info.get(
                    "koppen_class"
                )

                nearest_desc = info.get(
                    "koppen_description"
                )

                nearest_distance = float(
                    nearest["distance_km"]
                )

                nearest_cell_lat = float(
                    nearest["cell_latitude"]
                )

                nearest_cell_lon = float(
                    nearest["cell_longitude"]
                )

            if stable_mode_code is not None:
                stable_info = legend_map.get(
                    int(stable_mode_code),
                    {}
                )

                stable_class = stable_info.get(
                    "koppen_class"
                )
            else:
                stable_class = None

            nearest_matches_stable = (
                nearest_code is not None
                and stable_mode_code is not None
                and nearest_code
                == stable_mode_code
            )

            if nearest_distance is None:
                review_class = (
                    "NO_VALID_CLASS_WITHIN_10_PIXELS"
                )
            elif (
                nearest_distance <= VERY_NEAR_KM
                and nearest_matches_stable
            ):
                review_class = (
                    "VERY_NEAR_AND_LOCALLY_STABLE"
                )
            elif (
                nearest_distance <= NEAR_KM
                and nearest_matches_stable
            ):
                review_class = (
                    "NEAR_AND_LOCALLY_STABLE"
                )
            elif nearest_distance <= NEAR_KM:
                review_class = (
                    "NEAR_BUT_CLASS_BOUNDARY_AMBIGUOUS"
                )
            else:
                review_class = (
                    "DISTANT_FROM_VALID_LAND_CLASS"
                )

            audit_rows.append({
                "city_id":
                    city["city_id"],

                "city_name":
                    city["city_name"],

                "country":
                    city["country"],

                "un_m49_subregion":
                    city["un_m49_subregion"],

                "regime":
                    city["regime"],

                "scope_latitude":
                    lat,

                "scope_longitude":
                    lon,

                "direct_raster_code":
                    int(direct),

                "direct_is_nodata":
                    bool(
                        direct == nodata
                        if nodata is not None
                        else direct <= 0
                    ),

                "nearest_valid_distance_km":
                    nearest_distance,

                "nearest_valid_code":
                    nearest_code,

                "nearest_valid_class":
                    nearest_class,

                "nearest_valid_description":
                    nearest_desc,

                "nearest_valid_cell_latitude":
                    nearest_cell_lat,

                "nearest_valid_cell_longitude":
                    nearest_cell_lon,

                "nearest_found_radius_pixels":
                    selected_radius,

                "first_stable_radius_pixels":
                    stable_radius,

                "stable_mode_code":
                    stable_mode_code,

                "stable_mode_class":
                    stable_class,

                "stable_mode_share":
                    stable_mode_share,

                "nearest_matches_stable_mode":
                    bool(
                        nearest_matches_stable
                    ),

                "review_class":
                    review_class,
            })

            print(
                f"{str(city['city_name']):28s} "
                f"| nearest={nearest_distance if nearest_distance is not None else np.nan:7.3f} km "
                f"| nearest={str(nearest_class):4s} "
                f"| stable={str(stable_class):4s} "
                f"| share={stable_mode_share if stable_mode_share is not None else np.nan:5.3f} "
                f"| {review_class}"
            )

    audit = pd.DataFrame(
        audit_rows
    )

    composition = pd.DataFrame(
        composition_rows
    )

    audit.to_parquet(
        AUDIT_OUT,
        index=False,
    )

    audit.to_csv(
        AUDIT_CSV,
        index=False,
    )

    composition.to_csv(
        NEIGHBORHOOD_OUT,
        index=False,
    )

    print("\nC. REVIEW-CLASS SUMMARY")
    print("-" * 100)

    review_summary = (
        audit[
            "review_class"
        ]
        .value_counts(
            dropna=False
        )
        .rename_axis(
            "review_class"
        )
        .reset_index(
            name="cities"
        )
    )

    print(
        review_summary.to_string(
            index=False
        )
    )

    print("\nD. NEAREST VALID CLASS SUMMARY")
    print("-" * 100)

    nearest_summary = (
        audit.groupby(
            [
                "nearest_valid_class",
                "review_class",
            ],
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            ),
            median_distance_km=(
                "nearest_valid_distance_km",
                "median",
            ),
            max_distance_km=(
                "nearest_valid_distance_km",
                "max",
            ),
        )
        .reset_index()
    )

    print(
        nearest_summary.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    nodata_expected = int(
        summary_3c.get(
            "nodata_samples",
            len(nodata_flags),
        )
    )

    direct_all_nodata = bool(
        audit[
            "direct_is_nodata"
        ].all()
    )

    all_have_nearest = bool(
        audit[
            "nearest_valid_distance_km"
        ].notna()
        .all()
    )

    all_nearest_codes_decoded = bool(
        audit[
            "nearest_valid_class"
        ].notna()
        .all()
    )

    coordinates_match = (
        audit.merge(
            cities[
                [
                    "city_id",
                    "scope_latitude",
                    "scope_longitude",
                ]
            ],
            on="city_id",
            suffixes=(
                "_audit",
                "_frozen",
            ),
            validate="one_to_one",
        )
    )

    coords_same = bool(
        np.allclose(
            coordinates_match[
                "scope_latitude_audit"
            ],
            coordinates_match[
                "scope_latitude_frozen"
            ],
            rtol=0,
            atol=1e-12,
        )
        and
        np.allclose(
            coordinates_match[
                "scope_longitude_audit"
            ],
            coordinates_match[
                "scope_longitude_frozen"
            ],
            rtol=0,
            atol=1e-12,
        )
    )

    qa = {
        "09B3B2_pass":
            q3b2.get(
                "status"
            )
            == "PASS",

        "frozen_city_rows_1100":
            len(cities)
            == EXPECTED_CITIES,

        "flagged_nodata_count_matches_09B3C":
            len(audit)
            == nodata_expected,

        "all_audited_direct_cells_are_nodata":
            direct_all_nodata,

        "all_audited_cities_have_nearest_valid_cell":
            all_have_nearest,

        "all_nearest_valid_codes_decoded":
            all_nearest_codes_decoded,

        "coordinates_unchanged":
            coords_same,

        "audit_output_written":
            AUDIT_OUT.exists(),

        "composition_output_written":
            NEIGHBORHOOD_OUT.exists(),

        "no_authoritative_class_imputation":
            True,

        "no_city_coordinate_change":
            True,

        "no_manual_override":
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

    failed = [
        k
        for k, v
        in qa.items()
        if not v
    ]

    summary = {
        "release":
            "Europe Release 2",

        "step":
            "09B3C1",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS"
            if not failed
            else "REVIEW_REQUIRED",

        "nodata_cities_audited":
            int(
                len(audit)
            ),

        "nearest_valid_distance_km": {
            "min":
                float(
                    audit[
                        "nearest_valid_distance_km"
                    ].min()
                ),

            "median":
                float(
                    audit[
                        "nearest_valid_distance_km"
                    ].median()
                ),

            "max":
                float(
                    audit[
                        "nearest_valid_distance_km"
                    ].max()
                ),
        },

        "review_class_counts":
            {
                str(k): int(v)
                for k, v
                in audit[
                    "review_class"
                ]
                .value_counts()
                .items()
            },

        "nearest_matches_stable_mode_count":
            int(
                audit[
                    "nearest_matches_stable_mode"
                ].sum()
            ),

        "guardrail": (
            "This audit generates candidate nearest-land classes only for "
            "boundary sensitivity. It does not modify the authoritative "
            "Köppen-Geiger city classification."
        ),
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
                    "09B3C1",

                "status":
                    "PASS"
                    if not failed
                    else "REVIEW_REQUIRED",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs": {
                    "boundary_audit_parquet":
                        str(
                            AUDIT_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "boundary_audit_csv":
                        str(
                            AUDIT_CSV.relative_to(
                                ROOT
                            )
                        ),

                    "neighborhood_composition":
                        str(
                            NEIGHBORHOOD_OUT.relative_to(
                                ROOT
                            )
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

    print("\nE. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    if failed:
        raise RuntimeError(
            "STEP 09B3C1 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    print(AUDIT_OUT)
    print(AUDIT_CSV)
    print(NEIGHBORHOOD_OUT)
    print(SUMMARY_OUT)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B3C1 COMPLETE — NODATA BOUNDARY AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
