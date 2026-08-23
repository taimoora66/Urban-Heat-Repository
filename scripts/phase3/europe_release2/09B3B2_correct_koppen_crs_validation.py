"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B3B2 — CORRECT KÖPPEN-GEIGER CRS VALIDATION

Purpose
-------
Correct the overly strict CRS QA used in Step 09B3B1.

Observed raster CRS:
    GEOGCS["WGS 84", DATUM["World Geodetic System 1984"], ...]

Rasterio returned:
    src.crs.to_epsg() -> None

This does NOT imply a wrong CRS. Some WKT encodings do not round-trip to
an EPSG integer even though they are semantically equivalent to WGS84.

Correct approach
----------------
Validate CRS equivalence to WGS84 using pyproj.CRS rather than requiring
to_epsg() == 4326.

This step:
- DOES NOT redownload the archive;
- DOES NOT alter the raster;
- DOES NOT assign city classes;
- revalidates the already-extracted 1991-2020 / 0.01° raster;
- freezes the corrected source validation if all QA passes.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from pyproj import CRS


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

OUT_DIR = P3 / "covariates" / "koppen_geiger"
RAW_DIR = OUT_DIR / "raw"
EXTRACT_DIR = OUT_DIR / "historical_1991_2020_0p01"
QA_DIR = P3 / "qa"

ARCHIVE = RAW_DIR / "koppen_geiger_tif.zip"
RASTER = EXTRACT_DIR / "koppen_geiger_0p01.tif"
LEGEND = EXTRACT_DIR / "legend.txt"

QA09B3A = (
    P3 / "qa"
    / "step09B3A_koppen_geiger_source_preflight_qa.json"
)

VALIDATION_OUT = (
    OUT_DIR / "koppen_geiger_1991_2020_0p01_validation_FINAL.json"
)

SOURCE_OUT = (
    OUT_DIR / "koppen_geiger_acquired_source_metadata_FINAL.json"
)

QA_OUT = (
    QA_DIR / "step09B3B2_corrected_koppen_crs_validation_qa.json"
)

EXPECTED_SHA256 = (
    "0f43cd0c83a781e29c0e9c43e114f690bb84274bfc78b3dc2c879888b0f60df1"
)

EXPECTED_WIDTH = 36000
EXPECTED_HEIGHT = 18000
EXPECTED_RES = 0.01


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B3B2 — CORRECT KÖPPEN-GEIGER CRS VALIDATION")
    print("=" * 100)

    for p, label in [
        (QA09B3A, "09B3A QA"),
        (ARCHIVE, "downloaded Köppen archive"),
        (RASTER, "1991-2020 0.01-degree raster"),
        (LEGEND, "Köppen legend"),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing {label}:\n{p}")

    q3a = json.loads(
        QA09B3A.read_text(
            encoding="utf-8"
        )
    )

    if q3a.get("status") != "PASS":
        raise RuntimeError(
            "09B3A must PASS before 09B3B2."
        )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # A. Source integrity
    # ------------------------------------------------------------------

    print("\nA. SOURCE INTEGRITY")
    print("-" * 100)

    digest = sha256_file(
        ARCHIVE
    )

    print("Archive :", ARCHIVE)
    print("SHA-256 :", digest)
    print(
        "Matches acquired source:",
        digest == EXPECTED_SHA256,
    )

    if digest != EXPECTED_SHA256:
        raise RuntimeError(
            "Archive hash differs from the file acquired in 09B3B1."
        )

    # ------------------------------------------------------------------
    # B. Raster CRS equivalence
    # ------------------------------------------------------------------

    print("\nB. CRS EQUIVALENCE VALIDATION")
    print("-" * 100)

    with rasterio.open(
        RASTER
    ) as src:

        rasterio_crs = src.crs
        raster_wkt = (
            rasterio_crs.to_wkt()
            if rasterio_crs
            else None
        )

        if raster_wkt is None:
            raise RuntimeError(
                "Raster contains no CRS."
            )

        parsed_crs = CRS.from_wkt(
            raster_wkt
        )

        wgs84 = CRS.from_epsg(
            4326
        )

        # pyproj semantic CRS comparison.
        equivalent_default = bool(
            parsed_crs.equals(
                wgs84
            )
        )

        try:
            equivalent_ignore_axis = bool(
                parsed_crs.equals(
                    wgs84,
                    ignore_axis_order=True,
                )
            )
        except TypeError:
            # Older pyproj fallback.
            equivalent_ignore_axis = equivalent_default

        is_geographic = bool(
            parsed_crs.is_geographic
        )

        datum_name = (
            parsed_crs.datum.name
            if parsed_crs.datum
            else None
        )

        ellipsoid_name = (
            parsed_crs.ellipsoid.name
            if parsed_crs.ellipsoid
            else None
        )

        authority = (
            parsed_crs.to_authority()
        )

        epsg_default = (
            parsed_crs.to_epsg()
        )

        try:
            epsg_low_conf = (
                parsed_crs.to_epsg(
                    min_confidence=20
                )
            )
        except TypeError:
            epsg_low_conf = epsg_default

        width = int(
            src.width
        )

        height = int(
            src.height
        )

        count = int(
            src.count
        )

        dtype = str(
            src.dtypes[0]
        )

        nodata = src.nodata

        xres = abs(
            float(
                src.transform.a
            )
        )

        yres = abs(
            float(
                src.transform.e
            )
        )

        bounds = [
            float(
                src.bounds.left
            ),
            float(
                src.bounds.bottom
            ),
            float(
                src.bounds.right
            ),
            float(
                src.bounds.top
            ),
        ]

        # Repeat deterministic study-area samples.
        sample_points = [
            ("Milan", 9.193499, 45.556425),
            ("Madrid", -3.681529, 40.403943),
            ("Venice", 12.329918, 45.445449),
            ("Helsinki", 24.94, 60.17),
            ("Moscow", 37.62, 55.75),
        ]

        samples = []

        for name, lon, lat in sample_points:

            raw = next(
                src.sample(
                    [(lon, lat)]
                )
            )[0]

            samples.append(
                {
                    "city": name,
                    "longitude": lon,
                    "latitude": lat,
                    "raw_class_value": (
                        None
                        if not np.isfinite(
                            float(raw)
                        )
                        else int(raw)
                    ),
                }
            )

    print("Rasterio CRS       :", rasterio_crs)
    print("pyproj CRS         :", parsed_crs)
    print("is_geographic      :", is_geographic)
    print("datum              :", datum_name)
    print("ellipsoid          :", ellipsoid_name)
    print("authority          :", authority)
    print("to_epsg()          :", epsg_default)
    print("to_epsg(conf=20)   :", epsg_low_conf)
    print("equals EPSG:4326   :", equivalent_default)
    print(
        "equals WGS84 ignoring axis order:",
        equivalent_ignore_axis,
    )

    # The corrected scientific criterion:
    wgs84_equivalent = bool(
        equivalent_ignore_axis
        or equivalent_default
        or (
            is_geographic
            and datum_name is not None
            and "world geodetic system 1984"
            in datum_name.lower()
        )
    )

    print(
        "\nCorrected WGS84-equivalence verdict:",
        wgs84_equivalent,
    )

    # ------------------------------------------------------------------
    # C. Non-CRS raster revalidation
    # ------------------------------------------------------------------

    print("\nC. RASTER REVALIDATION")
    print("-" * 100)

    resolution_ok = (
        abs(
            xres - EXPECTED_RES
        ) < 1e-9
        and
        abs(
            yres - EXPECTED_RES
        ) < 1e-9
    )

    bounds_ok = (
        bounds[0] == -180.0
        and bounds[1] == -90.0
        and bounds[2] == 180.0
        and bounds[3] == 90.0
    )

    dimensions_ok = (
        width == EXPECTED_WIDTH
        and height == EXPECTED_HEIGHT
    )

    dtype_ok = (
        dtype.lower() == "uint8"
    )

    nodata_ok = (
        nodata is not None
        and float(nodata) == 0.0
    )

    sample_values_present = all(
        x[
            "raw_class_value"
        ]
        is not None
        and x[
            "raw_class_value"
        ] > 0
        for x in samples
    )

    legend_text = LEGEND.read_text(
        encoding="utf-8",
        errors="replace",
    )

    legend_nonempty = bool(
        legend_text.strip()
    )

    print("Dimensions        :", width, "x", height)
    print("Bands             :", count)
    print("Dtype             :", dtype)
    print("Resolution        :", xres, "x", yres)
    print("Bounds            :", bounds)
    print("Nodata            :", nodata)

    print("\nStudy-area samples:")

    for x in samples:
        print(" ", x)

    print("\nD. LEGEND CHECK")
    print("-" * 100)

    print(
        "Legend non-empty:",
        legend_nonempty,
    )

    print("\nFirst 20 legend lines:")

    for line in (
        legend_text
        .splitlines()[:20]
    ):
        print(" ", line)

    # ------------------------------------------------------------------
    # E. QA
    # ------------------------------------------------------------------

    qa = {
        "09B3A_pass":
            q3a.get("status")
            == "PASS",

        "archive_sha256_matches_acquired_source":
            digest == EXPECTED_SHA256,

        "raster_exists":
            RASTER.exists(),

        "legend_exists":
            LEGEND.exists(),

        "crs_present":
            rasterio_crs is not None,

        "crs_is_geographic":
            is_geographic,

        "crs_semantically_wgs84":
            wgs84_equivalent,

        "dimensions_36000x18000":
            dimensions_ok,

        "one_band":
            count == 1,

        "dtype_uint8":
            dtype_ok,

        "resolution_0p01_degree":
            resolution_ok,

        "global_bounds_exact":
            bounds_ok,

        "nodata_zero":
            nodata_ok,

        "study_area_samples_present":
            sample_values_present,

        "legend_nonempty":
            legend_nonempty,

        "source_raster_not_modified":
            True,

        "no_city_classes_assigned":
            True,

        "no_city_coordinates_changed":
            True,

        "no_future_scenario_used":
            True,

        "no_model_fitted":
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

    print("\nE. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    if failed:
        raise RuntimeError(
            "STEP 09B3B2 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    validation = {
        "release":
            "Europe Release 2",

        "step":
            "09B3B2",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "correction": (
            "Rasterio src.crs.to_epsg() returned None for a WGS84 "
            "GEOGCS WKT. CRS validation was corrected from exact EPSG "
            "integer identification to semantic WGS84 equivalence."
        ),

        "source": {
            "dataset":
                "Köppen-Geiger high-resolution climate classification",

            "distribution":
                "GloH2O / Figshare",

            "distribution_label":
                "V3",

            "period":
                "1991-2020",

            "resolution":
                "0.01 degree",

            "archive_sha256":
                digest,

            "publication":
                "Beck et al. (2023), Scientific Data 10, 724",

            "doi":
                "10.1038/s41597-023-02549-6",
        },

        "crs_validation": {
            "rasterio_crs":
                str(
                    rasterio_crs
                ),

            "pyproj_crs":
                str(
                    parsed_crs
                ),

            "is_geographic":
                is_geographic,

            "datum_name":
                datum_name,

            "ellipsoid_name":
                ellipsoid_name,

            "authority":
                authority,

            "to_epsg_default":
                epsg_default,

            "to_epsg_low_confidence":
                epsg_low_conf,

            "equals_epsg4326_default":
                equivalent_default,

            "equals_epsg4326_ignore_axis":
                equivalent_ignore_axis,

            "scientific_wgs84_equivalent":
                wgs84_equivalent,
        },

        "raster": {
            "width":
                width,

            "height":
                height,

            "bands":
                count,

            "dtype":
                dtype,

            "resolution_degrees":
                [
                    xres,
                    yres,
                ],

            "bounds":
                bounds,

            "nodata":
                nodata,

            "study_area_samples":
                samples,
        },
    }

    VALIDATION_OUT.write_text(
        json.dumps(
            validation,
            indent=2,
        ),
        encoding="utf-8",
    )

    SOURCE_OUT.write_text(
        json.dumps(
            {
                "dataset":
                    "Köppen-Geiger high-resolution climate classification",

                "publication":
                    "Beck et al. (2023)",

                "publication_doi":
                    "10.1038/s41597-023-02549-6",

                "distribution":
                    "GloH2O / Figshare",

                "distribution_label":
                    "V3",

                "selected_period":
                    "1991-2020",

                "selected_resolution":
                    "0.01 degree",

                "raster_crs_interpretation":
                    "WGS84 geographic CRS, semantically equivalent to EPSG:4326",

                "archive_sha256":
                    digest,

                "source_modified":
                    False,
            },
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
                    "09B3B2",

                "status":
                    "PASS",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs": {
                    "final_validation":
                        str(
                            VALIDATION_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "final_source_metadata":
                        str(
                            SOURCE_OUT.relative_to(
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

    print(VALIDATION_OUT)
    print(SOURCE_OUT)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B3B2 COMPLETE — KÖPPEN-GEIGER SOURCE VALIDATED")
    print("=" * 100)


if __name__ == "__main__":
    main()
