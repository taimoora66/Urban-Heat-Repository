"""
ORBIDENSE
European Heat Research Platform

PHASE 2A
ERA5 2 m Air Temperature
Regional Retrieval Test

Purpose
-------
Test whether a spatial ERA5 hourly request can retrieve
2 metre air temperature for a European regional box.

This is intentionally a SMALL test before requesting the
full European JJA 2024 domain.

Dataset
-------
ERA5 hourly data on single levels

Variable
--------
2m_temperature

Test period
-----------
1-2 June 2024

Test area
---------
Northern Italy / Alpine region

Output
------
work/raw/europe/era5_air_temperature/
    era5_t2m_test_northern_italy_2024_06_01_02.nc
"""

from __future__ import annotations

from pathlib import Path
import sys
import traceback

import cdsapi


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "era5_t2m_test_northern_italy_2024_06_01_02.nc"
)


# ============================================================
# CDS DATASET
# ============================================================

DATASET = "reanalysis-era5-single-levels"


# ============================================================
# TEST DOMAIN
# ============================================================

# CDS area order:
# [North, West, South, East]
#
# This box covers northern Italy and nearby Alpine areas.
#
AREA = [
    47.5,   # north
    6.0,    # west
    43.0,   # south
    14.0,   # east
]


# ============================================================
# REQUEST
# ============================================================

REQUEST = {

    "product_type": [
        "reanalysis",
    ],

    "variable": [
        "2m_temperature",
    ],

    "year": [
        "2024",
    ],

    "month": [
        "06",
    ],

    "day": [
        "01",
        "02",
    ],

    "time": [
        "00:00",
        "01:00",
        "02:00",
        "03:00",
        "04:00",
        "05:00",
        "06:00",
        "07:00",
        "08:00",
        "09:00",
        "10:00",
        "11:00",
        "12:00",
        "13:00",
        "14:00",
        "15:00",
        "16:00",
        "17:00",
        "18:00",
        "19:00",
        "20:00",
        "21:00",
        "22:00",
        "23:00",
    ],

    "data_format": "netcdf",

    "download_format": "unarchived",

    "area": AREA,
}


# ============================================================
# DISPLAY
# ============================================================

def print_header() -> None:

    print("=" * 62)

    print(
        "ORBIDENSE ERA5 AIR TEMPERATURE"
    )

    print(
        "REGIONAL RETRIEVAL TEST"
    )

    print("=" * 62)

    print()

    print(
        "DATASET:",
        DATASET,
    )

    print(
        "VARIABLE:",
        "2m_temperature",
    )

    print(
        "PERIOD:",
        "2024-06-01 to 2024-06-02",
    )

    print(
        "EXPECTED HOURS:",
        48,
    )

    print(
        "AREA:",
        AREA,
    )

    print()

    print(
        "OUTPUT:"
    )

    print(
        OUTPUT_FILE
    )

    print()


# ============================================================
# MAIN DOWNLOAD
# ============================================================

def main() -> None:

    print_header()

    if OUTPUT_FILE.exists():

        existing_size = (
            OUTPUT_FILE.stat().st_size
        )

        print(
            "EXISTING FILE DETECTED"
        )

        print(
            "SIZE:",
            existing_size,
            "bytes",
        )

        if existing_size > 0:

            print()
            print(
                "Removing existing test file "
                "before fresh retrieval..."
            )

            OUTPUT_FILE.unlink()

    print()

    print(
        "CONNECTING TO COPERNICUS CDS..."
    )

    client = cdsapi.Client()

    print(
        "CDS CLIENT: PASS"
    )

    print()

    print(
        "SUBMITTING REGIONAL ERA5 REQUEST..."
    )

    print()

    client.retrieve(
        DATASET,
        REQUEST,
        str(
            OUTPUT_FILE
        ),
    )

    print()

    if not OUTPUT_FILE.exists():

        raise FileNotFoundError(
            f"Expected output was not created: "
            f"{OUTPUT_FILE}"
        )

    size_bytes = (
        OUTPUT_FILE.stat().st_size
    )

    if size_bytes <= 0:

        raise RuntimeError(
            "Downloaded file has zero size."
        )

    size_mb = (
        size_bytes
        /
        1024
        /
        1024
    )

    print("=" * 62)

    print(
        "DOWNLOAD COMPLETE"
    )

    print("=" * 62)

    print()

    print(
        "OUTPUT:"
    )

    print(
        OUTPUT_FILE
    )

    print()

    print(
        "SIZE:",
        f"{size_mb:.2f}",
        "MB",
    )

    print()

    print(
        "ERA5 AIR TEMPERATURE REGIONAL TEST: PASS"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print()

        print(
            "DOWNLOAD INTERRUPTED BY USER"
        )

        sys.exit(
            130
        )

    except Exception as exc:

        print()

        print("=" * 62)

        print(
            "ERA5 AIR TEMPERATURE REGIONAL TEST: FAILED"
        )

        print("=" * 62)

        print()

        print(
            type(exc).__name__
        )

        print(
            str(exc)
        )

        print()

        traceback.print_exc()

        sys.exit(
            1
        )