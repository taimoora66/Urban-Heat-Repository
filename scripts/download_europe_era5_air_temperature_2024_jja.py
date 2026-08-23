"""
ORBIDENSE
European Heat Research Platform

PHASE 2A
ERA5 2 m AIR TEMPERATURE
EUROPE JJA 2024 DOWNLOAD

Downloads:
    June 2024
    July 2024
    August 2024

Each month is stored independently so that:
    - requests remain manageable
    - failed months can be retried
    - monthly QA can be performed
    - the final JJA dataset can be consolidated reproducibly

Dataset:
    ERA5 hourly data on single levels

Variable:
    2 metre temperature

Output:
    work/raw/europe/era5_air_temperature/
"""

from __future__ import annotations

from pathlib import Path
import json
import sys
import time
import traceback

import cdsapi


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# DIRECTORIES
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature"
)

REQUEST_DIR = (
    PROJECT_ROOT
    / "work"
    / "metadata"
    / "requests"
    / "europe_air_temperature_2024_jja"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REQUEST_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# DATASET
# ============================================================

DATASET = "reanalysis-era5-single-levels"

VARIABLE = "2m_temperature"

YEAR = "2024"


# ============================================================
# EUROPE DOMAIN
# ============================================================
#
# CDS area order:
#
# [North, West, South, East]
#
# Broad European domain covering our current European urban
# centres including Iceland, Iberia, Mediterranean Europe,
# Scandinavia and European Russia.
#

EUROPE_AREA = [
    72.5,
    -25.5,
    34.0,
    45.5,
]


# ============================================================
# MONTH DEFINITIONS
# ============================================================

MONTHS = {
    "06": {
        "name": "June",
        "days": [
            f"{day:02d}"
            for day in range(1, 31)
        ],
    },

    "07": {
        "name": "July",
        "days": [
            f"{day:02d}"
            for day in range(1, 32)
        ],
    },

    "08": {
        "name": "August",
        "days": [
            f"{day:02d}"
            for day in range(1, 32)
        ],
    },
}


# ============================================================
# HOURS
# ============================================================

TIMES = [
    f"{hour:02d}:00"
    for hour in range(24)
]


# ============================================================
# PATH HELPERS
# ============================================================

def get_output_file(month: str) -> Path:
    """
    Return the NetCDF output path for one month.
    """

    return (
        OUTPUT_DIR
        / f"era5_t2m_europe_2024_{month}.nc"
    )


def get_request_file(month: str) -> Path:
    """
    Return the JSON request-manifest path for one month.
    """

    return (
        REQUEST_DIR
        / f"era5_t2m_europe_2024_{month}_request.json"
    )


# ============================================================
# REQUEST BUILDER
# ============================================================

def build_request(month: str) -> dict:
    """
    Build one CDS request for one complete month.
    """

    request = {
        "product_type": [
            "reanalysis",
        ],

        "variable": [
            VARIABLE,
        ],

        "year": [
            YEAR,
        ],

        "month": [
            month,
        ],

        "day": MONTHS[month]["days"],

        "time": TIMES,

        "data_format": "netcdf",

        "download_format": "unarchived",

        "area": EUROPE_AREA,
    }

    return request


# ============================================================
# REQUEST MANIFEST
# ============================================================

def write_request_manifest(
    month: str,
    request: dict,
) -> None:
    """
    Save the exact CDS request used for reproducibility.
    """

    manifest_path = get_request_file(month)

    expected_days = len(
        MONTHS[month]["days"]
    )

    expected_hours = (
        expected_days
        * 24
    )

    payload = {
        "dataset": DATASET,
        "variable": VARIABLE,
        "year": int(YEAR),
        "month": month,
        "month_name": MONTHS[month]["name"],
        "area_north_west_south_east": EUROPE_AREA,
        "expected_days": expected_days,
        "expected_hours": expected_hours,
        "output_file": str(
            get_output_file(month)
        ),
        "request": request,
    }

    manifest_path.write_text(
        json.dumps(
            payload,
            indent=2,
        ),
        encoding="utf-8",
    )


# ============================================================
# FILE SIZE
# ============================================================

def file_size_mb(path: Path) -> float:
    """
    Return file size in megabytes.
    """

    return (
        path.stat().st_size
        / 1024
        / 1024
    )


# ============================================================
# DOWNLOAD ONE MONTH
# ============================================================

def download_month(
    client: cdsapi.Client,
    month: str,
) -> None:
    """
    Download one month of European ERA5 2 m temperature.
    """

    month_name = MONTHS[month]["name"]

    days = MONTHS[month]["days"]

    expected_hours = (
        len(days)
        * 24
    )

    destination = get_output_file(month)

    request = build_request(month)

    write_request_manifest(
        month,
        request,
    )

    print()
    print("=" * 72)
    print(
        f"{month_name.upper()} 2024"
    )
    print("=" * 72)

    print(
        "EXPECTED DAYS:",
        len(days),
    )

    print(
        "EXPECTED HOURS:",
        expected_hours,
    )

    print(
        "OUTPUT:"
    )

    print(
        destination
    )

    print()

    # --------------------------------------------------------
    # Existing completed file
    # --------------------------------------------------------

    if (
        destination.exists()
        and
        destination.stat().st_size > 0
    ):

        print(
            "EXISTING FILE FOUND"
        )

        print(
            "SIZE:",
            f"{file_size_mb(destination):.2f}",
            "MB",
        )

        print(
            "DOWNLOAD SKIPPED"
        )

        return

    # --------------------------------------------------------
    # Remove zero-byte failed file
    # --------------------------------------------------------

    if (
        destination.exists()
        and
        destination.stat().st_size == 0
    ):

        destination.unlink()

    # --------------------------------------------------------
    # Retry configuration
    # --------------------------------------------------------

    maximum_attempts = 3

    for attempt in range(
        1,
        maximum_attempts + 1,
    ):

        print()
        print(
            f"DOWNLOAD ATTEMPT {attempt}/{maximum_attempts}"
        )

        print()

        try:

            client.retrieve(
                DATASET,
                request,
                str(destination),
            )

            # ------------------------------------------------
            # Basic output verification
            # ------------------------------------------------

            if not destination.exists():

                raise RuntimeError(
                    "CDS request completed but "
                    "the expected NetCDF file "
                    "was not created."
                )

            if destination.stat().st_size <= 0:

                raise RuntimeError(
                    "Downloaded NetCDF exists "
                    "but its file size is zero."
                )

            print()
            print(
                "STATUS: COMPLETE"
            )

            print(
                "SIZE:",
                f"{file_size_mb(destination):.2f}",
                "MB",
            )

            return

        except Exception as exc:

            print()
            print(
                "STATUS: FAILED"
            )

            print(
                "ERROR TYPE:",
                type(exc).__name__,
            )

            print(
                "ERROR:",
                str(exc),
            )

            # Delete an empty failed output.
            if (
                destination.exists()
                and
                destination.stat().st_size == 0
            ):

                destination.unlink()

            if attempt < maximum_attempts:

                wait_seconds = (
                    attempt
                    * 20
                )

                print()
                print(
                    f"WAITING {wait_seconds} SECONDS "
                    "BEFORE RETRY..."
                )

                time.sleep(
                    wait_seconds
                )

            else:

                raise


# ============================================================
# DOWNLOAD SUMMARY
# ============================================================

def print_download_summary(
    completed: list[str],
    failed: list[str],
) -> None:
    """
    Print summary of current acquisition state.
    """

    print()
    print("=" * 72)
    print(
        "DOWNLOAD SUMMARY"
    )
    print("=" * 72)

    print(
        "COMPLETE MONTHS:",
        len(completed),
        "/ 3",
    )

    print(
        "FAILED MONTHS:",
        len(failed),
    )

    print()

    total_size_mb = 0.0

    for month in completed:

        path = get_output_file(month)

        if path.exists():

            size_mb = file_size_mb(path)

            total_size_mb += size_mb

            print(
                f"{MONTHS[month]['name']}: "
                f"{size_mb:.2f} MB"
            )

    print()

    print(
        "CURRENT TOTAL SIZE:",
        f"{total_size_mb:.2f}",
        "MB",
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print("=" * 72)
    print(
        "ORBIDENSE EUROPE ERA5 AIR TEMPERATURE"
    )
    print(
        "JJA 2024 REGIONAL DOWNLOAD"
    )
    print("=" * 72)

    print()

    print(
        "DATASET:",
        DATASET,
    )

    print(
        "VARIABLE:",
        VARIABLE,
    )

    print(
        "YEAR:",
        YEAR,
    )

    print(
        "DOMAIN:",
        EUROPE_AREA,
    )

    print(
        "MONTHS:",
        "June, July, August",
    )

    print()

    total_expected_days = (
        30
        +
        31
        +
        31
    )

    total_expected_hours = (
        total_expected_days
        *
        24
    )

    print(
        "TOTAL EXPECTED DAYS:",
        total_expected_days,
    )

    print(
        "TOTAL EXPECTED HOURS:",
        total_expected_hours,
    )

    print()

    print(
        "OUTPUT DIRECTORY:"
    )

    print(
        OUTPUT_DIR
    )

    print()

    print(
        "REQUEST MANIFEST DIRECTORY:"
    )

    print(
        REQUEST_DIR
    )

    print()

    # --------------------------------------------------------
    # CDS client
    # --------------------------------------------------------

    print(
        "CONNECTING TO COPERNICUS CDS..."
    )

    client = cdsapi.Client()

    print(
        "CDS CLIENT: PASS"
    )

    completed = []

    failed = []

    # --------------------------------------------------------
    # Download JJA sequentially
    # --------------------------------------------------------

    for month in [
        "06",
        "07",
        "08",
    ]:

        try:

            download_month(
                client,
                month,
            )

            completed.append(
                month
            )

        except Exception:

            failed.append(
                month
            )

            print()
            print(
                "MONTH DOWNLOAD FAILED."
            )

            traceback.print_exc()

            # Stop here instead of continuing blindly.
            break

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print_download_summary(
        completed,
        failed,
    )

    if failed:

        print()
        print(
            "EUROPE ERA5 AIR TEMPERATURE "
            "JJA DOWNLOAD: FAILED"
        )

        sys.exit(
            1
        )

    print()
    print(
        "EUROPE ERA5 AIR TEMPERATURE "
        "JJA DOWNLOAD: PASS"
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
        print("=" * 72)

        print(
            "EUROPE ERA5 AIR TEMPERATURE "
            "JJA DOWNLOAD: FAILED"
        )

        print("=" * 72)

        print()

        print(
            "ERROR TYPE:",
            type(exc).__name__,
        )

        print(
            "ERROR:",
            str(exc),
        )

        print()

        traceback.print_exc()

        sys.exit(
            1
        )