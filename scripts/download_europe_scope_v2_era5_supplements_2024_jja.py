"""
ORBIDENSE
European Heat Research Platform

EUROPE SCOPE V2
ERA5 AIR-TEMPERATURE SUPPLEMENTAL DOWNLOADER
JJA 2024

Purpose
-------
Download only ERA5 2 m temperature regions missing from the
existing JJA 2024 European ERA5 acquisition.

The exact supplemental regions are read automatically from:

work/metadata/requests/
    europe_air_temperature_2024_jja_scope_v2/
    supplemental_regions.json

Existing base ERA5 files are NOT modified.

Inputs
------
1. supplemental_regions.json
2. Existing CDS credentials

Outputs
-------
work/raw/europe/era5_air_temperature_scope_v2_supplements/

Example:
    era5_t2m_scope_v2_south_2024_06.nc
    era5_t2m_scope_v2_south_2024_07.nc
    era5_t2m_scope_v2_south_2024_08.nc

    era5_t2m_scope_v2_east_2024_06.nc
    ...

Request metadata are also stored for reproducibility.
"""

from __future__ import annotations

from pathlib import Path
import json
import sys
import time
import traceback

import cdsapi


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# INPUT MANIFEST
# ============================================================

REGION_MANIFEST = (
    ROOT
    / "work"
    / "metadata"
    / "requests"
    / "europe_air_temperature_2024_jja_scope_v2"
    / "supplemental_regions.json"
)


# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR = (
    ROOT
    / "work"
    / "raw"
    / "europe"
    / "era5_air_temperature_scope_v2_supplements"
)

REQUEST_LOG_DIR = (
    ROOT
    / "work"
    / "metadata"
    / "requests"
    / "europe_air_temperature_2024_jja_scope_v2"
    / "submitted"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

REQUEST_LOG_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# ERA5 CONFIGURATION
# ============================================================

DATASET = "reanalysis-era5-single-levels"

VARIABLE = "2m_temperature"

YEAR = "2024"


# ============================================================
# MONTH DEFINITIONS
# ============================================================

MONTHS = {

    "06": {
        "name": "June",
        "days": [
            f"{day:02d}"
            for day in range(
                1,
                31,
            )
        ],
    },

    "07": {
        "name": "July",
        "days": [
            f"{day:02d}"
            for day in range(
                1,
                32,
            )
        ],
    },

    "08": {
        "name": "August",
        "days": [
            f"{day:02d}"
            for day in range(
                1,
                32,
            )
        ],
    },
}


TIMES = [
    f"{hour:02d}:00"
    for hour in range(
        24
    )
]


# ============================================================
# HELPERS
# ============================================================

def file_size_mb(
    path: Path,
) -> float:

    return (
        path.stat().st_size
        /
        1024
        /
        1024
    )


def load_regions() -> dict:

    if not REGION_MANIFEST.exists():

        raise FileNotFoundError(
            "Supplemental-region manifest not found:\n"
            f"{REGION_MANIFEST}"
        )

    payload = json.loads(
        REGION_MANIFEST.read_text(
            encoding="utf-8"
        )
    )

    regions = payload.get(
        "supplemental_regions",
        {}
    )

    if not regions:

        print(
            "The manifest contains no supplemental regions."
        )

        return {}

    return regions


def output_path(
    region_name: str,
    month: str,
) -> Path:

    return (
        OUTPUT_DIR
        /
        (
            "era5_t2m_scope_v2_"
            f"{region_name}_2024_{month}.nc"
        )
    )


def request_log_path(
    region_name: str,
    month: str,
) -> Path:

    return (
        REQUEST_LOG_DIR
        /
        (
            "era5_t2m_scope_v2_"
            f"{region_name}_2024_{month}_request.json"
        )
    )


def build_request(
    month: str,
    area: list[float],
) -> dict:

    return {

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

        "day":
            MONTHS[
                month
            ][
                "days"
            ],

        "time":
            TIMES,

        "data_format":
            "netcdf",

        "download_format":
            "unarchived",

        "area":
            area,
    }


# ============================================================
# WRITE REQUEST LOG
# ============================================================

def write_request_log(
    region_name: str,
    month: str,
    area: list[float],
    region_info: dict,
    request: dict,
) -> None:

    log = {

        "scope_version":
            "europe_scope_v2",

        "dataset":
            DATASET,

        "variable":
            VARIABLE,

        "year":
            int(YEAR),

        "month":
            month,

        "month_name":
            MONTHS[
                month
            ][
                "name"
            ],

        "supplement_region":
            region_name,

        "area_north_west_south_east":
            area,

        "missing_cell_count_in_region":
            region_info.get(
                "missing_cell_count"
            ),

        "expected_hours":
            (
                len(
                    MONTHS[
                        month
                    ][
                        "days"
                    ]
                )
                *
                24
            ),

        "request":
            request,
    }

    path = request_log_path(
        region_name,
        month,
    )

    path.write_text(
        json.dumps(
            log,
            indent=2,
        ),
        encoding="utf-8",
    )


# ============================================================
# DOWNLOAD ONE REGION / MONTH
# ============================================================

def download_one(
    client: cdsapi.Client,
    region_name: str,
    region_info: dict,
    month: str,
) -> None:

    area = region_info[
        "cds_area_north_west_south_east"
    ]

    destination = output_path(
        region_name,
        month,
    )

    request = build_request(
        month,
        area,
    )

    write_request_log(
        region_name,
        month,
        area,
        region_info,
        request,
    )

    print()
    print("-" * 76)

    print(
        "REGION:",
        region_name.upper(),
    )

    print(
        "MONTH:",
        MONTHS[
            month
        ][
            "name"
        ],
        YEAR,
    )

    print(
        "AREA:",
        area,
    )

    print(
        "EXPECTED HOURS:",
        len(
            MONTHS[
                month
            ][
                "days"
            ]
        )
        *
        24,
    )

    print(
        "OUTPUT:"
    )

    print(
        destination
    )

    # --------------------------------------------------------
    # Existing successful file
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
            "SKIPPING DOWNLOAD"
        )

        return

    # Remove empty failed download
    if (
        destination.exists()
        and
        destination.stat().st_size == 0
    ):

        destination.unlink()

    maximum_attempts = 3

    for attempt in range(
        1,
        maximum_attempts + 1,
    ):

        print()
        print(
            f"ATTEMPT {attempt}/{maximum_attempts}"
        )

        try:

            client.retrieve(
                DATASET,
                request,
                str(
                    destination
                ),
            )

            if not destination.exists():

                raise RuntimeError(
                    "CDS completed but expected "
                    "output file was not created."
                )

            if destination.stat().st_size <= 0:

                raise RuntimeError(
                    "Downloaded file is empty."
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

            if (
                destination.exists()
                and
                destination.stat().st_size == 0
            ):

                destination.unlink()

            if attempt < maximum_attempts:

                wait_seconds = (
                    attempt
                    *
                    20
                )

                print(
                    "WAITING",
                    wait_seconds,
                    "SECONDS BEFORE RETRY..."
                )

                time.sleep(
                    wait_seconds
                )

            else:

                raise


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    print()
    print("=" * 76)
    print("ORBIDENSE")
    print("EUROPE SCOPE V2")
    print("ERA5 JJA 2024 SUPPLEMENTAL DOWNLOAD")
    print("=" * 76)

    regions = load_regions()

    if not regions:

        print()
        print(
            "NO SUPPLEMENTAL DOWNLOAD REQUIRED."
        )

        print()
        print(
            "EUROPE SCOPE V2 ERA5 "
            "SUPPLEMENT DOWNLOAD: PASS"
        )

        return

    print()
    print(
        "SUPPLEMENTAL REGIONS:",
        len(
            regions
        ),
    )

    print()

    for region_name, info in regions.items():

        print(
            region_name.upper(),
            "→",
            info[
                "missing_cell_count"
            ],
            "required cells"
        )

        print(
            "   CDS AREA:",
            info[
                "cds_area_north_west_south_east"
            ]
        )

    print()
    print(
        "CONNECTING TO COPERNICUS CDS..."
    )

    client = cdsapi.Client()

    print(
        "CDS CLIENT: PASS"
    )

    jobs = []

    for region_name, region_info in regions.items():

        for month in [
            "06",
            "07",
            "08",
        ]:

            jobs.append(
                (
                    region_name,
                    region_info,
                    month,
                )
            )

    print()
    print(
        "TOTAL SUPPLEMENTAL REQUESTS:",
        len(
            jobs
        ),
    )

    completed = []

    failed = []

    for (
        region_name,
        region_info,
        month,
    ) in jobs:

        try:

            download_one(
                client,
                region_name,
                region_info,
                month,
            )

            completed.append(
                (
                    region_name,
                    month,
                )
            )

        except Exception:

            failed.append(
                (
                    region_name,
                    month,
                )
            )

            traceback.print_exc()

            break

    # ========================================================
    # SUMMARY
    # ========================================================

    print()
    print("=" * 76)
    print("SUPPLEMENT DOWNLOAD SUMMARY")
    print("=" * 76)

    print(
        "TOTAL JOBS:",
        len(
            jobs
        ),
    )

    print(
        "COMPLETED:",
        len(
            completed
        ),
    )

    print(
        "FAILED:",
        len(
            failed
        ),
    )

    print()

    total_size = 0.0

    for (
        region_name,
        month,
    ) in completed:

        path = output_path(
            region_name,
            month,
        )

        size = file_size_mb(
            path
        )

        total_size += size

        print(
            region_name,
            MONTHS[
                month
            ][
                "name"
            ],
            ":",
            f"{size:.2f} MB",
        )

    print()

    print(
        "TOTAL SUPPLEMENT SIZE:",
        f"{total_size:.2f}",
        "MB",
    )

    if failed:

        print()
        print(
            "EUROPE SCOPE V2 ERA5 "
            "SUPPLEMENT DOWNLOAD: FAILED"
        )

        sys.exit(
            1
        )

    print()
    print(
        "EUROPE SCOPE V2 ERA5 "
        "SUPPLEMENT DOWNLOAD: PASS"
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
        print("=" * 76)

        print(
            "EUROPE SCOPE V2 ERA5 "
            "SUPPLEMENT DOWNLOAD: FAILED"
        )

        print("=" * 76)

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