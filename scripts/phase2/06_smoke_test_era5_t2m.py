from pathlib import Path
import json
import sys

import cdsapi


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 06
#
# ERA5 2 M TEMPERATURE SMOKE TEST
#
# PURPOSE:
# - verify CDS credentials
# - verify current ERA5 API request format
# - verify NetCDF download
# - verify one small historical request before pilot download
# ============================================================


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

RAW_T2M_DIR = (
    PHASE2_ROOT
    / "raw"
    / "t2m"
    / "smoke_test"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)

OUTPUT_FILE = (
    RAW_T2M_DIR
    / "era5_t2m_smoke_1991_06_01.nc"
)

REQUEST_FILE = (
    METADATA_DIR
    / "era5_t2m_smoke_request.json"
)


# ============================================================
# CDS DATASET
# ============================================================

DATASET = (
    "reanalysis-era5-single-levels"
)


# ============================================================
# REQUEST
# ============================================================

REQUEST = {

    "product_type": [
        "reanalysis"
    ],

    "variable": [
        "2m_temperature"
    ],

    "year": [
        "1991"
    ],

    "month": [
        "06"
    ],

    "day": [
        "01"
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

    "data_format":
        "netcdf",

    "download_format":
        "unarchived",

    # Small area around northern Italy / Milan.
    #
    # CDS area order:
    # North, West, South, East

    "area": [
        46.0,
        8.5,
        45.0,
        10.0,
    ],
}


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 06 — ERA5 T2M SMOKE TEST")
    print("=" * 80)


    # --------------------------------------------------------
    # PREPARE DIRECTORIES
    # --------------------------------------------------------

    RAW_T2M_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # SAVE REQUEST FOR REPRODUCIBILITY
    # --------------------------------------------------------

    request_record = {

        "dataset":
            DATASET,

        "request":
            REQUEST,

        "target":
            str(
                OUTPUT_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),
    }


    with REQUEST_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            request_record,
            file,
            indent=2,
        )


    print("\nDATASET")
    print("-" * 80)

    print(
        DATASET
    )


    print("\nTARGET")
    print("-" * 80)

    print(
        OUTPUT_FILE
    )


    print("\nREQUEST")
    print("-" * 80)

    print(
        json.dumps(
            REQUEST,
            indent=2,
        )
    )


    # --------------------------------------------------------
    # REMOVE INVALID ZERO-BYTE FILE
    # --------------------------------------------------------

    if OUTPUT_FILE.exists():

        if OUTPUT_FILE.stat().st_size == 0:

            print(
                "\nRemoving previous zero-byte file."
            )

            OUTPUT_FILE.unlink()

        else:

            print(
                "\nExisting smoke-test file found."
            )

            print(
                "SIZE:",
                OUTPUT_FILE.stat().st_size,
                "bytes",
            )

            print(
                "\nDelete it manually if you want "
                "to repeat the download."
            )

            print("\n" + "=" * 80)
            print("ERA5 T2M SMOKE TEST DOWNLOAD: ALREADY PRESENT")
            print("=" * 80)

            return


    # --------------------------------------------------------
    # CDS CLIENT
    # --------------------------------------------------------

    print("\nCONNECTING TO COPERNICUS CDS...")
    print("-" * 80)


    try:

        client = cdsapi.Client()

    except Exception as error:

        print(
            "\nCDS CLIENT INITIALISATION FAILED"
        )

        print(
            repr(
                error
            )
        )

        sys.exit(
            1
        )


    # --------------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------------

    print("\nSUBMITTING REQUEST...")
    print("-" * 80)


    try:

        client.retrieve(
            DATASET,
            REQUEST,
            str(
                OUTPUT_FILE
            ),
        )

    except Exception as error:

        print("\n" + "=" * 80)
        print("ERA5 T2M SMOKE TEST DOWNLOAD: FAIL")
        print("=" * 80)

        print(
            "\nERROR:"
        )

        print(
            repr(
                error
            )
        )

        print(
            "\nREQUEST FILE:"
        )

        print(
            REQUEST_FILE
        )

        sys.exit(
            1
        )


    # --------------------------------------------------------
    # BASIC FILE QA
    # --------------------------------------------------------

    if not OUTPUT_FILE.exists():

        raise RuntimeError(
            "CDS request completed but target file "
            "does not exist."
        )


    file_size = (
        OUTPUT_FILE.stat().st_size
    )


    if file_size <= 0:

        raise RuntimeError(
            "Downloaded file has zero bytes."
        )


    print("\nDOWNLOAD COMPLETE")
    print("-" * 80)

    print(
        "FILE:",
        OUTPUT_FILE,
    )

    print(
        "SIZE:",
        file_size,
        "bytes",
    )


    print("\n" + "=" * 80)
    print("ERA5 T2M SMOKE TEST DOWNLOAD: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()