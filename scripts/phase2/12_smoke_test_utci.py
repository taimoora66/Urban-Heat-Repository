from pathlib import Path
import json
import sys
import zipfile

import cdsapi


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 12
#
# ERA5-HEAT UTCI SMOKE TEST
#
# PURPOSE
# ------------------------------------------------------------
# Test the current Copernicus ERA5-HEAT API before building
# the 3-year UTCI pilot.
#
# We intentionally:
# - request only UTCI
# - request version 1.1
# - request consolidated historical data
# - request one day only
#
# We DO NOT yet assume that the downloaded object is a plain
# NetCDF. ERA5-HEAT requests may return an archive containing
# one or more NetCDF files.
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

RAW_DIR = (
    PHASE2_ROOT
    / "raw"
    / "utci"
    / "smoke_test"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)

TARGET_FILE = (
    RAW_DIR
    / "era5_heat_utci_smoke_1991_06_01.download"
)

REQUEST_RECORD = (
    METADATA_DIR
    / "era5_heat_utci_smoke_request.json"
)


# ============================================================
# DATASET
# ============================================================

DATASET = "derived-utci-historical"


# ============================================================
# REQUEST
# ============================================================

REQUEST = {

    "variable": [
        "universal_thermal_climate_index"
    ],

    "version":
        "1_1",

    "product_type":
        "consolidated_dataset",

    "year": [
        "1991"
    ],

    "month": [
        "06"
    ],

    "day": [
        "01"
    ],
}


# ============================================================
# HELPERS
# ============================================================

def detect_signature(path):

    with path.open(
        "rb"
    ) as file:

        header = file.read(
            16
        )

    if header.startswith(
        b"PK"
    ):

        return "zip"

    if header.startswith(
        b"\x1f\x8b"
    ):

        return "gzip"

    if header.startswith(
        b"CDF"
    ):

        return "netcdf3"

    if header.startswith(
        b"\x89HDF"
    ):

        return "netcdf4_hdf5"

    return "unknown"


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 12 — ERA5-HEAT UTCI SMOKE TEST")
    print("=" * 80)


    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # REQUEST RECORD
    # --------------------------------------------------------

    request_record = {

        "dataset":
            DATASET,

        "request":
            REQUEST,

        "target":
            str(
                TARGET_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),
    }


    with REQUEST_RECORD.open(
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


    print("\nREQUEST")
    print("-" * 80)

    print(
        json.dumps(
            REQUEST,
            indent=2,
        )
    )


    print("\nTARGET")
    print("-" * 80)

    print(
        TARGET_FILE
    )


    # --------------------------------------------------------
    # REMOVE ZERO-BYTE OUTPUT
    # --------------------------------------------------------

    if TARGET_FILE.exists():

        if TARGET_FILE.stat().st_size == 0:

            TARGET_FILE.unlink()

        else:

            print(
                "\nExisting smoke-test download found."
            )

            print(
                "SIZE:",
                TARGET_FILE.stat().st_size,
                "bytes",
            )

            signature = detect_signature(
                TARGET_FILE
            )

            print(
                "SIGNATURE:",
                signature,
            )

            print("\n" + "=" * 80)
            print("UTCI SMOKE TEST DOWNLOAD: ALREADY PRESENT")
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
            "CDS CLIENT INITIALISATION FAILED"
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

    print("\nSUBMITTING UTCI REQUEST...")
    print("-" * 80)


    try:

        client.retrieve(
            DATASET,
            REQUEST,
            str(
                TARGET_FILE
            ),
        )

    except Exception as error:

        print("\n" + "=" * 80)
        print("UTCI SMOKE TEST DOWNLOAD: FAIL")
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
            "\nREQUEST RECORD:"
        )

        print(
            REQUEST_RECORD
        )

        sys.exit(
            1
        )


    # --------------------------------------------------------
    # BASIC OUTPUT QA
    # --------------------------------------------------------

    if not TARGET_FILE.exists():

        raise RuntimeError(
            "CDS request completed but target file "
            "was not created."
        )


    file_size = (
        TARGET_FILE.stat().st_size
    )


    if file_size <= 0:

        raise RuntimeError(
            "Downloaded UTCI file has zero bytes."
        )


    signature = detect_signature(
        TARGET_FILE
    )


    print("\nDOWNLOAD COMPLETE")
    print("-" * 80)

    print(
        "FILE:",
        TARGET_FILE,
    )

    print(
        "SIZE:",
        file_size,
        "bytes",
    )

    print(
        "DETECTED FILE TYPE:",
        signature,
    )


    # --------------------------------------------------------
    # IF ZIP, INSPECT CONTENTS
    # --------------------------------------------------------

    if signature == "zip":

        print("\nZIP CONTENTS")
        print("-" * 80)


        with zipfile.ZipFile(
            TARGET_FILE,
            "r",
        ) as archive:

            members = archive.namelist()


            print(
                "FILES IN ARCHIVE:",
                len(
                    members
                ),
            )


            for member in members[:
                20
            ]:

                print(
                    member
                )


            if len(
                members
            ) > 20:

                print(
                    "...",
                    len(
                        members
                    )
                    -
                    20,
                    "more"
                )


    print("\n" + "=" * 80)
    print("UTCI SMOKE TEST DOWNLOAD: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()