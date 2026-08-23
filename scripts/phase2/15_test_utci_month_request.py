from pathlib import Path
import json
import zipfile
from calendar import monthrange

import cdsapi


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 15
#
# ERA5-HEAT UTCI MONTHLY REGIONAL REQUEST TEST
#
# PURPOSE
# ------------------------------------------------------------
# Test whether one regional monthly request returns:
#
# - one ZIP archive
# - one NetCDF file per day
# - complete June 1991 coverage
#
# This determines the correct architecture for the
# 1991 / 2005 / 2020 UTCI pilot.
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
    / "month_test"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)

OUTPUT_FILE = (
    RAW_DIR
    / "era5_heat_utci_1991_06_milan_month_test.download"
)

OUTPUT_JSON = (
    METADATA_DIR
    / "utci_month_request_test.json"
)


# ============================================================
# DATASET
# ============================================================

DATASET = "derived-utci-historical"


# ============================================================
# TEST SETTINGS
# ============================================================

YEAR = 1991
MONTH = 6

AREA = [
    46.0,
    8.5,
    45.0,
    10.0,
]


# ============================================================
# HELPERS
# ============================================================

def days_for_month(
    year,
    month,
):

    number_of_days = monthrange(
        year,
        month,
    )[1]

    return [
        f"{day:02d}"
        for day in range(
            1,
            number_of_days + 1,
        )
    ]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 15 - UTCI MONTH REQUEST TEST")
    print("=" * 80)


    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    days = days_for_month(
        YEAR,
        MONTH,
    )


    request = {

        "variable": [
            "universal_thermal_climate_index"
        ],

        "version":
            "1_1",

        "product_type":
            "consolidated_dataset",

        "year": [
            str(
                YEAR
            )
        ],

        "month": [
            f"{MONTH:02d}"
        ],

        "day":
            days,

        "area":
            AREA,
    }


    print("\nREQUEST")
    print("-" * 80)

    print(
        json.dumps(
            request,
            indent=2,
        )
    )


    # --------------------------------------------------------
    # DOWNLOAD
    # --------------------------------------------------------

    if not OUTPUT_FILE.exists():

        print(
            "\nSUBMITTING MONTHLY UTCI REQUEST..."
        )

        client = cdsapi.Client()

        client.retrieve(
            DATASET,
            request,
            str(
                OUTPUT_FILE
            ),
        )

    else:

        print(
            "\nExisting month-test file found."
        )


    # --------------------------------------------------------
    # FILE QA
    # --------------------------------------------------------

    if not OUTPUT_FILE.exists():

        raise RuntimeError(
            "Monthly UTCI output was not created."
        )


    file_size = (
        OUTPUT_FILE.stat().st_size
    )


    if file_size <= 0:

        raise RuntimeError(
            "Monthly UTCI archive has zero bytes."
        )


    print("\nMONTHLY DOWNLOAD")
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


    # --------------------------------------------------------
    # ZIP QA
    # --------------------------------------------------------

    if not zipfile.is_zipfile(
        OUTPUT_FILE
    ):

        raise RuntimeError(
            "Expected monthly UTCI output to be ZIP."
        )


    with zipfile.ZipFile(
        OUTPUT_FILE,
        "r",
    ) as archive:

        members = archive.namelist()


    netcdf_members = [

        member

        for member
        in members

        if member.lower().endswith(
            ".nc"
        )

    ]


    expected_days = len(
        days
    )


    print("\nARCHIVE QA")
    print("-" * 80)

    print(
        "TOTAL ARCHIVE MEMBERS:",
        len(
            members
        ),
    )

    print(
        "NETCDF MEMBERS:",
        len(
            netcdf_members
        ),
    )

    print(
        "EXPECTED DAYS:",
        expected_days,
    )


    print("\nFIRST MEMBERS")
    print("-" * 80)

    for member in netcdf_members[:5]:

        print(
            member
        )


    print("\nLAST MEMBERS")
    print("-" * 80)

    for member in netcdf_members[-5:]:

        print(
            member
        )


    if len(
        netcdf_members
    ) != expected_days:

        raise RuntimeError(
            f"Expected {expected_days} daily NetCDF files "
            f"but found {len(netcdf_members)}."
        )


    # --------------------------------------------------------
    # DATE COVERAGE CHECK
    # --------------------------------------------------------

    expected_date_strings = {

        f"{YEAR}{MONTH:02d}{int(day):02d}"

        for day
        in days

    }


    found_date_strings = set()


    for member in netcdf_members:

        filename = Path(
            member
        ).name

        for date_string in expected_date_strings:

            if date_string in filename:

                found_date_strings.add(
                    date_string
                )

                break


    missing_dates = sorted(
        expected_date_strings
        -
        found_date_strings
    )


    print("\nDATE COVERAGE")
    print("-" * 80)

    print(
        "EXPECTED:",
        expected_days,
    )

    print(
        "FOUND:",
        len(
            found_date_strings
        ),
    )

    print(
        "MISSING:",
        len(
            missing_dates
        ),
    )


    if missing_dates:

        print(
            "MISSING DATES:",
            missing_dates,
        )

        raise RuntimeError(
            "Monthly UTCI archive has missing dates."
        )


    # --------------------------------------------------------
    # WRITE RESULT
    # --------------------------------------------------------

    result = {

        "dataset":
            DATASET,

        "year":
            YEAR,

        "month":
            MONTH,

        "area":
            AREA,

        "archive_size_bytes":
            file_size,

        "archive_members":
            len(
                members
            ),

        "netcdf_members":
            len(
                netcdf_members
            ),

        "expected_days":
            expected_days,

        "missing_dates":
            missing_dates,

        "first_member":
            (
                netcdf_members[
                    0
                ]
                if netcdf_members
                else None
            ),

        "last_member":
            (
                netcdf_members[
                    -1
                ]
                if netcdf_members
                else None
            ),

        "overall_pass":
            (
                len(
                    netcdf_members
                )
                ==
                expected_days

                and

                len(
                    missing_dates
                )
                ==
                0
            ),
    }


    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=2,
        )


    print("\nOUTPUT")
    print("-" * 80)

    print(
        OUTPUT_JSON
    )


    print("\n" + "=" * 80)
    print("UTCI MONTH REQUEST TEST: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()