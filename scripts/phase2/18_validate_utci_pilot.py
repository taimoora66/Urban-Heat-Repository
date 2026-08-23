from pathlib import Path
import json
import re
import tempfile
import zipfile
from calendar import monthrange

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 18
#
# COMPLETE ERA5-HEAT UTCI PILOT VALIDATION
#
# Validates:
# - 72 monthly regional archives
# - ZIP integrity
# - complete daily date coverage
# - 2,208 daily NetCDF files total
# - UTCI variable
# - 24 hourly values / day
# - no duplicate timestamps
# - correct file date vs data date
# - 0.25 degree grid
# - frozen regional ERA5 cells present
# - finite UTCI at every frozen required cell
# - Kelvin -> Celsius interpretation
# - broad physical plausibility
#
# No permanent extraction of all daily files is performed.
# Each NetCDF is opened temporarily and discarded.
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

MANIFEST_FILE = (
    PHASE2_ROOT
    / "requests"
    / "utci"
    / "pilot"
    / "utci_pilot_manifest.json"
)

SCHEMA_FILE = (
    PHASE2_ROOT
    / "config"
    / "era5_heat_utci_schema.json"
)

CELL_ASSIGNMENT_FILE = (
    PHASE2_ROOT
    / "config"
    / "phase2_required_cells_by_region.parquet"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

OUTPUT_ARCHIVE_TABLE = (
    VALIDATION_DIR
    / "utci_pilot_archive_validation.parquet"
)

OUTPUT_DAILY_TABLE = (
    VALIDATION_DIR
    / "utci_pilot_daily_validation.parquet"
)

OUTPUT_REPORT = (
    VALIDATION_DIR
    / "utci_pilot_validation_report.txt"
)


# ============================================================
# EXPECTED PILOT
# ============================================================

EXPECTED_ARCHIVES = 72

EXPECTED_YEARS = {
    1991,
    2005,
    2020,
}

EXPECTED_MONTHS = {
    6,
    7,
    8,
}

EXPECTED_REGIONS = {
    "R01",
    "R02",
    "R03",
    "R04",
    "R05",
    "R06",
    "R07",
    "R08",
}

EXPECTED_HOURS_PER_DAY = 24

EXPECTED_GRID_STEP = 0.25

EXPECTED_FROZEN_CELLS = 1848

# 92 JJA days × 8 regions × 3 pilot years
EXPECTED_DAILY_NETCDFS = (
    92
    *
    8
    *
    3
)


# ============================================================
# HELPERS
# ============================================================

DATE_PATTERN = re.compile(
    r"(\d{8})"
)


def coordinate_step(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = np.unique(
        values
    )

    if len(values) < 2:

        return np.nan

    differences = np.diff(
        np.sort(
            values
        )
    )

    return float(
        np.median(
            np.abs(
                differences
            )
        )
    )


def expected_dates(
    year,
    month,
):

    number_of_days = monthrange(
        year,
        month,
    )[1]

    return {

        f"{year}{month:02d}{day:02d}"

        for day in range(
            1,
            number_of_days + 1
        )
    }


def extract_date_from_filename(filename):

    match = DATE_PATTERN.search(
        Path(
            filename
        ).name
    )

    if match is None:

        return None

    return match.group(
        1
    )


def normalize_coordinate(value):

    return round(
        float(
            value
        ),
        6,
    )


def build_grid_lookup(values):

    return {

        normalize_coordinate(
            value
        ):
            index

        for index, value
        in enumerate(
            values
        )
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 18 - VALIDATE ERA5-HEAT UTCI PILOT")
    print("=" * 80)


    # --------------------------------------------------------
    # INPUT CHECKS
    # --------------------------------------------------------

    for path in [
        MANIFEST_FILE,
        SCHEMA_FILE,
        CELL_ASSIGNMENT_FILE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                f"Required input missing:\n{path}"
            )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # LOAD MANIFEST
    # --------------------------------------------------------

    with MANIFEST_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        manifest = json.load(
            file
        )


    if len(
        manifest
    ) != EXPECTED_ARCHIVES:

        raise RuntimeError(
            f"Expected {EXPECTED_ARCHIVES} archives "
            f"but manifest contains {len(manifest)}."
        )


    # --------------------------------------------------------
    # LOAD FROZEN UTCI SCHEMA
    # --------------------------------------------------------

    with SCHEMA_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        schema = json.load(
            file
        )


    variable_name = schema[
        "netcdf_variable"
    ]

    latitude_name = schema[
        "latitude_coordinate"
    ]

    longitude_name = schema[
        "longitude_coordinate"
    ]

    time_name = schema[
        "time_coordinate"
    ]


    print("\nFROZEN UTCI SCHEMA")
    print("-" * 80)

    print(
        "VARIABLE:",
        variable_name,
    )

    print(
        "LATITUDE:",
        latitude_name,
    )

    print(
        "LONGITUDE:",
        longitude_name,
    )

    print(
        "TIME:",
        time_name,
    )


    # --------------------------------------------------------
    # REQUIRED CELLS
    # --------------------------------------------------------

    required_cells = pd.read_parquet(
        CELL_ASSIGNMENT_FILE
    )


    required_unique = (
        required_cells[
            [
                "cell_lat",
                "cell_lon",
            ]
        ]
        .drop_duplicates()
    )


    if len(
        required_unique
    ) != EXPECTED_FROZEN_CELLS:

        raise RuntimeError(
            f"Expected {EXPECTED_FROZEN_CELLS} frozen cells "
            f"but found {len(required_unique)}."
        )


    print(
        "\nFROZEN ERA5 CELLS:",
        len(
            required_unique
        ),
    )


    region_cells = {}


    for region_id in EXPECTED_REGIONS:

        frame = (

            required_cells[
                required_cells[
                    "region_id"
                ]
                ==
                region_id
            ]

            [
                [
                    "cell_lat",
                    "cell_lon",
                ]
            ]

            .drop_duplicates()

            .copy()

        )


        region_cells[
            region_id
        ] = frame


    # --------------------------------------------------------
    # STORAGE
    # --------------------------------------------------------

    archive_rows = []

    daily_rows = []

    failures = []


    # --------------------------------------------------------
    # ARCHIVE LOOP
    # --------------------------------------------------------

    for archive_index, item in enumerate(
        manifest,
        start=1,
    ):

        request_id = item[
            "request_id"
        ]

        year = int(
            item[
                "year"
            ]
        )

        month = int(
            item[
                "month"
            ]
        )

        region_id = item[
            "region_id"
        ]

        expected_member_count = int(
            item[
                "expected_daily_files"
            ]
        )


        archive_path = (
            PROJECT_ROOT
            /
            item[
                "target"
            ]
        )


        print("\n" + "=" * 80)

        print(
            f"ARCHIVE {archive_index}/{len(manifest)}"
        )

        print("-" * 80)

        print(
            request_id,
            "|",
            year,
            f"{month:02d}",
            "|",
            region_id,
        )


        archive_result = {

            "request_id":
                request_id,

            "year":
                year,

            "month":
                month,

            "region_id":
                region_id,

            "archive_exists":
                archive_path.exists(),

            "archive_size_bytes":
                (
                    archive_path.stat().st_size
                    if archive_path.exists()
                    else np.nan
                ),

            "zip_valid":
                False,

            "zip_integrity_ok":
                False,

            "expected_daily_members":
                expected_member_count,

            "actual_daily_members":
                0,

            "date_coverage_ok":
                False,

            "daily_files_pass":
                0,

            "daily_files_fail":
                0,

            "overall_pass":
                False,
        }


        # ----------------------------------------------------
        # ARCHIVE EXISTS
        # ----------------------------------------------------

        if not archive_path.exists():

            failures.append(
                f"{request_id}: archive missing"
            )

            archive_rows.append(
                archive_result
            )

            continue


        # ----------------------------------------------------
        # ZIP STRUCTURE
        # ----------------------------------------------------

        if not zipfile.is_zipfile(
            archive_path
        ):

            failures.append(
                f"{request_id}: not a ZIP archive"
            )

            archive_rows.append(
                archive_result
            )

            continue


        archive_result[
            "zip_valid"
        ] = True


        with zipfile.ZipFile(
            archive_path,
            "r",
        ) as archive:

            bad_member = archive.testzip()


            if bad_member is not None:

                failures.append(
                    f"{request_id}: corrupt ZIP member "
                    f"{bad_member}"
                )

                archive_rows.append(
                    archive_result
                )

                continue


            archive_result[
                "zip_integrity_ok"
            ] = True


            members = [

                member

                for member
                in archive.namelist()

                if member.lower().endswith(
                    ".nc"
                )

            ]


            archive_result[
                "actual_daily_members"
            ] = len(
                members
            )


            if len(
                members
            ) != expected_member_count:

                failures.append(
                    f"{request_id}: expected "
                    f"{expected_member_count} NetCDF members, "
                    f"found {len(members)}"
                )


            # ------------------------------------------------
            # DATE COVERAGE
            # ------------------------------------------------

            expected_date_set = expected_dates(
                year,
                month,
            )


            found_date_set = {

                date

                for member in members

                if (
                    date :=
                    extract_date_from_filename(
                        member
                    )
                )
                is not None

            }


            archive_result[
                "date_coverage_ok"
            ] = (

                found_date_set
                ==
                expected_date_set

            )


            if not archive_result[
                "date_coverage_ok"
            ]:

                missing_dates = sorted(
                    expected_date_set
                    -
                    found_date_set
                )

                extra_dates = sorted(
                    found_date_set
                    -
                    expected_date_set
                )


                failures.append(
                    f"{request_id}: date coverage mismatch; "
                    f"missing={missing_dates}; "
                    f"extra={extra_dates}"
                )


            # ------------------------------------------------
            # REQUIRED CELLS FOR REGION
            # ------------------------------------------------

            required_region = (
                region_cells[
                    region_id
                ]
            )


            required_pairs = [

                (
                    normalize_coordinate(
                        row.cell_lat
                    ),

                    normalize_coordinate(
                        row.cell_lon
                    )
                )

                for row
                in required_region.itertuples()

            ]


            # ------------------------------------------------
            # DAILY MEMBER LOOP
            # ------------------------------------------------

            for member_index, member in enumerate(
                sorted(
                    members
                ),
                start=1,
            ):

                file_date = (
                    extract_date_from_filename(
                        member
                    )
                )


                daily_result = {

                    "request_id":
                        request_id,

                    "year":
                        year,

                    "month":
                        month,

                    "region_id":
                        region_id,

                    "member":
                        Path(
                            member
                        ).name,

                    "file_date":
                        file_date,

                    "readable":
                        False,

                    "variable_ok":
                        False,

                    "coordinates_ok":
                        False,

                    "hours":
                        np.nan,

                    "duplicate_times":
                        np.nan,

                    "time_date_ok":
                        False,

                    "lat_step":
                        np.nan,

                    "lon_step":
                        np.nan,

                    "grid_ok":
                        False,

                    "required_cells":
                        len(
                            required_pairs
                        ),

                    "required_cells_found":
                        0,

                    "required_cells_finite":
                        0,

                    "required_cells_ok":
                        False,

                    "utci_min_c":
                        np.nan,

                    "utci_mean_c":
                        np.nan,

                    "utci_max_c":
                        np.nan,

                    "physical_ok":
                        False,

                    "overall_pass":
                        False,
                }


                # --------------------------------------------
                # TEMPORARY EXTRACTION
                # --------------------------------------------

                with tempfile.NamedTemporaryFile(
                    suffix=".nc",
                    delete=False,
                ) as temp_file:

                    temp_path = Path(
                        temp_file.name
                    )


                    with archive.open(
                        member
                    ) as source:

                        while True:

                            chunk = source.read(
                                1024 * 1024
                            )

                            if not chunk:
                                break

                            temp_file.write(
                                chunk
                            )


                try:

                    ds = xr.open_dataset(
                        temp_path
                    )


                    daily_result[
                        "readable"
                    ] = True


                    # ----------------------------------------
                    # VARIABLE
                    # ----------------------------------------

                    if variable_name not in ds.data_vars:

                        raise RuntimeError(
                            f"Variable '{variable_name}' missing."
                        )


                    daily_result[
                        "variable_ok"
                    ] = True


                    # ----------------------------------------
                    # COORDINATES
                    # ----------------------------------------

                    needed_coordinates = {

                        latitude_name,
                        longitude_name,
                        time_name,

                    }


                    if not needed_coordinates.issubset(
                        set(
                            ds.coords
                        )
                    ):

                        raise RuntimeError(
                            "Required UTCI coordinates missing."
                        )


                    daily_result[
                        "coordinates_ok"
                    ] = True


                    # ----------------------------------------
                    # TIME
                    # ----------------------------------------

                    times = (
                        ds[
                            time_name
                        ]
                        .values
                    )


                    hour_count = len(
                        times
                    )


                    duplicate_times = (

                        hour_count

                        -

                        len(
                            np.unique(
                                times
                            )
                        )

                    )


                    daily_result[
                        "hours"
                    ] = hour_count

                    daily_result[
                        "duplicate_times"
                    ] = duplicate_times


                    if (
                        hour_count
                        !=
                        EXPECTED_HOURS_PER_DAY
                    ):

                        raise RuntimeError(
                            f"Expected 24 hours but found "
                            f"{hour_count}."
                        )


                    if duplicate_times != 0:

                        raise RuntimeError(
                            "Duplicate timestamps detected."
                        )


                    # ----------------------------------------
                    # DATE INSIDE NETCDF
                    # ----------------------------------------

                    time_dates = pd.to_datetime(
                        times
                    ).strftime(
                        "%Y%m%d"
                    )


                    unique_time_dates = set(
                        time_dates
                    )


                    daily_result[
                        "time_date_ok"
                    ] = (

                        len(
                            unique_time_dates
                        )
                        ==
                        1

                        and

                        file_date
                        in
                        unique_time_dates

                    )


                    if not daily_result[
                        "time_date_ok"
                    ]:

                        raise RuntimeError(
                            "Filename date and NetCDF "
                            "timestamp date do not agree."
                        )


                    # ----------------------------------------
                    # GRID
                    # ----------------------------------------

                    latitudes = np.asarray(
                        ds[
                            latitude_name
                        ].values,
                        dtype=float,
                    )


                    longitudes = np.asarray(
                        ds[
                            longitude_name
                        ].values,
                        dtype=float,
                    )


                    lat_step = coordinate_step(
                        latitudes
                    )


                    lon_step = coordinate_step(
                        longitudes
                    )


                    daily_result[
                        "lat_step"
                    ] = lat_step

                    daily_result[
                        "lon_step"
                    ] = lon_step


                    daily_result[
                        "grid_ok"
                    ] = (

                        np.isclose(
                            lat_step,
                            EXPECTED_GRID_STEP,
                            atol=1e-6,
                        )

                        and

                        np.isclose(
                            lon_step,
                            EXPECTED_GRID_STEP,
                            atol=1e-6,
                        )

                    )


                    if not daily_result[
                        "grid_ok"
                    ]:

                        raise RuntimeError(
                            "UTCI grid is not 0.25 degrees."
                        )


                    # ----------------------------------------
                    # GRID LOOKUP
                    # ----------------------------------------

                    lat_lookup = build_grid_lookup(
                        latitudes
                    )


                    lon_lookup = build_grid_lookup(
                        longitudes
                    )


                    found_pairs = [

                        (
                            lat,
                            lon
                        )

                        for (
                            lat,
                            lon
                        )
                        in required_pairs

                        if (
                            lat
                            in
                            lat_lookup

                            and

                            lon
                            in
                            lon_lookup
                        )

                    ]


                    daily_result[
                        "required_cells_found"
                    ] = len(
                        found_pairs
                    )


                    if (
                        len(
                            found_pairs
                        )
                        !=
                        len(
                            required_pairs
                        )
                    ):

                        raise RuntimeError(
                            "Not all frozen ERA5 cells "
                            "are present in this regional file."
                        )


                    # ----------------------------------------
                    # REQUIRED-CELL VALUE QA
                    # ----------------------------------------

                    utci = np.asarray(
                        ds[
                            variable_name
                        ].values,
                        dtype=float,
                    )


                    cell_series = []


                    for (
                        lat,
                        lon
                    ) in found_pairs:

                        lat_index = (
                            lat_lookup[
                                lat
                            ]
                        )

                        lon_index = (
                            lon_lookup[
                                lon
                            ]
                        )


                        series = utci[
                            :,
                            lat_index,
                            lon_index
                        ]


                        cell_series.append(
                            series
                        )


                    required_values = np.stack(
                        cell_series,
                        axis=1,
                    )


                    finite_required = int(
                        np.isfinite(
                            required_values
                        )
                        .all(
                            axis=0
                        )
                        .sum()
                    )


                    daily_result[
                        "required_cells_finite"
                    ] = finite_required


                    daily_result[
                        "required_cells_ok"
                    ] = (

                        finite_required
                        ==
                        len(
                            required_pairs
                        )

                    )


                    if not daily_result[
                        "required_cells_ok"
                    ]:

                        raise RuntimeError(
                            "One or more frozen city-relevant "
                            "ERA5 cells contains missing UTCI."
                        )


                    # ----------------------------------------
                    # KELVIN -> CELSIUS
                    # ----------------------------------------

                    required_values_c = (

                        required_values
                        -
                        273.15

                    )


                    c_min = float(
                        np.nanmin(
                            required_values_c
                        )
                    )

                    c_mean = float(
                        np.nanmean(
                            required_values_c
                        )
                    )

                    c_max = float(
                        np.nanmax(
                            required_values_c
                        )
                    )


                    daily_result[
                        "utci_min_c"
                    ] = c_min

                    daily_result[
                        "utci_mean_c"
                    ] = c_mean

                    daily_result[
                        "utci_max_c"
                    ] = c_max


                    # Broad plausibility bounds.
                    #
                    # These are deliberately permissive
                    # because the pilot spans very different
                    # European climates.

                    daily_result[
                        "physical_ok"
                    ] = (

                        c_min
                        >
                        -80

                        and

                        c_max
                        <
                        65

                    )


                    if not daily_result[
                        "physical_ok"
                    ]:

                        raise RuntimeError(
                            f"Implausible UTCI range: "
                            f"{c_min:.2f} to {c_max:.2f} C"
                        )


                    # ----------------------------------------
                    # OVERALL DAILY PASS
                    # ----------------------------------------

                    daily_result[
                        "overall_pass"
                    ] = all(
                        [

                            daily_result[
                                "readable"
                            ],

                            daily_result[
                                "variable_ok"
                            ],

                            daily_result[
                                "coordinates_ok"
                            ],

                            daily_result[
                                "hours"
                            ]
                            ==
                            24,

                            daily_result[
                                "duplicate_times"
                            ]
                            ==
                            0,

                            daily_result[
                                "time_date_ok"
                            ],

                            daily_result[
                                "grid_ok"
                            ],

                            daily_result[
                                "required_cells_ok"
                            ],

                            daily_result[
                                "physical_ok"
                            ],

                        ]
                    )


                    ds.close()


                except Exception as error:

                    daily_result[
                        "overall_pass"
                    ] = False


                    failures.append(

                        f"{request_id} | "
                        f"{Path(member).name}: "
                        f"{repr(error)}"

                    )


                    try:

                        ds.close()

                    except Exception:

                        pass


                finally:

                    if temp_path.exists():

                        temp_path.unlink()


                if daily_result[
                    "overall_pass"
                ]:

                    archive_result[
                        "daily_files_pass"
                    ] += 1

                else:

                    archive_result[
                        "daily_files_fail"
                    ] += 1


                daily_rows.append(
                    daily_result
                )


                # --------------------------------------------
                # LIGHT PROGRESS OUTPUT
                # --------------------------------------------

                if (

                    member_index == 1

                    or

                    member_index
                    ==
                    len(
                        members
                    )

                    or

                    member_index % 10
                    ==
                    0

                ):

                    print(
                        f"  DAY "
                        f"{member_index}/"
                        f"{len(members)} "
                        f"| "
                        f"{Path(member).name} "
                        f"| "
                        f"{'PASS' if daily_result['overall_pass'] else 'FAIL'}"
                    )


        # ----------------------------------------------------
        # ARCHIVE PASS
        # ----------------------------------------------------

        archive_result[
            "overall_pass"
        ] = all(
            [

                archive_result[
                    "archive_exists"
                ],

                archive_result[
                    "zip_valid"
                ],

                archive_result[
                    "zip_integrity_ok"
                ],

                archive_result[
                    "actual_daily_members"
                ]
                ==
                archive_result[
                    "expected_daily_members"
                ],

                archive_result[
                    "date_coverage_ok"
                ],

                archive_result[
                    "daily_files_fail"
                ]
                ==
                0,

                archive_result[
                    "daily_files_pass"
                ]
                ==
                archive_result[
                    "expected_daily_members"
                ],

            ]
        )


        archive_rows.append(
            archive_result
        )


        print(
            "\nARCHIVE STATUS:",
            (
                "PASS"
                if archive_result[
                    "overall_pass"
                ]
                else
                "FAIL"
            ),
        )


    # ========================================================
    # SAVE QA TABLES
    # ========================================================

    archives = pd.DataFrame(
        archive_rows
    )


    daily = pd.DataFrame(
        daily_rows
    )


    archives.to_parquet(
        OUTPUT_ARCHIVE_TABLE,
        index=False,
    )


    daily.to_parquet(
        OUTPUT_DAILY_TABLE,
        index=False,
    )


    # ========================================================
    # GLOBAL QA
    # ========================================================

    archive_pass_count = int(
        archives[
            "overall_pass"
        ]
        .sum()
    )


    daily_pass_count = int(
        daily[
            "overall_pass"
        ]
        .sum()
    )


    years_found = set(
        archives[
            "year"
        ]
        .unique()
        .tolist()
    )


    months_found = set(
        archives[
            "month"
        ]
        .unique()
        .tolist()
    )


    regions_found = set(
        archives[
            "region_id"
        ]
        .unique()
        .tolist()
    )


    total_duplicate_times = int(
        daily[
            "duplicate_times"
        ]
        .fillna(
            0
        )
        .sum()
    )


    failed_daily = int(
        (
            ~daily[
                "overall_pass"
            ]
        )
        .sum()
    )


    global_pass = all(
        [

            len(
                archives
            )
            ==
            EXPECTED_ARCHIVES,

            archive_pass_count
            ==
            EXPECTED_ARCHIVES,

            len(
                daily
            )
            ==
            EXPECTED_DAILY_NETCDFS,

            daily_pass_count
            ==
            EXPECTED_DAILY_NETCDFS,

            years_found
            ==
            EXPECTED_YEARS,

            months_found
            ==
            EXPECTED_MONTHS,

            regions_found
            ==
            EXPECTED_REGIONS,

            total_duplicate_times
            ==
            0,

            failed_daily
            ==
            0,

            len(
                failures
            )
            ==
            0,

        ]
    )


    # ========================================================
    # REPORT
    # ========================================================

    min_utci = (
        daily[
            "utci_min_c"
        ]
        .min()
    )


    mean_utci = (
        daily[
            "utci_mean_c"
        ]
        .mean()
    )


    max_utci = (
        daily[
            "utci_max_c"
        ]
        .max()
    )


    report = [

        "=" * 80,

        "ORBIDENSE",

        "PHASE 2 - ERA5-HEAT UTCI PILOT VALIDATION",

        "=" * 80,

        "",

        f"ARCHIVES EXPECTED: {EXPECTED_ARCHIVES}",

        f"ARCHIVES VALIDATED: {len(archives)}",

        f"ARCHIVES PASSING: {archive_pass_count}",

        f"ARCHIVES FAILING: "
        f"{len(archives) - archive_pass_count}",

        "",

        f"DAILY NETCDF EXPECTED: "
        f"{EXPECTED_DAILY_NETCDFS}",

        f"DAILY NETCDF VALIDATED: {len(daily)}",

        f"DAILY NETCDF PASSING: {daily_pass_count}",

        f"DAILY NETCDF FAILING: {failed_daily}",

        "",

        f"YEARS FOUND: {sorted(years_found)}",

        f"MONTHS FOUND: {sorted(months_found)}",

        f"REGIONS FOUND: {sorted(regions_found)}",

        "",

        f"FROZEN ERA5 CELLS: "
        f"{EXPECTED_FROZEN_CELLS}",

        "",

        f"TOTAL DUPLICATE TIMESTAMPS: "
        f"{total_duplicate_times}",

        "",

        f"MIN REQUIRED-CELL UTCI C: "
        f"{min_utci:.3f}",

        f"MEAN DAILY REQUIRED-CELL UTCI C: "
        f"{mean_utci:.3f}",

        f"MAX REQUIRED-CELL UTCI C: "
        f"{max_utci:.3f}",

        "",

        f"GLOBAL STATUS: "
        f"{'PASS' if global_pass else 'FAIL'}",

    ]


    if failures:

        report.extend(
            [
                "",
                "FAILURES:",
            ]
        )

        report.extend(
            failures
        )


    OUTPUT_REPORT.write_text(
        "\n".join(
            report
        ),
        encoding="utf-8",
    )


    # ========================================================
    # FINAL CONSOLE SUMMARY
    # ========================================================

    print("\n" + "=" * 80)
    print("UTCI PILOT VALIDATION SUMMARY")
    print("=" * 80)

    print(
        "ARCHIVES EXPECTED:",
        EXPECTED_ARCHIVES,
    )

    print(
        "ARCHIVES PASSING:",
        archive_pass_count,
    )

    print(
        "DAILY NETCDF EXPECTED:",
        EXPECTED_DAILY_NETCDFS,
    )

    print(
        "DAILY NETCDF PASSING:",
        daily_pass_count,
    )

    print(
        "YEARS:",
        sorted(
            years_found
        ),
    )

    print(
        "MONTHS:",
        sorted(
            months_found
        ),
    )

    print(
        "REGIONS:",
        sorted(
            regions_found
        ),
    )

    print(
        "DUPLICATE TIMESTAMPS:",
        total_duplicate_times,
    )

    print(
        "MIN UTCI C:",
        round(
            min_utci,
            3,
        ),
    )

    print(
        "MAX UTCI C:",
        round(
            max_utci,
            3,
        ),
    )


    print("\nARCHIVE QA TABLE:")
    print(
        OUTPUT_ARCHIVE_TABLE
    )

    print("\nDAILY QA TABLE:")
    print(
        OUTPUT_DAILY_TABLE
    )

    print("\nREPORT:")
    print(
        OUTPUT_REPORT
    )


    if not global_pass:

        print("\n" + "=" * 80)
        print("ERA5-HEAT UTCI PILOT VALIDATION: FAIL")
        print("=" * 80)

        raise RuntimeError(
            "UTCI pilot failed scientific/structural QA. "
            "Inspect the validation tables and report."
        )


    print("\n" + "=" * 80)
    print("ERA5-HEAT UTCI PILOT VALIDATION: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()