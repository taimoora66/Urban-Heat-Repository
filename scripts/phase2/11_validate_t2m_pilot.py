from pathlib import Path
import json
from calendar import monthrange

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 11
#
# VALIDATE ERA5 T2M PILOT
#
# PURPOSE
# ------------------------------------------------------------
# Validate all 72 pilot NetCDF files:
#
# - expected number of files
# - correct years / months / regions
# - NetCDF readability
# - T2m variable
# - valid_time coordinate
# - Kelvin units
# - expected hourly counts
# - no duplicate timestamps
# - 0.25 degree grid
# - no missing temperature values
# - physical plausibility
# - requested geographic coverage
# - frozen ERA5 cells contained in each regional download
#
# Outputs:
# - detailed parquet QA table
# - text QA report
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
    / "t2m"
    / "pilot"
    / "t2m_pilot_manifest.json"
)

SCHEMA_FILE = (
    PHASE2_ROOT
    / "config"
    / "era5_t2m_schema.json"
)

CELL_ASSIGNMENT_FILE = (
    PHASE2_ROOT
    / "config"
    / "phase2_required_cells_by_region.parquet"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "validation"
)

OUTPUT_TABLE = (
    OUTPUT_DIR
    / "t2m_pilot_validation.parquet"
)

OUTPUT_REPORT = (
    OUTPUT_DIR
    / "t2m_pilot_validation_report.txt"
)


# ============================================================
# EXPECTED
# ============================================================

EXPECTED_FILES = 72

EXPECTED_GRID_STEP = 0.25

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


# ============================================================
# HELPERS
# ============================================================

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


def expected_hours(
    year,
    month,
):

    days = monthrange(
        year,
        month,
    )[1]

    return (
        days
        *
        24
    )


def round_grid(
    values,
):

    return np.round(
        np.asarray(
            values,
            dtype=float,
        ),
        6,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 11 — VALIDATE ERA5 T2M PILOT")
    print("=" * 80)


    # --------------------------------------------------------
    # INPUTS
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


    OUTPUT_DIR.mkdir(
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
    ) != EXPECTED_FILES:

        raise RuntimeError(
            f"Expected {EXPECTED_FILES} manifest records "
            f"but found {len(manifest)}."
        )


    # --------------------------------------------------------
    # LOAD FROZEN SCHEMA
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


    # --------------------------------------------------------
    # LOAD FROZEN REQUIRED CELLS
    # --------------------------------------------------------

    required_cells = pd.read_parquet(
        CELL_ASSIGNMENT_FILE
    )


    print(
        "\nFROZEN REQUIRED ERA5 CELLS:",
        len(
            required_cells
        ),
    )


    # --------------------------------------------------------
    # VALIDATION LOOP
    # --------------------------------------------------------

    rows = []

    failures = []


    for index, item in enumerate(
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


        path = (
            PROJECT_ROOT
            / item[
                "target"
            ]
        )


        print("\n" + "-" * 80)

        print(
            f"{index}/{len(manifest)} | "
            f"{request_id} | "
            f"{year}-{month:02d} | "
            f"{region_id}"
        )


        result = {

            "request_id":
                request_id,

            "year":
                year,

            "month":
                month,

            "region_id":
                region_id,

            "file_exists":
                False,

            "file_size_bytes":
                np.nan,

            "readable":
                False,

            "variable_ok":
                False,

            "time_ok":
                False,

            "expected_hours":
                expected_hours(
                    year,
                    month,
                ),

            "actual_hours":
                np.nan,

            "duplicate_times":
                np.nan,

            "units":
                None,

            "units_ok":
                False,

            "lat_step":
                np.nan,

            "lon_step":
                np.nan,

            "grid_ok":
                False,

            "missing_values":
                np.nan,

            "celsius_min":
                np.nan,

            "celsius_mean":
                np.nan,

            "celsius_max":
                np.nan,

            "physical_ok":
                False,

            "required_region_cells":
                0,

            "required_region_cells_found":
                0,

            "required_cells_ok":
                False,

            "overall_pass":
                False,
        }


        # ----------------------------------------------------
        # FILE EXISTS
        # ----------------------------------------------------

        if not path.exists():

            failures.append(
                f"{request_id}: file missing"
            )

            rows.append(
                result
            )

            print(
                "FAIL: file missing"
            )

            continue


        result[
            "file_exists"
        ] = True

        result[
            "file_size_bytes"
        ] = path.stat().st_size


        # ----------------------------------------------------
        # OPEN NETCDF
        # ----------------------------------------------------

        try:

            ds = xr.open_dataset(
                path
            )

        except Exception as error:

            failures.append(
                f"{request_id}: unreadable NetCDF: {repr(error)}"
            )

            rows.append(
                result
            )

            print(
                "FAIL: unreadable NetCDF"
            )

            continue


        result[
            "readable"
        ] = True


        # ----------------------------------------------------
        # VARIABLE
        # ----------------------------------------------------

        if variable_name not in ds.data_vars:

            failures.append(
                f"{request_id}: variable {variable_name} missing"
            )

            ds.close()

            rows.append(
                result
            )

            print(
                "FAIL: T2m variable missing"
            )

            continue


        result[
            "variable_ok"
        ] = True


        da = ds[
            variable_name
        ]


        # ----------------------------------------------------
        # COORDINATES
        # ----------------------------------------------------

        required_coordinates = [
            latitude_name,
            longitude_name,
            time_name,
        ]


        missing_coordinates = [

            coordinate

            for coordinate
            in required_coordinates

            if coordinate not in ds.coords

        ]


        if missing_coordinates:

            failures.append(
                f"{request_id}: missing coordinates "
                f"{missing_coordinates}"
            )

            ds.close()

            rows.append(
                result
            )

            print(
                "FAIL: coordinate missing"
            )

            continue


        # ----------------------------------------------------
        # TIME QA
        # ----------------------------------------------------

        times = (
            ds[
                time_name
            ]
            .values
        )


        actual_hours = len(
            times
        )


        duplicate_times = (
            actual_hours
            -
            len(
                np.unique(
                    times
                )
            )
        )


        result[
            "actual_hours"
        ] = actual_hours

        result[
            "duplicate_times"
        ] = duplicate_times


        result[
            "time_ok"
        ] = (

            actual_hours
            ==
            result[
                "expected_hours"
            ]

            and

            duplicate_times
            ==
            0

        )


        # ----------------------------------------------------
        # SPATIAL GRID
        # ----------------------------------------------------

        latitudes = round_grid(
            ds[
                latitude_name
            ]
            .values
        )

        longitudes = round_grid(
            ds[
                longitude_name
            ]
            .values
        )


        lat_step = coordinate_step(
            latitudes
        )

        lon_step = coordinate_step(
            longitudes
        )


        result[
            "lat_step"
        ] = lat_step

        result[
            "lon_step"
        ] = lon_step


        result[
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


        # ----------------------------------------------------
        # UNIT QA
        # ----------------------------------------------------

        units = (
            da.attrs.get(
                "units",
                ""
            )
            or
            ""
        )


        result[
            "units"
        ] = units


        result[
            "units_ok"
        ] = (

            units.strip().lower()
            in {
                "k",
                "kelvin",
            }

        )


        # ----------------------------------------------------
        # TEMPERATURE QA
        # ----------------------------------------------------

        values = np.asarray(
            da.values,
            dtype=float,
        )


        missing_values = int(
            np.isnan(
                values
            )
            .sum()
        )


        result[
            "missing_values"
        ] = missing_values


        values_c = (
            values
            -
            273.15
        )


        c_min = float(
            np.nanmin(
                values_c
            )
        )

        c_mean = float(
            np.nanmean(
                values_c
            )
        )

        c_max = float(
            np.nanmax(
                values_c
            )
        )


        result[
            "celsius_min"
        ] = c_min

        result[
            "celsius_mean"
        ] = c_mean

        result[
            "celsius_max"
        ] = c_max


        result[
            "physical_ok"
        ] = (

            c_min > -80

            and

            c_max < 65

        )


        # ----------------------------------------------------
        # REQUIRED FROZEN CELL QA
        # ----------------------------------------------------

        region_cells = (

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
            .copy()

        )


        result[
            "required_region_cells"
        ] = len(
            region_cells
        )


        downloaded_cells = {

            (
                round(
                    float(lat),
                    6,
                ),
                round(
                    float(lon),
                    6,
                )
            )

            for lat
            in latitudes

            for lon
            in longitudes

        }


        required_cell_pairs = {

            (
                round(
                    float(row.cell_lat),
                    6,
                ),
                round(
                    float(row.cell_lon),
                    6,
                )
            )

            for row
            in region_cells.itertuples()

        }


        found_cells = (
            required_cell_pairs
            &
            downloaded_cells
        )


        result[
            "required_region_cells_found"
        ] = len(
            found_cells
        )


        result[
            "required_cells_ok"
        ] = (

            len(
                found_cells
            )
            ==
            len(
                required_cell_pairs
            )

        )


        # ----------------------------------------------------
        # OVERALL
        # ----------------------------------------------------

        result[
            "overall_pass"
        ] = all(
            [

                result[
                    "file_exists"
                ],

                result[
                    "readable"
                ],

                result[
                    "variable_ok"
                ],

                result[
                    "time_ok"
                ],

                result[
                    "units_ok"
                ],

                result[
                    "grid_ok"
                ],

                result[
                    "physical_ok"
                ],

                result[
                    "required_cells_ok"
                ],

            ]
        )


        if not result[
            "overall_pass"
        ]:

            failures.append(
                f"{request_id}: structural QA failed"
            )


        print(
            "HOURS:",
            actual_hours,
            "/",
            result[
                "expected_hours"
            ],
        )

        print(
            "GRID:",
            lat_step,
            lon_step,
        )

        print(
            "UNITS:",
            units,
        )

        print(
            "TEMP C:",
            round(
                c_min,
                2,
            ),
            "to",
            round(
                c_max,
                2,
            ),
        )

        print(
            "REQUIRED CELLS:",
            result[
                "required_region_cells_found"
            ],
            "/",
            result[
                "required_region_cells"
            ],
        )

        print(
            "STATUS:",
            (
                "PASS"
                if result[
                    "overall_pass"
                ]
                else
                "FAIL"
            ),
        )


        ds.close()


        rows.append(
            result
        )


    # --------------------------------------------------------
    # RESULTS TABLE
    # --------------------------------------------------------

    results = pd.DataFrame(
        rows
    )


    results.to_parquet(
        OUTPUT_TABLE,
        index=False,
    )


    # --------------------------------------------------------
    # GLOBAL QA
    # --------------------------------------------------------

    valid_file_count = int(
        results[
            "overall_pass"
        ]
        .sum()
    )


    years_found = set(
        results[
            "year"
        ]
        .unique()
        .tolist()
    )


    months_found = set(
        results[
            "month"
        ]
        .unique()
        .tolist()
    )


    total_required_found = (

        required_cells[
            [
                "cell_lat",
                "cell_lon",
            ]
        ]
        .drop_duplicates()
        .shape[
            0
        ]

    )


    global_pass = (

        len(
            results
        )
        ==
        EXPECTED_FILES

        and

        valid_file_count
        ==
        EXPECTED_FILES

        and

        years_found
        ==
        EXPECTED_YEARS

        and

        months_found
        ==
        EXPECTED_MONTHS

        and

        total_required_found
        ==
        1848

        and

        len(
            failures
        )
        ==
        0

    )


    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    report_lines = [

        "=" * 80,

        "ORBIDENSE",

        "PHASE 2 — ERA5 T2M PILOT VALIDATION",

        "=" * 80,

        "",

        f"MANIFEST RECORDS: {len(manifest)}",

        f"FILES VALIDATED: {len(results)}",

        f"FILES PASSING: {valid_file_count}",

        f"FILES FAILING: {len(results) - valid_file_count}",

        "",

        f"YEARS FOUND: {sorted(years_found)}",

        f"MONTHS FOUND: {sorted(months_found)}",

        "",

        f"FROZEN ERA5 CELLS: {total_required_found}",

        "",

        f"MIN TEMPERATURE C: "
        f"{results['celsius_min'].min():.3f}",

        f"MAX TEMPERATURE C: "
        f"{results['celsius_max'].max():.3f}",

        "",

        f"TOTAL MISSING VALUES: "
        f"{int(results['missing_values'].sum())}",

        f"TOTAL DUPLICATE TIMESTAMPS: "
        f"{int(results['duplicate_times'].sum())}",

        "",

        f"GLOBAL STATUS: "
        f"{'PASS' if global_pass else 'FAIL'}",

    ]


    if failures:

        report_lines.extend(
            [
                "",
                "FAILURES:",
            ]
        )

        report_lines.extend(
            failures
        )


    OUTPUT_REPORT.write_text(
        "\n".join(
            report_lines
        ),
        encoding="utf-8",
    )


    # --------------------------------------------------------
    # FINAL OUTPUT
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("T2M PILOT VALIDATION SUMMARY")
    print("=" * 80)


    print(
        "FILES EXPECTED:",
        EXPECTED_FILES,
    )

    print(
        "FILES VALIDATED:",
        len(
            results
        ),
    )

    print(
        "FILES PASSING:",
        valid_file_count,
    )

    print(
        "FILES FAILING:",
        len(
            results
        )
        -
        valid_file_count,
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
        "FROZEN ERA5 CELLS:",
        total_required_found,
    )

    print(
        "TOTAL MISSING VALUES:",
        int(
            results[
                "missing_values"
            ]
            .sum()
        ),
    )

    print(
        "TOTAL DUPLICATE TIMESTAMPS:",
        int(
            results[
                "duplicate_times"
            ]
            .sum()
        ),
    )


    print("\nOUTPUT TABLE:")
    print(
        OUTPUT_TABLE
    )

    print("\nOUTPUT REPORT:")
    print(
        OUTPUT_REPORT
    )


    if not global_pass:

        print("\n" + "=" * 80)
        print("ERA5 T2M PILOT VALIDATION: FAIL")
        print("=" * 80)

        raise RuntimeError(
            "T2m pilot QA failed. "
            "Inspect the validation report."
        )


    print("\n" + "=" * 80)
    print("ERA5 T2M PILOT VALIDATION: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()