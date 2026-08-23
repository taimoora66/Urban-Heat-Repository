from pathlib import Path
import re

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 24
#
# VALIDATE ERA5 2M TEMPERATURE PILOT
#
# Expected:
#   3 years
#   × 3 months
#   × 8 regions
#   = 72 monthly NetCDF files
#
# Checks:
# - all 72 files exist
# - files readable
# - T2m variable present
# - coordinates valid
# - hourly time coverage correct
# - no duplicate timestamps
# - 0.25° ERA5 grid
# - required regional cells present
# - required values finite
# - Kelvin -> Celsius conversion plausible
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

PILOT_DIR = (
    PHASE2_ROOT
    / "raw"
    / "t2m"
    / "pilot"
)

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)


REGION_FILE = (
    CONFIG_DIR
    / "phase2_required_cells_by_region.parquet"
)

OUTPUT_QA = (
    VALIDATION_DIR
    / "t2m_pilot_file_validation.parquet"
)

OUTPUT_REPORT = (
    VALIDATION_DIR
    / "t2m_pilot_validation_report.txt"
)


PILOT_YEARS = [
    1991,
    2005,
    2020,
]

MONTHS = [
    6,
    7,
    8,
]

REGIONS = [
    "R01",
    "R02",
    "R03",
    "R04",
    "R05",
    "R06",
    "R07",
    "R08",
]

EXPECTED_FILES = 72


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def first_existing(
    available,
    candidates,
):

    for candidate in candidates:

        if candidate in available:

            return candidate

    return None


def normalize_lon(value):

    value = float(value)

    if value > 180:
        value -= 360

    return value


def identify_schema(ds):

    variable = first_existing(
        list(ds.data_vars),
        [
            "t2m",
            "2t",
            "2m_temperature",
        ],
    )

    if variable is None:

        if len(ds.data_vars) == 1:
            variable = list(ds.data_vars)[0]
        else:
            raise RuntimeError(
                f"Cannot identify T2m variable: "
                f"{list(ds.data_vars)}"
            )


    lat = first_existing(
        list(ds.coords),
        [
            "latitude",
            "lat",
        ],
    )

    lon = first_existing(
        list(ds.coords),
        [
            "longitude",
            "lon",
        ],
    )

    time = first_existing(
        list(ds.coords),
        [
            "valid_time",
            "time",
        ],
    )


    if not all(
        [
            variable,
            lat,
            lon,
            time,
        ]
    ):

        raise RuntimeError(
            "Unable to identify full ERA5 T2m schema."
        )


    return (
        variable,
        lat,
        lon,
        time,
    )


def median_step(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) < 2:
        return np.nan

    return float(
        np.median(
            np.abs(
                np.diff(
                    np.sort(
                        np.unique(
                            values
                        )
                    )
                )
            )
        )
    )


def expected_hours(
    year,
    month,
):

    return int(
        pd.Period(
            f"{year}-{month:02d}"
        ).days_in_month
        *
        24
    )


def locate_file(
    year,
    month,
    region,
):

    patterns = [

        f"*{year}*{month:02d}*{region}*.nc",

        f"*{year}_{month:02d}_{region}*.nc",

        f"*{year}{month:02d}*{region}*.nc",
    ]


    matches = []


    for pattern in patterns:

        matches.extend(
            PILOT_DIR.glob(
                pattern
            )
        )


    unique = sorted(
        set(
            matches
        )
    )


    if len(unique) == 0:

        return None


    if len(unique) > 1:

        raise RuntimeError(
            f"Multiple T2m files match "
            f"{year}-{month:02d} {region}:\n"
            +
            "\n".join(
                str(path)
                for path in unique
            )
        )


    return unique[0]


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 24 — VALIDATE ERA5 T2M PILOT"
    )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    if not REGION_FILE.exists():

        raise FileNotFoundError(
            REGION_FILE
        )


    region_cells = pd.read_parquet(
        REGION_FILE
    )


    region_cells[
        "cell_lon"
    ] = (
        region_cells[
            "cell_lon"
        ]
        .apply(
            normalize_lon
        )
    )


    actual_files = list(
        PILOT_DIR.glob(
            "*.nc"
        )
    )


    print(
        "\nPILOT FILES FOUND:",
        len(
            actual_files
        ),
    )


    if len(
        actual_files
    ) != EXPECTED_FILES:

        raise RuntimeError(
            f"Expected {EXPECTED_FILES} T2m pilot files "
            f"but found {len(actual_files)}."
        )


    rows = []


    global_min = np.inf
    global_max = -np.inf


    request_index = 0


    for year in PILOT_YEARS:

        for month in MONTHS:

            for region in REGIONS:

                request_index += 1


                banner(
                    f"T2M {request_index}/{EXPECTED_FILES} "
                    f"| {year}-{month:02d} | {region}"
                )


                path = locate_file(
                    year,
                    month,
                    region,
                )


                result = {

                    "year":
                        year,

                    "month":
                        month,

                    "region_id":
                        region,

                    "path":
                        (
                            str(
                                path.relative_to(
                                    PROJECT_ROOT
                                )
                            )
                            if path
                            else None
                        ),

                    "file_exists":
                        path is not None,

                    "file_size_bytes":
                        (
                            path.stat().st_size
                            if path
                            else np.nan
                        ),

                    "readable":
                        False,

                    "variable_ok":
                        False,

                    "coordinates_ok":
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

                    "time_coverage_ok":
                        False,

                    "lat_step":
                        np.nan,

                    "lon_step":
                        np.nan,

                    "grid_ok":
                        False,

                    "required_cells":
                        np.nan,

                    "required_cells_found":
                        np.nan,

                    "required_cells_finite":
                        np.nan,

                    "required_cells_ok":
                        False,

                    "t2m_min_c":
                        np.nan,

                    "t2m_mean_c":
                        np.nan,

                    "t2m_max_c":
                        np.nan,

                    "physical_ok":
                        False,

                    "overall_pass":
                        False,
                }


                if path is None:

                    rows.append(
                        result
                    )

                    print(
                        "FILE: MISSING"
                    )

                    continue


                print(
                    "FILE:",
                    path.name,
                )


                try:

                    ds = xr.open_dataset(
                        path,
                        engine="h5netcdf",
                    )

                    ds.load()

                    result[
                        "readable"
                    ] = True


                    (
                        variable_name,
                        lat_name,
                        lon_name,
                        time_name,
                    ) = identify_schema(
                        ds
                    )


                    result[
                        "variable_ok"
                    ] = True


                    latitudes = np.asarray(
                        ds[
                            lat_name
                        ].values,
                        dtype=float,
                    )


                    raw_longitudes = np.asarray(
                        ds[
                            lon_name
                        ].values,
                        dtype=float,
                    )


                    longitudes = np.asarray(
                        [
                            normalize_lon(
                                value
                            )
                            for value
                            in raw_longitudes
                        ],
                        dtype=float,
                    )


                    times = pd.to_datetime(
                        ds[
                            time_name
                        ].values
                    )


                    result[
                        "coordinates_ok"
                    ] = True


                    actual_hours = len(
                        times
                    )


                    duplicate_times = int(
                        pd.Index(
                            times
                        )
                        .duplicated()
                        .sum()
                    )


                    result[
                        "actual_hours"
                    ] = actual_hours


                    result[
                        "duplicate_times"
                    ] = duplicate_times


                    expected = result[
                        "expected_hours"
                    ]


                    start_expected = pd.Timestamp(
                        year=year,
                        month=month,
                        day=1,
                        hour=0,
                    )


                    final_day = pd.Period(
                        f"{year}-{month:02d}"
                    ).days_in_month


                    end_expected = pd.Timestamp(
                        year=year,
                        month=month,
                        day=final_day,
                        hour=23,
                    )


                    result[
                        "time_coverage_ok"
                    ] = bool(
                        actual_hours
                        ==
                        expected
                        and
                        duplicate_times
                        ==
                        0
                        and
                        times.min()
                        ==
                        start_expected
                        and
                        times.max()
                        ==
                        end_expected
                    )


                    lat_step = median_step(
                        latitudes
                    )


                    lon_step = median_step(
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
                    ] = bool(
                        np.isclose(
                            lat_step,
                            0.25,
                            atol=1e-6,
                        )
                        and
                        np.isclose(
                            lon_step,
                            0.25,
                            atol=1e-6,
                        )
                    )


                    # ----------------------------------------
                    # REQUIRED CELL QA
                    # ----------------------------------------

                    required = (
                        region_cells.loc[
                            region_cells[
                                "region_id"
                            ]
                            ==
                            region,
                            [
                                "cell_lat",
                                "cell_lon",
                            ],
                        ]
                        .drop_duplicates()
                        .copy()
                    )


                    result[
                        "required_cells"
                    ] = len(
                        required
                    )


                    file_lat_set = {
                        round(
                            float(value),
                            6,
                        )
                        for value
                        in latitudes
                    }


                    file_lon_set = {
                        round(
                            float(value),
                            6,
                        )
                        for value
                        in longitudes
                    }


                    found = 0
                    finite = 0


                    variable = ds[
                        variable_name
                    ]


                    units = str(
                        variable.attrs.get(
                            "units",
                            ""
                        )
                    ).lower()


                    selected_values = []


                    for cell in required.itertuples(
                        index=False
                    ):

                        lat = round(
                            float(
                                cell.cell_lat
                            ),
                            6,
                        )

                        lon = round(
                            normalize_lon(
                                cell.cell_lon
                            ),
                            6,
                        )


                        if (
                            lat not in file_lat_set
                            or
                            lon not in file_lon_set
                        ):

                            continue


                        found += 1


                        lat_idx = int(
                            np.argmin(
                                np.abs(
                                    latitudes
                                    -
                                    lat
                                )
                            )
                        )


                        lon_idx = int(
                            np.argmin(
                                np.abs(
                                    longitudes
                                    -
                                    lon
                                )
                            )
                        )


                        values = np.asarray(
                            variable.isel(
                                {
                                    lat_name:
                                        lat_idx,

                                    lon_name:
                                        lon_idx,
                                }
                            ).values,
                            dtype=float,
                        ).reshape(
                            -1
                        )


                        if np.all(
                            np.isfinite(
                                values
                            )
                        ):

                            finite += 1


                        selected_values.append(
                            values
                        )


                    result[
                        "required_cells_found"
                    ] = found


                    result[
                        "required_cells_finite"
                    ] = finite


                    result[
                        "required_cells_ok"
                    ] = bool(
                        found
                        ==
                        len(
                            required
                        )
                        and
                        finite
                        ==
                        len(
                            required
                        )
                    )


                    if selected_values:

                        all_values = np.concatenate(
                            selected_values
                        )


                        mean_raw = float(
                            np.nanmean(
                                all_values
                            )
                        )


                        if (
                            "kelvin"
                            in units
                            or
                            units.strip()
                            ==
                            "k"
                            or
                            mean_raw
                            >
                            150
                        ):

                            all_values = (
                                all_values
                                -
                                273.15
                            )


                        t_min = float(
                            np.nanmin(
                                all_values
                            )
                        )

                        t_mean = float(
                            np.nanmean(
                                all_values
                            )
                        )

                        t_max = float(
                            np.nanmax(
                                all_values
                            )
                        )


                        result[
                            "t2m_min_c"
                        ] = t_min


                        result[
                            "t2m_mean_c"
                        ] = t_mean


                        result[
                            "t2m_max_c"
                        ] = t_max


                        result[
                            "physical_ok"
                        ] = bool(
                            t_min
                            >
                            -80
                            and
                            t_max
                            <
                            65
                        )


                        global_min = min(
                            global_min,
                            t_min,
                        )


                        global_max = max(
                            global_max,
                            t_max,
                        )


                    result[
                        "overall_pass"
                    ] = bool(
                        result[
                            "file_exists"
                        ]
                        and
                        result[
                            "readable"
                        ]
                        and
                        result[
                            "variable_ok"
                        ]
                        and
                        result[
                            "coordinates_ok"
                        ]
                        and
                        result[
                            "time_coverage_ok"
                        ]
                        and
                        result[
                            "grid_ok"
                        ]
                        and
                        result[
                            "required_cells_ok"
                        ]
                        and
                        result[
                            "physical_ok"
                        ]
                    )


                    print(
                        "HOURS:",
                        actual_hours,
                        "/",
                        expected,
                    )


                    print(
                        "REQUIRED CELLS:",
                        found,
                        "/",
                        len(
                            required
                        ),
                    )


                    print(
                        "FINITE CELLS:",
                        finite,
                        "/",
                        len(
                            required
                        ),
                    )


                    print(
                        "T2M °C:",
                        round(
                            result[
                                "t2m_min_c"
                            ],
                            2,
                        ),
                        "to",
                        round(
                            result[
                                "t2m_max_c"
                            ],
                            2,
                        ),
                    )


                    print(
                        "STATUS:",
                        (
                            "PASS"
                            if result[
                                "overall_pass"
                            ]
                            else "FAIL"
                        ),
                    )


                    ds.close()


                except Exception as error:

                    print(
                        "ERROR:",
                        repr(
                            error
                        ),
                    )


                rows.append(
                    result
                )


    # ========================================================
    # FINAL REPORT
    # ========================================================

    qa = pd.DataFrame(
        rows
    )


    qa.to_parquet(
        OUTPUT_QA,
        index=False,
    )


    passing = int(
        qa[
            "overall_pass"
        ]
        .sum()
    )


    failing = int(
        len(
            qa
        )
        -
        passing
    )


    banner(
        "ERA5 T2M PILOT VALIDATION SUMMARY"
    )


    print(
        "FILES EXPECTED:",
        EXPECTED_FILES,
    )


    print(
        "FILES PASSING:",
        passing,
    )


    print(
        "FILES FAILING:",
        failing,
    )


    print(
        "YEARS:",
        PILOT_YEARS,
    )


    print(
        "MONTHS:",
        MONTHS,
    )


    print(
        "REGIONS:",
        REGIONS,
    )


    print(
        "GLOBAL T2M MIN C:",
        round(
            float(
                global_min
            ),
            3,
        ),
    )


    print(
        "GLOBAL T2M MAX C:",
        round(
            float(
                global_max
            ),
            3,
        ),
    )


    failed = qa[
        qa[
            "overall_pass"
        ]
        ==
        False
    ]


    with OUTPUT_REPORT.open(
        "w",
        encoding="utf-8",
    ) as file:

        file.write(
            "ORBIDENSE PHASE 2\n"
        )

        file.write(
            "ERA5 T2M PILOT VALIDATION\n\n"
        )

        file.write(
            f"Expected files: {EXPECTED_FILES}\n"
        )

        file.write(
            f"Passing files: {passing}\n"
        )

        file.write(
            f"Failing files: {failing}\n"
        )

        file.write(
            f"Global min C: {global_min}\n"
        )

        file.write(
            f"Global max C: {global_max}\n\n"
        )


        if not failed.empty:

            file.write(
                "FAILED FILES\n"
            )

            file.write(
                failed.to_string(
                    index=False
                )
            )


    print(
        "\nQA TABLE:"
    )

    print(
        OUTPUT_QA
    )


    print(
        "\nREPORT:"
    )

    print(
        OUTPUT_REPORT
    )


    if failing != 0:

        banner(
            "ERA5 T2M PILOT VALIDATION: FAIL"
        )

        raise RuntimeError(
            "T2m pilot failed QA. "
            "Inspect failed validation rows."
        )


    banner(
        "ERA5 T2M PILOT VALIDATION: PASS"
    )


if __name__ == "__main__":

    main()