from pathlib import Path
import json
import shutil
import zipfile

import numpy as np
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 13
#
# ERA5-HEAT UTCI
# EXTRACT + VALIDATE + FREEZE SCHEMA
#
# PURPOSE
# ------------------------------------------------------------
# 1. Inspect smoke-test ZIP
# 2. Verify exactly one NetCDF member
# 3. Extract NetCDF safely
# 4. Open with xarray
# 5. Detect UTCI variable
# 6. Detect latitude / longitude / time coordinates
# 7. Validate 24 hourly observations
# 8. Validate 0.25 degree grid
# 9. Inspect units and temperature values
# 10. Freeze schema for downstream processing
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

SMOKE_DIR = (
    PHASE2_ROOT
    / "raw"
    / "utci"
    / "smoke_test"
)

ZIP_FILE = (
    SMOKE_DIR
    / "era5_heat_utci_smoke_1991_06_01.download"
)

EXTRACT_DIR = (
    SMOKE_DIR
    / "extracted"
)

SCHEMA_FILE = (
    PHASE2_ROOT
    / "config"
    / "era5_heat_utci_schema.json"
)

VALIDATION_FILE = (
    PHASE2_ROOT
    / "validation"
    / "utci_smoke_validation.txt"
)


EXPECTED_HOURS = 24
EXPECTED_GRID_STEP = 0.25


# ============================================================
# HELPERS
# ============================================================

def first_existing(
    candidates,
    available,
):

    for candidate in candidates:

        if candidate in available:

            return candidate

    return None


def coordinate_step(values):

    values = np.asarray(
        values,
        dtype=float,
    )

    values = np.unique(
        values
    )

    if len(values) < 2:

        return None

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


def normalize_temperature(
    values,
    units,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    unit_text = (
        units
        or
        ""
    ).strip().lower()

    mean_value = float(
        np.nanmean(
            values
        )
    )

    if (
        unit_text in {
            "k",
            "kelvin",
        }
        or
        mean_value > 150
    ):

        return (
            values - 273.15,
            "Kelvin -> Celsius",
        )

    return (
        values,
        "Already Celsius / no conversion",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 13 — VALIDATE + FREEZE ERA5-HEAT UTCI SCHEMA")
    print("=" * 80)


    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    if not ZIP_FILE.exists():

        raise FileNotFoundError(
            f"UTCI smoke-test archive missing:\n{ZIP_FILE}"
        )


    EXTRACT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    SCHEMA_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    print("\nINPUT")
    print("-" * 80)

    print(
        ZIP_FILE
    )

    print(
        "SIZE:",
        ZIP_FILE.stat().st_size,
        "bytes",
    )


    # --------------------------------------------------------
    # ZIP INSPECTION
    # --------------------------------------------------------

    with zipfile.ZipFile(
        ZIP_FILE,
        "r",
    ) as archive:

        members = archive.namelist()


        print("\nARCHIVE CONTENTS")
        print("-" * 80)

        print(
            "FILES:",
            len(
                members
            ),
        )


        for member in members:

            print(
                member
            )


        netcdf_members = [

            member

            for member in members

            if member.lower().endswith(
                ".nc"
            )

        ]


        if len(
            netcdf_members
        ) != 1:

            raise RuntimeError(
                "Expected exactly one NetCDF file "
                f"inside UTCI archive but found "
                f"{len(netcdf_members)}."
            )


        internal_name = (
            netcdf_members[
                0
            ]
        )


        extracted_file = (
            EXTRACT_DIR
            / Path(
                internal_name
            ).name
        )


        # ----------------------------------------------------
        # SAFE EXTRACTION
        # ----------------------------------------------------

        if extracted_file.exists():

            extracted_file.unlink()


        with archive.open(
            internal_name
        ) as source:

            with extracted_file.open(
                "wb"
            ) as target:

                shutil.copyfileobj(
                    source,
                    target,
                )


    # --------------------------------------------------------
    # EXTRACTION QA
    # --------------------------------------------------------

    if not extracted_file.exists():

        raise RuntimeError(
            "Extraction failed."
        )


    if extracted_file.stat().st_size <= 0:

        raise RuntimeError(
            "Extracted NetCDF has zero bytes."
        )


    print("\nEXTRACTED NETCDF")
    print("-" * 80)

    print(
        extracted_file
    )

    print(
        "SIZE:",
        extracted_file.stat().st_size,
        "bytes",
    )


    # --------------------------------------------------------
    # OPEN NETCDF
    # --------------------------------------------------------

    ds = xr.open_dataset(
        extracted_file
    )


    print("\nDATASET")
    print("-" * 80)

    print(
        ds
    )


    # --------------------------------------------------------
    # VARIABLE DETECTION
    # --------------------------------------------------------

    data_variables = list(
        ds.data_vars
    )


    variable_name = first_existing(
        [
            "utci",
            "UTCI",
            "universal_thermal_climate_index",
        ],
        data_variables,
    )


    if variable_name is None:

        if len(
            data_variables
        ) == 1:

            variable_name = (
                data_variables[
                    0
                ]
            )

        else:

            raise RuntimeError(
                "Could not identify UTCI variable. "
                f"Available variables: {data_variables}"
            )


    da = ds[
        variable_name
    ]


    print("\nUTCI VARIABLE")
    print("-" * 80)

    print(
        "VARIABLE:",
        variable_name,
    )

    print(
        "DIMS:",
        da.dims,
    )

    print(
        "SHAPE:",
        da.shape,
    )

    print(
        "ATTRIBUTES:",
        da.attrs,
    )


    # --------------------------------------------------------
    # COORDINATES
    # --------------------------------------------------------

    coordinates = list(
        ds.coords
    )


    latitude_name = first_existing(
        [
            "latitude",
            "lat",
        ],
        coordinates,
    )


    longitude_name = first_existing(
        [
            "longitude",
            "lon",
        ],
        coordinates,
    )


    time_name = first_existing(
        [
            "valid_time",
            "time",
        ],
        coordinates,
    )


    if latitude_name is None:

        raise RuntimeError(
            "Latitude coordinate not detected."
        )


    if longitude_name is None:

        raise RuntimeError(
            "Longitude coordinate not detected."
        )


    if time_name is None:

        raise RuntimeError(
            "Time coordinate not detected."
        )


    print("\nCOORDINATES")
    print("-" * 80)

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
    # TIME QA
    # --------------------------------------------------------

    times = (
        ds[
            time_name
        ]
        .values
    )


    actual_hours = len(
        times
    )


    unique_hours = len(
        np.unique(
            times
        )
    )


    duplicate_hours = (
        actual_hours
        -
        unique_hours
    )


    print("\nTIME QA")
    print("-" * 80)

    print(
        "TIME STEPS:",
        actual_hours,
    )

    print(
        "UNIQUE TIMES:",
        unique_hours,
    )

    print(
        "DUPLICATES:",
        duplicate_hours,
    )

    print(
        "FIRST:",
        times[
            0
        ],
    )

    print(
        "LAST:",
        times[
            -1
        ],
    )


    if actual_hours != EXPECTED_HOURS:

        raise RuntimeError(
            f"Expected {EXPECTED_HOURS} UTCI hours "
            f"but found {actual_hours}."
        )


    if duplicate_hours != 0:

        raise RuntimeError(
            "Duplicate UTCI timestamps detected."
        )


    # --------------------------------------------------------
    # GRID QA
    # --------------------------------------------------------

    latitudes = np.asarray(
        ds[
            latitude_name
        ]
        .values,
        dtype=float,
    )


    longitudes = np.asarray(
        ds[
            longitude_name
        ]
        .values,
        dtype=float,
    )


    lat_step = coordinate_step(
        latitudes
    )

    lon_step = coordinate_step(
        longitudes
    )


    lat_min = float(
        np.nanmin(
            latitudes
        )
    )

    lat_max = float(
        np.nanmax(
            latitudes
        )
    )

    lon_min = float(
        np.nanmin(
            longitudes
        )
    )

    lon_max = float(
        np.nanmax(
            longitudes
        )
    )


    print("\nSPATIAL QA")
    print("-" * 80)

    print(
        "LATITUDE RANGE:",
        lat_min,
        "to",
        lat_max,
    )

    print(
        "LONGITUDE RANGE:",
        lon_min,
        "to",
        lon_max,
    )

    print(
        "LATITUDE COUNT:",
        len(
            latitudes
        ),
    )

    print(
        "LONGITUDE COUNT:",
        len(
            longitudes
        ),
    )

    print(
        "LATITUDE STEP:",
        lat_step,
    )

    print(
        "LONGITUDE STEP:",
        lon_step,
    )


    if lat_step is not None:

        if not np.isclose(
            lat_step,
            EXPECTED_GRID_STEP,
            atol=1e-6,
        ):

            raise RuntimeError(
                f"Unexpected UTCI latitude step: "
                f"{lat_step}"
            )


    if lon_step is not None:

        if not np.isclose(
            lon_step,
            EXPECTED_GRID_STEP,
            atol=1e-6,
        ):

            raise RuntimeError(
                f"Unexpected UTCI longitude step: "
                f"{lon_step}"
            )


    # --------------------------------------------------------
    # VALUE QA
    # --------------------------------------------------------

    units = (
        da.attrs.get(
            "units",
            ""
        )
        or
        ""
    )


    raw_values = np.asarray(
        da.values,
        dtype=float,
    )


    finite_count = int(
        np.isfinite(
            raw_values
        )
        .sum()
    )


    total_count = int(
        raw_values.size
    )


    missing_count = (
        total_count
        -
        finite_count
    )


    if finite_count == 0:

        raise RuntimeError(
            "UTCI field contains no finite values."
        )


    values_c, conversion = normalize_temperature(
        raw_values,
        units,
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


    print("\nVALUE QA")
    print("-" * 80)

    print(
        "UNITS:",
        units,
    )

    print(
        "TOTAL VALUES:",
        total_count,
    )

    print(
        "FINITE:",
        finite_count,
    )

    print(
        "MISSING:",
        missing_count,
    )

    print(
        "CONVERSION:",
        conversion,
    )

    print(
        "UTCI MIN C:",
        round(
            c_min,
            3,
        ),
    )

    print(
        "UTCI MEAN C:",
        round(
            c_mean,
            3,
        ),
    )

    print(
        "UTCI MAX C:",
        round(
            c_max,
            3,
        ),
    )


    # broad global plausibility bounds

    if c_min < -100:

        raise RuntimeError(
            f"Implausibly low UTCI: {c_min}"
        )


    if c_max > 70:

        raise RuntimeError(
            f"Implausibly high UTCI: {c_max}"
        )


    # --------------------------------------------------------
    # FREEZE SCHEMA
    # --------------------------------------------------------

    schema = {

        "dataset":
            "derived-utci-historical",

        "dataset_version":
            "1_1",

        "product_type":
            "consolidated_dataset",

        "variable_request_name":
            "universal_thermal_climate_index",

        "archive_type":
            "zip",

        "archive_members_expected":
            1,

        "archive_filename_example":
            Path(
                ZIP_FILE
            ).name,

        "internal_netcdf_filename_example":
            Path(
                internal_name
            ).name,

        "netcdf_variable":
            variable_name,

        "latitude_coordinate":
            latitude_name,

        "longitude_coordinate":
            longitude_name,

        "time_coordinate":
            time_name,

        "dimensions":
            {

                key:
                    int(
                        value
                    )

                for key, value
                in ds.sizes.items()

            },

        "units":
            units,

        "temperature_conversion":
            conversion,

        "grid_resolution_degrees":
            EXPECTED_GRID_STEP,

        "smoke_test_date":
            "1991-06-01",

        "smoke_test_hours":
            actual_hours,

        "latitude_range":
            [
                lat_min,
                lat_max,
            ],

        "longitude_range":
            [
                lon_min,
                lon_max,
            ],

        "source_archive":
            str(
                ZIP_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),

        "source_extracted_netcdf":
            str(
                extracted_file.relative_to(
                    PROJECT_ROOT
                )
            ),
    }


    with SCHEMA_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            schema,
            file,
            indent=2,
        )


    # --------------------------------------------------------
    # VALIDATION REPORT
    # --------------------------------------------------------

    report = [

        "=" * 80,

        "ORBIDENSE",

        "PHASE 2 - ERA5-HEAT UTCI SMOKE VALIDATION",

        "=" * 80,

        "",

        f"ARCHIVE: {ZIP_FILE}",

        f"INTERNAL NETCDF: {internal_name}",

        "",

        f"VARIABLE: {variable_name}",

        f"TIME COORDINATE: {time_name}",

        f"LATITUDE COORDINATE: {latitude_name}",

        f"LONGITUDE COORDINATE: {longitude_name}",

        "",

        f"TIME STEPS: {actual_hours}",

        f"DUPLICATE TIMES: {duplicate_hours}",

        "",

        f"LATITUDE STEP: {lat_step}",

        f"LONGITUDE STEP: {lon_step}",

        "",

        f"UNITS: {units}",

        f"CONVERSION: {conversion}",

        "",

        f"UTCI MIN C: {c_min:.3f}",

        f"UTCI MEAN C: {c_mean:.3f}",

        f"UTCI MAX C: {c_max:.3f}",

        "",

        f"MISSING VALUES: {missing_count}",

        "",

        "GLOBAL STATUS: PASS",

    ]


    VALIDATION_FILE.write_text(
        "\n".join(
            report
        ),
        encoding="utf-8",
    )


    ds.close()


    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    print("\nSCHEMA OUTPUT")
    print("-" * 80)

    print(
        SCHEMA_FILE
    )


    print("\nVALIDATION OUTPUT")
    print("-" * 80)

    print(
        VALIDATION_FILE
    )


    print("\n" + "=" * 80)
    print("ERA5-HEAT UTCI SCHEMA VALIDATION: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()