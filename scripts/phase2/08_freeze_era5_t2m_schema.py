from pathlib import Path
import json

import xarray as xr


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "raw"
    / "t2m"
    / "smoke_test"
    / "era5_t2m_smoke_1991_06_01.nc"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "config"
    / "era5_t2m_schema.json"
)


def first_existing(
    available,
    candidates,
):

    for candidate in candidates:

        if candidate in available:

            return candidate

    return None


def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 08 — FREEZE ERA5 T2M SCHEMA")
    print("=" * 80)


    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            INPUT_FILE
        )


    ds = xr.open_dataset(
        INPUT_FILE
    )


    data_variables = list(
        ds.data_vars
    )


    coordinates = list(
        ds.coords
    )


    variable = first_existing(
        data_variables,
        [
            "t2m",
            "2t",
            "2m_temperature",
        ],
    )


    if variable is None:

        if len(
            data_variables
        ) == 1:

            variable = data_variables[
                0
            ]

        else:

            raise RuntimeError(
                f"Unable to identify T2m variable: "
                f"{data_variables}"
            )


    latitude = first_existing(
        coordinates,
        [
            "latitude",
            "lat",
        ],
    )


    longitude = first_existing(
        coordinates,
        [
            "longitude",
            "lon",
        ],
    )


    time = first_existing(
        coordinates,
        [
            "valid_time",
            "time",
        ],
    )


    if not all(
        [
            variable,
            latitude,
            longitude,
            time,
        ]
    ):

        raise RuntimeError(
            "Could not resolve full ERA5 T2m schema."
        )


    schema = {

        "dataset":
            "reanalysis-era5-single-levels",

        "variable_request_name":
            "2m_temperature",

        "netcdf_variable":
            variable,

        "latitude_coordinate":
            latitude,

        "longitude_coordinate":
            longitude,

        "time_coordinate":
            time,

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
            ds[
                variable
            ]
            .attrs
            .get(
                "units"
            ),

        "grid_resolution_degrees":
            0.25,

        "temperature_conversion":
            "C = K - 273.15",

        "source_smoke_test":
            str(
                INPUT_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),
    }


    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            schema,
            file,
            indent=2,
        )


    ds.close()


    print("\nSCHEMA")
    print("-" * 80)

    print(
        json.dumps(
            schema,
            indent=2,
        )
    )


    print("\nOUTPUT")
    print("-" * 80)

    print(
        OUTPUT_FILE
    )


    print("\n" + "=" * 80)
    print("ERA5 T2M SCHEMA FREEZE: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()