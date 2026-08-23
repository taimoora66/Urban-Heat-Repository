from pathlib import Path

import xarray as xr


# =========================================================
# SETTINGS
# =========================================================

ZARR_URL = (
    "https://arco.datastores.ecmwf.int/"
    "cadi-arco-geo-004/arco/"
    "derived_utci_historical/all/"
    "geochunked.zarr"
)

CDS_CONFIG = Path.home() / ".cdsapirc"

# Small Milan-area test
TEST_LAT = 45.50
TEST_LON = 9.25

START = "2024-07-01T00:00:00"
END = "2024-07-01T23:00:00"


# =========================================================
# READ CDS API KEY
# =========================================================

def read_cds_key():

    if not CDS_CONFIG.exists():
        raise FileNotFoundError(
            f"CDS configuration file not found: {CDS_CONFIG}"
        )

    key = None

    with CDS_CONFIG.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if line.startswith("key:"):

                key = line.split(
                    ":",
                    1,
                )[1].strip()

                break

    if not key:
        raise RuntimeError(
            "No CDS API key was found in .cdsapirc"
        )

    # Older CDS configurations sometimes use:
    #
    # key: UID:API_KEY
    #
    # The ARCO Bearer token should use only API_KEY.
    if ":" in key:

        key = key.split(
            ":",
            1,
        )[1].strip()

    return key


# =========================================================
# FIND COORDINATE NAME
# =========================================================

def find_coordinate(
    dataset,
    candidates,
    label,
):

    for name in candidates:

        if name in dataset.coords:
            return name

    raise RuntimeError(
        f"{label} coordinate not found. "
        f"Available coordinates: {list(dataset.coords)}"
    )


# =========================================================
# MAIN
# =========================================================

def main():

    # -----------------------------------------------------
    # 1. AUTHENTICATION
    # -----------------------------------------------------

    print("READING CDS AUTHENTICATION...")

    api_key = read_cds_key()

    print("CDS KEY: FOUND")


    # -----------------------------------------------------
    # 2. OPEN OFFICIAL ERA5-HEAT ARCO ZARR STORE
    # -----------------------------------------------------

    print("\nOPENING ERA5-HEAT ZARR STORE...")

    try:

        ds = xr.open_zarr(
            ZARR_URL,
            consolidated=True,
            storage_options={
                "headers": {
                    "Authorization":
                        f"Bearer {api_key}"
                }
            },
        )

    except Exception as error:

        print("\nZARR STORE OPEN: FAILED")
        print(type(error).__name__)
        print(error)

        raise RuntimeError(
            "\nCould not open the authenticated "
            "ERA5-HEAT ARCO Zarr store.\n"
            "If the error is HTTP 403 Forbidden, "
            "the likely issue is the CDS token/"
            "ARCO authorization rather than "
            "xarray or zarr."
        ) from error


    print("ZARR STORE: OPEN")


    # -----------------------------------------------------
    # 3. DATASET STRUCTURE
    # -----------------------------------------------------

    print("\nDATASET")
    print("-------")

    print(ds)

    print("\nDATA VARIABLES")
    print("--------------")

    for name in ds.data_vars:

        variable = ds[name]

        print(
            name,
            "| dims:",
            variable.dims,
            "| shape:",
            variable.shape,
        )


    # -----------------------------------------------------
    # 4. UTCI VARIABLE
    # -----------------------------------------------------

    if "utci" not in ds.data_vars:

        raise RuntimeError(
            "Variable 'utci' was not found. "
            f"Available variables: {list(ds.data_vars)}"
        )

    print("\nUTCI VARIABLE: FOUND")


    # -----------------------------------------------------
    # 5. COORDINATES
    # -----------------------------------------------------

    print("\nCOORDINATES")
    print("-----------")

    for coord in ds.coords:

        print(
            coord,
            "| shape:",
            ds[coord].shape,
            "| attrs:",
            dict(ds[coord].attrs),
        )


    lat_name = find_coordinate(
        ds,
        [
            "latitude",
            "lat",
        ],
        "Latitude",
    )

    lon_name = find_coordinate(
        ds,
        [
            "longitude",
            "lon",
        ],
        "Longitude",
    )

    time_name = find_coordinate(
        ds,
        [
            "time",
            "valid_time",
        ],
        "Time",
    )

    print(
        "\nLATITUDE COORDINATE:",
        lat_name,
    )

    print(
        "LONGITUDE COORDINATE:",
        lon_name,
    )

    print(
        "TIME COORDINATE:",
        time_name,
    )


    # -----------------------------------------------------
    # 6. SELECT ONE MILAN-AREA GRID POINT
    # -----------------------------------------------------

    print(
        "\nSELECTING MILAN TEST POINT..."
    )

    test = ds["utci"].sel(
        {
            lat_name: TEST_LAT,
            lon_name: TEST_LON,
        },
        method="nearest",
    )


    # -----------------------------------------------------
    # 7. SELECT ONE DAY
    # -----------------------------------------------------

    test = test.sel(
        {
            time_name:
                slice(
                    START,
                    END,
                )
        }
    )


    # -----------------------------------------------------
    # 8. FORCE REMOTE DATA READ
    # -----------------------------------------------------

    print(
        "DOWNLOADING TEST VALUES..."
    )

    test = test.load()


    # -----------------------------------------------------
    # 9. VALIDATE TIME STEPS
    # -----------------------------------------------------

    time_steps = int(
        test.sizes[
            time_name
        ]
    )

    print(
        "\nTIME STEPS:",
        time_steps,
    )

    if time_steps != 24:

        raise RuntimeError(
            f"Expected 24 hourly values, "
            f"but received {time_steps}."
        )


    # -----------------------------------------------------
    # 10. REPORT SELECTED COORDINATES
    # -----------------------------------------------------

    selected_lat = float(
        test[
            lat_name
        ].values
    )

    selected_lon = float(
        test[
            lon_name
        ].values
    )

    print(
        "SELECTED LAT:",
        selected_lat,
    )

    print(
        "SELECTED LON:",
        selected_lon,
    )


    # -----------------------------------------------------
    # 11. RAW UTCI VALUES
    # -----------------------------------------------------

    raw_min = float(
        test.min()
    )

    raw_max = float(
        test.max()
    )

    print(
        "\nRAW UTCI MIN:",
        raw_min,
    )

    print(
        "RAW UTCI MAX:",
        raw_max,
    )


    # -----------------------------------------------------
    # 12. CONVERT TO CELSIUS
    # -----------------------------------------------------

    test_c = (
        test - 273.15
    )

    celsius_min = float(
        test_c.min()
    )

    celsius_max = float(
        test_c.max()
    )

    print(
        "\nCELSIUS UTCI MIN:",
        celsius_min,
    )

    print(
        "CELSIUS UTCI MAX:",
        celsius_max,
    )


    # -----------------------------------------------------
    # 13. PLAUSIBILITY CHECK
    # -----------------------------------------------------

    if (
        celsius_min < -80
        or celsius_max > 80
    ):

        raise RuntimeError(
            "Converted UTCI values look implausible."
        )


    # -----------------------------------------------------
    # 14. FIRST VALUES
    # -----------------------------------------------------

    print(
        "\nFIRST 6 CELSIUS VALUES"
    )

    print(
        "----------------------"
    )

    print(
        test_c.values[:6]
    )


    # -----------------------------------------------------
    # 15. VARIABLE ATTRIBUTES
    # -----------------------------------------------------

    print(
        "\nUTCI ATTRIBUTES"
    )

    print(
        "---------------"
    )

    print(
        dict(
            ds["utci"].attrs
        )
    )


    # -----------------------------------------------------
    # FINAL
    # -----------------------------------------------------

    print(
        "\nERA5-HEAT ZARR TEST: PASS"
    )


if __name__ == "__main__":
    main()