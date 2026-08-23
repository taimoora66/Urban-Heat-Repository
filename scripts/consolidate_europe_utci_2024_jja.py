from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


# =========================================================
# CONFIGURATION
# =========================================================

RAW_DIR = Path(
    r"work\raw\world\era5_heat\europe_2024_jja_points"
)

CELLS_FILE = Path(
    r"work\interim\world\europe_required_era5_cells.parquet"
)

OUTPUT_DIR = Path(
    r"work\processed\europe\climate"
)

OUTPUT_FILE = OUTPUT_DIR / (
    "europe_utci_grid_hourly_2024_jja.parquet"
)

SUMMARY_FILE = OUTPUT_DIR / (
    "europe_utci_grid_summary_2024_jja.parquet"
)

EXPECTED_FILES = 1963
EXPECTED_HOURS = 2208

EXPECTED_ROWS = (
    EXPECTED_FILES
    * EXPECTED_HOURS
)


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "=============================================="
    )
    print(
        "EUROPE UTCI JJA 2024 CONSOLIDATION"
    )
    print(
        "=============================================="
    )

    # -----------------------------------------------------
    # Required cell metadata
    # -----------------------------------------------------

    cells = pd.read_parquet(
        CELLS_FILE
    )

    print(
        "\nREQUIRED CELLS:",
        len(cells)
    )

    if len(cells) != EXPECTED_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_FILES} cells "
            f"but found {len(cells)}."
        )

    cells["cell_id"] = (
        cells["cell_id"]
        .astype(float)
        .astype(int)
    )

    cell_lookup = (
        cells
        .set_index("cell_id")
    )

    # -----------------------------------------------------
    # NetCDF files
    # -----------------------------------------------------

    files = sorted(
        RAW_DIR.glob("*.nc")
    )

    print(
        "FILES FOUND:",
        len(files)
    )

    if len(files) != EXPECTED_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_FILES} files "
            f"but found {len(files)}."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    frames = []

    # -----------------------------------------------------
    # Read each point file
    # -----------------------------------------------------

    for number, file in enumerate(
        files,
        start=1
    ):

        if (
            number == 1
            or number % 100 == 0
            or number == len(files)
        ):

            print(
                f"PROCESSING {number}/{len(files)}"
            )

        # Filename begins:
        # cell_755.0_lat_...
        parts = file.stem.split("_")

        try:

            cell_id = int(
                float(parts[1])
            )

        except Exception as error:

            raise RuntimeError(
                f"Could not parse cell ID "
                f"from {file.name}"
            ) from error

        if cell_id not in cell_lookup.index:

            raise RuntimeError(
                f"Cell ID {cell_id} "
                f"not found in required-cell table."
            )

        lat = float(
            cell_lookup.loc[
                cell_id,
                "lat"
            ]
        )

        lon = float(
            cell_lookup.loc[
                cell_id,
                "lon"
            ]
        )

        ds = xr.open_dataset(
            file
        )

        if "utci" not in ds.data_vars:

            ds.close()

            raise RuntimeError(
                f"'utci' missing in {file.name}"
            )

        utci = ds["utci"]

        # ---------------------------------------------
        # Find time coordinate
        # ---------------------------------------------

        time_name = None

        for candidate in [
            "valid_time",
            "time",
            "date"
        ]:

            if (
                candidate in utci.dims
                or candidate in utci.coords
            ):

                time_name = candidate
                break

        if time_name is None:

            ds.close()

            raise RuntimeError(
                f"Time coordinate missing "
                f"in {file.name}"
            )

        times = pd.to_datetime(
            ds[time_name].values
        )

        values = (
            np.asarray(
                utci.values
            )
            .squeeze()
            .astype("float32")
        )

        if len(times) != EXPECTED_HOURS:

            ds.close()

            raise RuntimeError(
                f"{file.name}: expected "
                f"{EXPECTED_HOURS} hours, "
                f"found {len(times)}."
            )

        # Kelvin -> Celsius
        values_c = (
            values - np.float32(273.15)
        )

        frame = pd.DataFrame(
            {
                "cell_id":
                    np.full(
                        EXPECTED_HOURS,
                        cell_id,
                        dtype="int32"
                    ),

                "lat":
                    np.full(
                        EXPECTED_HOURS,
                        lat,
                        dtype="float32"
                    ),

                "lon":
                    np.full(
                        EXPECTED_HOURS,
                        lon,
                        dtype="float32"
                    ),

                "time":
                    times,

                "utci_c":
                    values_c,
            }
        )

        frames.append(
            frame
        )

        ds.close()

    # -----------------------------------------------------
    # Combine
    # -----------------------------------------------------

    print(
        "\nCOMBINING ALL POINT TABLES..."
    )

    data = pd.concat(
        frames,
        ignore_index=True
    )

    print(
        "ROWS:",
        len(data)
    )

    print(
        "EXPECTED ROWS:",
        EXPECTED_ROWS
    )

    if len(data) != EXPECTED_ROWS:

        raise RuntimeError(
            "Row-count reconciliation failed."
        )

    # -----------------------------------------------------
    # Final QA
    # -----------------------------------------------------

    unique_cells = (
        data["cell_id"]
        .nunique()
    )

    unique_times = (
        data["time"]
        .nunique()
    )

    missing = int(
        data["utci_c"]
        .isna()
        .sum()
    )

    duplicates = int(
        data.duplicated(
            subset=[
                "cell_id",
                "time"
            ]
        ).sum()
    )

    print(
        "\nUNIQUE CELLS:",
        unique_cells
    )

    print(
        "UNIQUE TIMES:",
        unique_times
    )

    print(
        "MISSING UTCI:",
        missing
    )

    print(
        "DUPLICATE CELL-TIMES:",
        duplicates
    )

    print(
        "UTCI MIN:",
        float(
            data["utci_c"].min()
        )
    )

    print(
        "UTCI MAX:",
        float(
            data["utci_c"].max()
        )
    )

    if unique_cells != EXPECTED_FILES:

        raise RuntimeError(
            "Incorrect unique cell count."
        )

    if unique_times != EXPECTED_HOURS:

        raise RuntimeError(
            "Incorrect unique timestamp count."
        )

    if missing != 0:

        raise RuntimeError(
            "Missing UTCI values detected."
        )

    if duplicates != 0:

        raise RuntimeError(
            "Duplicate cell-time rows detected."
        )

    # -----------------------------------------------------
    # Sort
    # -----------------------------------------------------

    data = data.sort_values(
        [
            "cell_id",
            "time"
        ]
    ).reset_index(
        drop=True
    )

    # -----------------------------------------------------
    # Save hourly data
    # -----------------------------------------------------

    print(
        "\nWRITING PARQUET..."
    )

    data.to_parquet(
        OUTPUT_FILE,
        index=False,
        compression="zstd"
    )

    # -----------------------------------------------------
    # Cell-level summary
    # -----------------------------------------------------

    summary = (
        data
        .groupby(
            [
                "cell_id",
                "lat",
                "lon"
            ],
            as_index=False
        )
        .agg(
            utci_mean_c=(
                "utci_c",
                "mean"
            ),

            utci_p95_c=(
                "utci_c",
                lambda x:
                    x.quantile(
                        0.95
                    )
            ),

            utci_max_c=(
                "utci_c",
                "max"
            ),

            hours_ge_32=(
                "utci_c",
                lambda x:
                    int(
                        (x >= 32).sum()
                    )
            ),

            hours_ge_38=(
                "utci_c",
                lambda x:
                    int(
                        (x >= 38).sum()
                    )
            ),
        )
    )

    summary.to_parquet(
        SUMMARY_FILE,
        index=False,
        compression="zstd"
    )

    # -----------------------------------------------------
    # Report
    # -----------------------------------------------------

    print(
        "\nHOURLY OUTPUT:"
    )

    print(
        OUTPUT_FILE
    )

    print(
        "SIZE:",
        round(
            OUTPUT_FILE.stat().st_size
            / (1024 ** 2),
            2
        ),
        "MB"
    )

    print(
        "\nSUMMARY OUTPUT:"
    )

    print(
        SUMMARY_FILE
    )

    print(
        "SIZE:",
        round(
            SUMMARY_FILE.stat().st_size
            / (1024 ** 2),
            2
        ),
        "MB"
    )

    print()
    print(
        "EUROPE UTCI CONSOLIDATION: PASS"
    )


if __name__ == "__main__":
    main()