from pathlib import Path
from io import BytesIO
import zipfile
import json

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 19
#
# DIAGNOSE UTCI PILOT SOURCE NaNs
#
# Uses the proven pilot archive naming:
#
# era5_heat_utci_YYYY_MM_RXX.download
#
# .download files are ZIP archives.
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

PILOT_DIR = (
    PHASE2_ROOT
    / "raw"
    / "utci"
    / "pilot"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)


DAILY_QA_FILE = (
    VALIDATION_DIR
    / "utci_pilot_daily_validation.parquet"
)

WEIGHTS_FILE = (
    CONFIG_DIR
    / "phase2_city_era5_weights.parquet"
)

CITY_FILE = (
    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)


OUTPUT_CELL = (
    VALIDATION_DIR
    / "utci_pilot_nan_cell_diagnostics.parquet"
)

OUTPUT_CITY_DAY = (
    VALIDATION_DIR
    / "utci_pilot_nan_city_day_diagnostics.parquet"
)

OUTPUT_SUMMARY = (
    VALIDATION_DIR
    / "utci_pilot_nan_diagnostics_summary.json"
)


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


def archive_path(
    year,
    month,
    region_id,
):

    return (
        PILOT_DIR
        / (
            f"era5_heat_utci_"
            f"{int(year):04d}_"
            f"{int(month):02d}_"
            f"{region_id}.download"
        )
    )


def identify_schema(ds):

    variable = first_existing(
        list(ds.data_vars),
        [
            "utci",
            "UTCI",
            "universal_thermal_climate_index",
        ],
    )


    if variable is None:

        if len(ds.data_vars) == 1:

            variable = list(
                ds.data_vars
            )[0]

        else:

            raise RuntimeError(
                "Cannot identify UTCI variable. "
                f"Variables: {list(ds.data_vars)}"
            )


    latitude = first_existing(
        list(ds.coords),
        [
            "latitude",
            "lat",
        ],
    )


    longitude = first_existing(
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
            latitude,
            longitude,
            time,
        ]
    ):

        raise RuntimeError(
            "Could not identify UTCI NetCDF schema."
        )


    return (
        variable,
        latitude,
        longitude,
        time,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 19 — UTCI PILOT NaN DIAGNOSTICS"
    )


    # --------------------------------------------------------
    # INPUT CHECKS
    # --------------------------------------------------------

    if not DAILY_QA_FILE.exists():

        raise FileNotFoundError(
            DAILY_QA_FILE
        )


    if not WEIGHTS_FILE.exists():

        raise FileNotFoundError(
            WEIGHTS_FILE
        )


    qa = pd.read_parquet(
        DAILY_QA_FILE
    )


    weights = pd.read_parquet(
        WEIGHTS_FILE
    )


    failed = (
        qa.loc[
            qa[
                "overall_pass"
            ]
            == False
        ]
        .copy()
    )


    print(
        "\nFAILED DAILY FILES:",
        len(failed),
    )


    if failed.empty:

        print(
            "\nNothing to diagnose."
        )

        return


    # --------------------------------------------------------
    # NORMALIZE WEIGHTS
    # --------------------------------------------------------

    weights = (
        weights[
            [
                "city_id",
                "cell_lat",
                "cell_lon",
                "weight",
            ]
        ]
        .copy()
    )


    weights[
        "city_id"
    ] = (
        weights[
            "city_id"
        ]
        .astype(str)
    )


    weights[
        "cell_lat"
    ] = pd.to_numeric(
        weights[
            "cell_lat"
        ],
        errors="raise",
    )


    weights[
        "cell_lon"
    ] = pd.to_numeric(
        weights[
            "cell_lon"
        ],
        errors="raise",
    )


    weights[
        "cell_lon"
    ] = (
        weights[
            "cell_lon"
        ]
        .apply(
            normalize_lon
        )
    )


    weights[
        "weight"
    ] = pd.to_numeric(
        weights[
            "weight"
        ],
        errors="raise",
    )


    frozen_cells = (
        weights[
            [
                "cell_lat",
                "cell_lon",
            ]
        ]
        .drop_duplicates()
        .copy()
    )


    cell_records = []


    # ========================================================
    # FAILED DAILY FILE LOOP
    # ========================================================

    for _, row in failed.iterrows():

        request_id = str(
            row[
                "request_id"
            ]
        )

        year = int(
            row[
                "year"
            ]
        )

        month = int(
            row[
                "month"
            ]
        )

        region_id = str(
            row[
                "region_id"
            ]
        )

        member_name = str(
            row[
                "member"
            ]
        )

        file_date = str(
            row[
                "file_date"
            ]
        )


        banner(
            f"{request_id} | "
            f"{file_date} | "
            f"{region_id}"
        )


        archive = archive_path(
            year,
            month,
            region_id,
        )


        print(
            "ARCHIVE:",
            archive.name,
        )


        if not archive.exists():

            raise FileNotFoundError(
                f"Pilot archive does not exist:\n{archive}"
            )


        print(
            "ARCHIVE SIZE:",
            f"{archive.stat().st_size:,}",
            "bytes",
        )


        if not zipfile.is_zipfile(
            archive
        ):

            raise RuntimeError(
                f"Pilot .download file is not a valid ZIP:\n"
                f"{archive}"
            )


        # ----------------------------------------------------
        # FIND MEMBER
        # ----------------------------------------------------

        with zipfile.ZipFile(
            archive,
            "r",
        ) as zf:

            members = zf.namelist()


            matches = [

                item
                for item
                in members

                if Path(
                    item
                ).name
                ==
                Path(
                    member_name
                ).name

            ]


            if not matches:

                raise FileNotFoundError(
                    f"Daily member not found in archive:\n"
                    f"{member_name}\n\n"
                    f"Archive:\n{archive}"
                )


            internal_member = (
                matches[
                    0
                ]
            )


            print(
                "MEMBER:",
                internal_member,
            )


            raw = zf.read(
                internal_member
            )


        # ----------------------------------------------------
        # OPEN DAILY NETCDF
        # ----------------------------------------------------

        with xr.open_dataset(
            BytesIO(raw),
         engine="h5netcdf", 
        ) as ds:

            ds.load()


            (
                variable_name,
                lat_name,
                lon_name,
                time_name,
            ) = identify_schema(
                ds
            )


            da = ds[
                variable_name
            ]


            print(
                "VARIABLE:",
                variable_name,
            )


            print(
                "DIMS:",
                dict(
                    ds.sizes
                ),
            )


            lat_values = np.asarray(
                ds[
                    lat_name
                ].values,
                dtype=float,
            )


            raw_lon_values = np.asarray(
                ds[
                    lon_name
                ].values,
                dtype=float,
            )


            lon_values = np.asarray(
                [
                    normalize_lon(
                        value
                    )
                    for value
                    in raw_lon_values
                ],
                dtype=float,
            )


            times = np.asarray(
                ds[
                    time_name
                ].values
            )


            # ------------------------------------------------
            # DETERMINE REQUIRED FROZEN CELLS IN THIS ARCHIVE
            # ------------------------------------------------

            file_latitudes = {

                round(
                    float(value),
                    6,
                )

                for value
                in lat_values

            }


            file_longitudes = {

                round(
                    float(value),
                    6,
                )

                for value
                in lon_values

            }


            relevant_cells = []


            for _, cell in frozen_cells.iterrows():

                lat = round(
                    float(
                        cell[
                            "cell_lat"
                        ]
                    ),
                    6,
                )


                lon = round(
                    float(
                        cell[
                            "cell_lon"
                        ]
                    ),
                    6,
                )


                if (
                    lat in file_latitudes
                    and
                    lon in file_longitudes
                ):

                    relevant_cells.append(
                        (
                            lat,
                            lon,
                        )
                    )


            print(
                "REQUIRED FROZEN CELLS:",
                len(
                    relevant_cells
                ),
            )


            bad_cell_count = 0


            # ------------------------------------------------
            # INSPECT EACH REQUIRED CELL
            # ------------------------------------------------

            for (
                cell_lat,
                cell_lon
            ) in relevant_cells:


                lat_index = int(
                    np.argmin(
                        np.abs(
                            lat_values
                            -
                            cell_lat
                        )
                    )
                )


                lon_index = int(
                    np.argmin(
                        np.abs(
                            lon_values
                            -
                            cell_lon
                        )
                    )
                )


                source_lat = float(
                    lat_values[
                        lat_index
                    ]
                )


                source_lon = float(
                    raw_lon_values[
                        lon_index
                    ]
                )


                cell_da = da.sel(
                    {
                        lat_name:
                            source_lat,

                        lon_name:
                            source_lon,
                    },
                    method="nearest",
                )


                values = np.asarray(
                    cell_da.values,
                    dtype=float,
                ).reshape(
                    -1
                )


                finite_mask = np.isfinite(
                    values
                )


                finite_hours = int(
                    finite_mask.sum()
                )


                total_hours = int(
                    values.size
                )


                missing_hours = (
                    total_hours
                    -
                    finite_hours
                )


                if missing_hours == 0:

                    continue


                bad_cell_count += 1


                missing_indices = np.where(
                    ~finite_mask
                )[0]


                missing_times = [

                    str(
                        times[
                            index
                        ]
                    )

                    for index
                    in missing_indices

                    if index < len(
                        times
                    )

                ]


                print(
                    "  BAD CELL:",
                    f"{cell_lat:.3f},",
                    f"{cell_lon:.3f}",
                    "| missing hours:",
                    missing_hours,
                )


                cell_records.append(
                    {

                        "request_id":
                            request_id,

                        "year":
                            year,

                        "month":
                            month,

                        "region_id":
                            region_id,

                        "file_date":
                            file_date,

                        "archive":
                            archive.name,

                        "member":
                            Path(
                                member_name
                            ).name,

                        "cell_lat":
                            cell_lat,

                        "cell_lon":
                            cell_lon,

                        "total_hours":
                            total_hours,

                        "finite_hours":
                            finite_hours,

                        "missing_hours":
                            missing_hours,

                        "missing_fraction":
                            (
                                missing_hours
                                /
                                total_hours
                            ),

                        "missing_times":
                            json.dumps(
                                missing_times
                            ),
                    }
                )


            print(
                "BAD REQUIRED CELLS:",
                bad_cell_count,
            )


    # ========================================================
    # CELL-LEVEL OUTPUT
    # ========================================================

    cell_df = pd.DataFrame(
        cell_records
    )


    if cell_df.empty:

        raise RuntimeError(
            "Validator found incomplete finite coverage, "
            "but no NaN required cells were identified."
        )


    cell_df.to_parquet(
        OUTPUT_CELL,
        index=False,
    )


    # ========================================================
    # DETERMINE IMPACT ON CITY WEIGHTS BY DATE
    # ========================================================

    city_day_frames = []


    for (
        file_date,
        bad_day
    ) in cell_df.groupby(
        "file_date"
    ):


        bad_cells = (
            bad_day[
                [
                    "cell_lat",
                    "cell_lon",
                ]
            ]
            .drop_duplicates()
        )


        affected = weights.merge(
            bad_cells,
            how="inner",
            on=[
                "cell_lat",
                "cell_lon",
            ],
        )


        if affected.empty:

            continue


        city_effect = (
            affected
            .groupby(
                "city_id",
                as_index=False,
            )
            .agg(

                affected_weight=(
                    "weight",
                    "sum",
                ),

                affected_cells=(
                    "weight",
                    "size",
                ),
            )
        )


        city_effect[
            "file_date"
        ] = file_date


        city_effect[
            "finite_weight"
        ] = (
            1.0
            -
            city_effect[
                "affected_weight"
            ]
        )


        city_day_frames.append(
            city_effect
        )


    if city_day_frames:

        city_day = pd.concat(
            city_day_frames,
            ignore_index=True,
        )


    else:

        city_day = pd.DataFrame(
            columns=[
                "city_id",
                "affected_weight",
                "affected_cells",
                "file_date",
                "finite_weight",
            ]
        )


    # --------------------------------------------------------
    # OPTIONAL CITY NAMES
    # --------------------------------------------------------

    if (
        CITY_FILE.exists()
        and
        not city_day.empty
    ):

        cities = pd.read_parquet(
            CITY_FILE
        )


        city_id_column = (
            "city_id"
            if "city_id" in cities.columns
            else None
        )


        city_name_column = next(
            (
                column
                for column
                in [
                    "city_name",
                    "name",
                ]
                if column in cities.columns
            ),
            None,
        )


        if (
            city_id_column
            and
            city_name_column
        ):

            city_lookup = (
                cities[
                    [
                        city_id_column,
                        city_name_column,
                    ]
                ]
                .copy()
            )


            city_lookup[
                city_id_column
            ] = (
                city_lookup[
                    city_id_column
                ]
                .astype(str)
            )


            city_lookup = city_lookup.rename(
                columns={
                    city_id_column:
                        "city_id",

                    city_name_column:
                        "city_name",
                }
            )


            city_day = city_day.merge(
                city_lookup,
                how="left",
                on="city_id",
            )


    city_day = city_day.sort_values(
        [
            "affected_weight",
            "file_date",
        ],
        ascending=[
            False,
            True,
        ],
    )


    city_day.to_parquet(
        OUTPUT_CITY_DAY,
        index=False,
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    unique_bad_cells = int(
        cell_df[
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


    affected_city_count = (
        int(
            city_day[
                "city_id"
            ]
            .nunique()
        )
        if not city_day.empty
        else 0
    )


    max_affected_weight = (
        float(
            city_day[
                "affected_weight"
            ]
            .max()
        )
        if not city_day.empty
        else 0.0
    )


    min_finite_weight = (
        float(
            city_day[
                "finite_weight"
            ]
            .min()
        )
        if not city_day.empty
        else 1.0
    )


    max_missing_hours = int(
        cell_df[
            "missing_hours"
        ]
        .max()
    )


    summary = {

        "failed_daily_files":
            int(
                len(
                    failed
                )
            ),

        "unique_bad_required_cells":
            unique_bad_cells,

        "cell_day_records":
            int(
                len(
                    cell_df
                )
            ),

        "maximum_missing_hours_per_cell_day":
            max_missing_hours,

        "affected_city_count":
            affected_city_count,

        "maximum_affected_city_weight":
            max_affected_weight,

        "minimum_finite_city_weight":
            min_finite_weight,
    }


    with OUTPUT_SUMMARY.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "UTCI PILOT NaN DIAGNOSTIC SUMMARY"
    )


    print(
        "FAILED DAILY FILES:",
        len(
            failed
        ),
    )


    print(
        "UNIQUE BAD REQUIRED CELLS:",
        unique_bad_cells,
    )


    print(
        "CELL-DAY RECORDS:",
        len(
            cell_df
        ),
    )


    print(
        "MAX MISSING HOURS / CELL-DAY:",
        max_missing_hours,
    )


    print(
        "AFFECTED CITIES:",
        affected_city_count,
    )


    print(
        "MAX AFFECTED CITY WEIGHT:",
        round(
            max_affected_weight,
            8,
        ),
    )


    print(
        "MIN FINITE CITY WEIGHT:",
        round(
            min_finite_weight,
            8,
        ),
    )


    print(
        "\nBAD REQUIRED CELLS"
    )

    print("-" * 80)


    print(
        cell_df[
            [
                "file_date",
                "region_id",
                "cell_lat",
                "cell_lon",
                "finite_hours",
                "missing_hours",
            ]
        ]
        .to_string(
            index=False
        )
    )


    print(
        "\nMOST AFFECTED CITY-DAYS"
    )

    print("-" * 80)


    if city_day.empty:

        print(
            "No Scope V2 cities intersect the bad cells."
        )

    else:

        display_columns = [
            "file_date",
            "city_id",
        ]


        if (
            "city_name"
            in city_day.columns
        ):

            display_columns.append(
                "city_name"
            )


        display_columns.extend(
            [
                "affected_cells",
                "affected_weight",
                "finite_weight",
            ]
        )


        print(
            city_day[
                display_columns
            ]
            .head(
                40
            )
            .to_string(
                index=False
            )
        )


    print(
        "\nOUTPUT CELL DIAGNOSTICS:"
    )

    print(
        OUTPUT_CELL
    )


    print(
        "\nOUTPUT CITY-DAY DIAGNOSTICS:"
    )

    print(
        OUTPUT_CITY_DAY
    )


    print(
        "\nOUTPUT SUMMARY:"
    )

    print(
        OUTPUT_SUMMARY
    )


    banner(
        "STEP 19 — PASS"
    )


if __name__ == "__main__":

    main()