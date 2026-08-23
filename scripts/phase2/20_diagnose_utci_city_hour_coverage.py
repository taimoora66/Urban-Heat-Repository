from pathlib import Path
from io import BytesIO
import zipfile

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 20
#
# UTCI CITY-HOUR EFFECTIVE COVERAGE DIAGNOSTICS
#
# PURPOSE
# ------------------------------------------------------------
# For the five pilot dates containing source UTCI NaNs:
#
# 1. Open the actual ERA5-HEAT daily members.
# 2. Determine finite / missing status by cell and hour.
# 3. Map those cells through the frozen Scope V2 weights.
# 4. Calculate effective spatial weight for every affected
#    city-hour.
# 5. Quantify how many city-hours fall below candidate
#    coverage thresholds.
#
# NO IMPUTATION IS PERFORMED.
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


OUTPUT_HOURLY = (
    VALIDATION_DIR
    / "utci_pilot_city_hour_coverage_diagnostics.parquet"
)

OUTPUT_SUMMARY = (
    VALIDATION_DIR
    / "utci_pilot_city_hour_coverage_summary.parquet"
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
                f"Cannot identify UTCI variable: "
                f"{list(ds.data_vars)}"
            )


    latitude = first_existing(
        list(ds.coords),
        [
            "lat",
            "latitude",
        ],
    )


    longitude = first_existing(
        list(ds.coords),
        [
            "lon",
            "longitude",
        ],
    )


    time = first_existing(
        list(ds.coords),
        [
            "time",
            "valid_time",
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
            "Could not resolve UTCI NetCDF schema."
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
        "STEP 20 — UTCI CITY-HOUR COVERAGE"
    )


    qa = pd.read_parquet(
        DAILY_QA_FILE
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


    weights = pd.read_parquet(
        WEIGHTS_FILE
    )


    weights = weights[
        [
            "city_id",
            "cell_lat",
            "cell_lon",
            "weight",
        ]
    ].copy()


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


    # --------------------------------------------------------
    # CITY LOOKUP
    # --------------------------------------------------------

    city_lookup = None


    if CITY_FILE.exists():

        cities = pd.read_parquet(
            CITY_FILE
        )


        if (
            "city_id" in cities.columns
            and
            "city_name" in cities.columns
        ):

            city_lookup = (
                cities[
                    [
                        "city_id",
                        "city_name",
                    ]
                ]
                .copy()
            )


            city_lookup[
                "city_id"
            ] = (
                city_lookup[
                    "city_id"
                ]
                .astype(str)
            )


    hourly_records = []


    # ========================================================
    # LOOP ONLY THE FIVE PROBLEM DAILY FILES
    # ========================================================

    for _, row in failed.iterrows():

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


        archive = archive_path(
            year,
            month,
            region_id,
        )


        banner(
            f"{row['request_id']} | "
            f"{row['file_date']} | "
            f"{region_id}"
        )


        if not archive.exists():

            raise FileNotFoundError(
                archive
            )


        with zipfile.ZipFile(
            archive,
            "r",
        ) as zf:

            matching = [

                name
                for name
                in zf.namelist()

                if Path(
                    name
                ).name
                ==
                Path(
                    member_name
                ).name

            ]


            if not matching:

                raise FileNotFoundError(
                    member_name
                )


            raw = zf.read(
                matching[
                    0
                ]
            )


        with xr.open_dataset(
            BytesIO(
                raw
            ),
            engine="h5netcdf",
        ) as ds:

            ds.load()


            (
                var_name,
                lat_name,
                lon_name,
                time_name,
            ) = identify_schema(
                ds
            )


            da = ds[
                var_name
            ]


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
                ]
            )


            times = pd.to_datetime(
                ds[
                    time_name
                ].values
            )


            # ------------------------------------------------
            # MAP FILE CELLS TO REQUIRED WEIGHT ROWS
            # ------------------------------------------------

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


            region_weights = (
                weights.loc[
                    weights[
                        "cell_lat"
                    ]
                    .round(
                        6
                    )
                    .isin(
                        file_lat_set
                    )
                    &
                    weights[
                        "cell_lon"
                    ]
                    .round(
                        6
                    )
                    .isin(
                        file_lon_set
                    )
                ]
                .copy()
            )


            affected_city_ids = set()


            # ------------------------------------------------
            # FIRST FIND WHICH CITIES EVER TOUCH A CELL THAT
            # IS NON-FINITE ON THIS DAY
            # ------------------------------------------------

            bad_cells = set()


            for cell in (
                region_weights[
                    [
                        "cell_lat",
                        "cell_lon",
                    ]
                ]
                .drop_duplicates()
                .itertuples(
                    index=False
                )
            ):

                lat = float(
                    cell.cell_lat
                )

                lon = float(
                    cell.cell_lon
                )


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
                    da.isel(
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


                if not np.all(
                    np.isfinite(
                        values
                    )
                ):

                    bad_cells.add(
                        (
                            round(
                                lat,
                                6,
                            ),
                            round(
                                lon,
                                6,
                            ),
                        )
                    )


            if not bad_cells:

                continue


            for (
                cell_lat,
                cell_lon
            ) in bad_cells:

                matching_cities = (
                    region_weights.loc[
                        (
                            region_weights[
                                "cell_lat"
                            ]
                            .round(
                                6
                            )
                            ==
                            cell_lat
                        )
                        &
                        (
                            region_weights[
                                "cell_lon"
                            ]
                            .round(
                                6
                            )
                            ==
                            cell_lon
                        ),
                        "city_id",
                    ]
                )


                affected_city_ids.update(
                    matching_cities
                    .astype(str)
                    .tolist()
                )


            print(
                "AFFECTED CITIES ON DATE:",
                len(
                    affected_city_ids
                ),
            )


            # =================================================
            # CITY × HOUR COVERAGE
            # =================================================

            for city_id in sorted(
                affected_city_ids
            ):

                city_weights = (
                    region_weights.loc[
                        region_weights[
                            "city_id"
                        ]
                        ==
                        city_id
                    ]
                    .copy()
                )


                for hour_index, timestamp in enumerate(
                    times
                ):

                    finite_weight = 0.0

                    weighted_sum = 0.0


                    for weight_row in city_weights.itertuples(
                        index=False
                    ):

                        lat = float(
                            weight_row.cell_lat
                        )

                        lon = float(
                            weight_row.cell_lon
                        )

                        weight = float(
                            weight_row.weight
                        )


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


                        value = float(
                            np.asarray(
                                da.isel(
                                    {
                                        time_name:
                                            hour_index,

                                        lat_name:
                                            lat_idx,

                                        lon_name:
                                            lon_idx,
                                    }
                                ).values
                            )
                        )


                        if np.isfinite(
                            value
                        ):

                            finite_weight += (
                                weight
                            )

                            weighted_sum += (
                                weight
                                *
                                value
                            )


                    if finite_weight > 0:

                        renormalized_utci = (
                            weighted_sum
                            /
                            finite_weight
                        )

                    else:

                        renormalized_utci = (
                            np.nan
                        )


                    hourly_records.append(
                        {

                            "city_id":
                                city_id,

                            "timestamp":
                                timestamp,

                            "year":
                                year,

                            "month":
                                month,

                            "region_id":
                                region_id,

                            "finite_weight":
                                finite_weight,

                            "missing_weight":
                                max(
                                    0.0,
                                    1.0
                                    -
                                    finite_weight
                                ),

                            "utci_if_renormalized":
                                renormalized_utci,
                        }
                    )


    # ========================================================
    # OUTPUT
    # ========================================================

    hourly = pd.DataFrame(
        hourly_records
    )


    if hourly.empty:

        raise RuntimeError(
            "No affected city-hours generated."
        )


    if city_lookup is not None:

        hourly = hourly.merge(
            city_lookup,
            how="left",
            on="city_id",
        )


    hourly.to_parquet(
        OUTPUT_HOURLY,
        index=False,
    )


    # --------------------------------------------------------
    # COVERAGE SUMMARY
    # --------------------------------------------------------

    thresholds = [
        1.00,
        0.99,
        0.95,
        0.90,
        0.75,
        0.50,
        0.25,
        0.01,
    ]


    summary_rows = []


    for threshold in thresholds:

        summary_rows.append(
            {

                "minimum_finite_weight":
                    threshold,

                "city_hours_below_threshold":
                    int(
                        (
                            hourly[
                                "finite_weight"
                            ]
                            <
                            threshold
                        )
                        .sum()
                    ),

                "city_hours_at_or_above_threshold":
                    int(
                        (
                            hourly[
                                "finite_weight"
                            ]
                            >=
                            threshold
                        )
                        .sum()
                    ),
            }
        )


    summary = pd.DataFrame(
        summary_rows
    )


    summary.to_parquet(
        OUTPUT_SUMMARY,
        index=False,
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "CITY-HOUR COVERAGE SUMMARY"
    )


    print(
        "AFFECTED CITY-HOUR RECORDS:",
        len(
            hourly
        ),
    )


    print(
        "AFFECTED CITIES:",
        hourly[
            "city_id"
        ]
        .nunique(),
    )


    print(
        "MINIMUM FINITE WEIGHT:",
        hourly[
            "finite_weight"
        ]
        .min(),
    )


    print(
        "\nCOVERAGE THRESHOLDS"
    )

    print("-" * 80)

    print(
        summary.to_string(
            index=False
        )
    )


    print(
        "\nLOWEST-COVERAGE CITY-HOURS"
    )

    print("-" * 80)


    display_columns = [
        "timestamp",
        "city_id",
    ]


    if (
        "city_name"
        in hourly.columns
    ):

        display_columns.append(
            "city_name"
        )


    display_columns.extend(
        [
            "finite_weight",
            "missing_weight",
        ]
    )


    print(
        hourly
        .sort_values(
            "finite_weight"
        )[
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
        "\nOUTPUT HOURLY:"
    )

    print(
        OUTPUT_HOURLY
    )


    print(
        "\nOUTPUT SUMMARY:"
    )

    print(
        OUTPUT_SUMMARY
    )


    banner(
        "STEP 20 — PASS"
    )


if __name__ == "__main__":

    main()