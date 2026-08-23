from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 25
#
# PROCESS ERA5 2M TEMPERATURE PILOT
# REGIONAL GRID -> CITY × HOUR
#
# PILOT YEARS:
#   1991
#   2005
#   2020
#
# Uses exactly the same frozen spatial architecture as
# Step 22 UTCI:
#
# frozen 1,848 ERA5 cells
#       ->
# frozen city-to-cell weights
#       ->
# regional contributions
#       ->
# combined city-hour temperature
#
# T2m pilot validation already showed:
# - 72/72 files PASS
# - all required cells present
# - all required cells finite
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
    / "t2m"
    / "pilot"
)

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "interim"
    / "t2m"
    / "city_hour"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)


WEIGHTS_FILE = (
    CONFIG_DIR
    / "phase2_city_era5_weights.parquet"
)

REGION_FILE = (
    CONFIG_DIR
    / "phase2_required_cells_by_region.parquet"
)

CITY_FILE = (
    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)

SUMMARY_FILE = (
    VALIDATION_DIR
    / "t2m_pilot_city_hour_processing_summary.parquet"
)


# ============================================================
# TEMPORAL SCOPE
# ============================================================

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

EXPECTED_CITIES = 1100

EXPECTED_HOURS = 2208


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

            variable = list(
                ds.data_vars
            )[0]

        else:

            raise RuntimeError(
                "Cannot identify T2m variable. "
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
            "Could not resolve ERA5 T2m NetCDF schema."
        )


    return (
        variable,
        latitude,
        longitude,
        time,
    )


def convert_to_celsius(
    values,
    units,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )


    finite = values[
        np.isfinite(
            values
        )
    ]


    if finite.size == 0:

        return values


    units = str(
        units or ""
    ).strip().lower()


    if (
        units == "k"
        or
        "kelvin" in units
        or
        float(
            np.nanmean(
                finite
            )
        )
        >
        150
    ):

        return (
            values
            -
            273.15
        )


    return values


def t2m_file(
    year,
    month,
    region_id,
):

    return (
        RAW_DIR
        /
        (
            f"era5_t2m_"
            f"{year}_"
            f"{month:02d}_"
            f"{region_id}.nc"
        )
    )


def expected_jja_times(
    year,
):

    return pd.date_range(
        start=f"{year}-06-01 00:00:00",
        end=f"{year}-08-31 23:00:00",
        freq="h",
    )


# ============================================================
# LOAD FROZEN SPATIAL INPUTS
# ============================================================

def load_spatial_inputs():

    if not WEIGHTS_FILE.exists():

        raise FileNotFoundError(
            WEIGHTS_FILE
        )


    if not REGION_FILE.exists():

        raise FileNotFoundError(
            REGION_FILE
        )


    weights = pd.read_parquet(
        WEIGHTS_FILE
    )


    regions = pd.read_parquet(
        REGION_FILE
    )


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


    for column in [
        "cell_lat",
        "cell_lon",
        "weight",
    ]:

        weights[
            column
        ] = pd.to_numeric(
            weights[
                column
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


    regions = (
        regions[
            [
                "cell_lat",
                "cell_lon",
                "region_id",
            ]
        ]
        .copy()
    )


    regions[
        "cell_lat"
    ] = pd.to_numeric(
        regions[
            "cell_lat"
        ],
        errors="raise",
    )


    regions[
        "cell_lon"
    ] = (
        pd.to_numeric(
            regions[
                "cell_lon"
            ],
            errors="raise",
        )
        .apply(
            normalize_lon
        )
    )


    # Stable coordinate keys.

    weights[
        "lat_key"
    ] = (
        weights[
            "cell_lat"
        ]
        .round(
            6
        )
    )


    weights[
        "lon_key"
    ] = (
        weights[
            "cell_lon"
        ]
        .round(
            6
        )
    )


    regions[
        "lat_key"
    ] = (
        regions[
            "cell_lat"
        ]
        .round(
            6
        )
    )


    regions[
        "lon_key"
    ] = (
        regions[
            "cell_lon"
        ]
        .round(
            6
        )
    )


    weights = weights.merge(
        regions[
            [
                "lat_key",
                "lon_key",
                "region_id",
            ]
        ],
        how="left",
        on=[
            "lat_key",
            "lon_key",
        ],
        validate="many_to_one",
    )


    if weights[
        "region_id"
    ].isna().any():

        raise RuntimeError(
            "Some frozen city-cell weights lack "
            "a regional assignment."
        )


    weight_sums = (
        weights
        .groupby(
            "city_id"
        )[
            "weight"
        ]
        .sum()
    )


    if not np.allclose(
        weight_sums.values,
        1.0,
        atol=1e-6,
    ):

        raise RuntimeError(
            "Frozen city weights do not sum to 1."
        )


    city_ids = sorted(
        weights[
            "city_id"
        ]
        .unique()
    )


    if len(
        city_ids
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} cities, "
            f"found {len(city_ids)}."
        )


    return (
        weights,
        city_ids,
    )


# ============================================================
# BUILD REGION WEIGHT MATRICES
# ============================================================

def build_region_structures(
    weights,
):

    structures = {}


    for (
        region_id,
        region_weights
    ) in weights.groupby(
        "region_id",
        sort=True,
    ):


        cells = (
            region_weights[
                [
                    "lat_key",
                    "lon_key",
                ]
            ]
            .drop_duplicates()
            .sort_values(
                [
                    "lat_key",
                    "lon_key",
                ]
            )
            .reset_index(
                drop=True
            )
        )


        cells[
            "cell_index"
        ] = np.arange(
            len(
                cells
            )
        )


        cities = (
            region_weights[
                [
                    "city_id",
                ]
            ]
            .drop_duplicates()
            .sort_values(
                "city_id"
            )
            .reset_index(
                drop=True
            )
        )


        cities[
            "city_index"
        ] = np.arange(
            len(
                cities
            )
        )


        rows = (
            region_weights
            .merge(
                cells,
                on=[
                    "lat_key",
                    "lon_key",
                ],
                how="left",
            )
            .merge(
                cities,
                on="city_id",
                how="left",
            )
        )


        W = np.zeros(
            (
                len(
                    cities
                ),
                len(
                    cells
                ),
            ),
            dtype=np.float64,
        )


        for row in rows.itertuples(
            index=False
        ):

            W[
                int(
                    row.city_index
                ),
                int(
                    row.cell_index
                ),
            ] += float(
                row.weight
            )


        structures[
            str(
                region_id
            )
        ] = {

            "cells":
                cells,

            "cities":
                cities,

            "W":
                W,
        }


    return structures


# ============================================================
# EXTRACT ONE MONTH / REGION
# ============================================================

def process_region_month(
    path,
    structure,
):

    with xr.open_dataset(
        path,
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


        variable = ds[
            variable_name
        ]


        units = variable.attrs.get(
            "units",
            "",
        )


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


        timestamps = pd.to_datetime(
            ds[
                time_name
            ].values
        )


        cells = structure[
            "cells"
        ]


        values = np.full(
            (
                len(
                    timestamps
                ),
                len(
                    cells
                ),
            ),
            np.nan,
            dtype=np.float64,
        )


        for cell in cells.itertuples(
            index=False
        ):

            target_lat = float(
                cell.lat_key
            )

            target_lon = float(
                cell.lon_key
            )


            lat_index = int(
                np.argmin(
                    np.abs(
                        latitudes
                        -
                        target_lat
                    )
                )
            )


            lon_index = int(
                np.argmin(
                    np.abs(
                        longitudes
                        -
                        target_lon
                    )
                )
            )


            if not np.isclose(
                latitudes[
                    lat_index
                ],
                target_lat,
                atol=1e-6,
            ):

                raise RuntimeError(
                    f"Latitude {target_lat} not found "
                    f"in {path.name}"
                )


            if not np.isclose(
                longitudes[
                    lon_index
                ],
                target_lon,
                atol=1e-6,
            ):

                raise RuntimeError(
                    f"Longitude {target_lon} not found "
                    f"in {path.name}"
                )


            cell_values = np.asarray(
                variable.isel(
                    {
                        lat_name:
                            lat_index,

                        lon_name:
                            lon_index,
                    }
                ).values,
                dtype=float,
            ).reshape(
                -1
            )


            values[
                :,
                int(
                    cell.cell_index
                ),
            ] = cell_values


        values = convert_to_celsius(
            values,
            units,
        )


        # Step 24 proved all required T2m values are finite.

        if not np.all(
            np.isfinite(
                values
            )
        ):

            raise RuntimeError(
                f"Unexpected missing required T2m values "
                f"in {path.name}."
            )


        W = structure[
            "W"
        ]


        # City × time.

        weighted_temperature = (
            W
            @
            values.T
        )


        regional_weight = (
            W.sum(
                axis=1
            )
        )


        return {

            "timestamps":
                timestamps,

            "weighted_temperature":
                weighted_temperature,

            "regional_weight":
                regional_weight,
        }


# ============================================================
# PROCESS ONE YEAR
# ============================================================

def process_year(
    year,
    city_ids,
    structures,
):

    banner(
        f"PROCESSING ERA5 T2M YEAR {year}"
    )


    expected_times = expected_jja_times(
        year
    )


    if len(
        expected_times
    ) != EXPECTED_HOURS:

        raise RuntimeError(
            "Unexpected JJA hour count."
        )


    global_city_index = {

        city_id:
            index

        for index, city_id
        in enumerate(
            city_ids
        )
    }


    global_time_index = {

        pd.Timestamp(
            timestamp
        ):
            index

        for index, timestamp
        in enumerate(
            expected_times
        )
    }


    n_cities = len(
        city_ids
    )

    n_hours = len(
        expected_times
    )


    numerator = np.zeros(
        (
            n_cities,
            n_hours,
        ),
        dtype=np.float64,
    )


    total_weight = np.zeros(
        (
            n_cities,
            n_hours,
        ),
        dtype=np.float64,
    )


    processed_files = 0


    for month in MONTHS:

        for region_id in sorted(
            structures
        ):

            path = t2m_file(
                year,
                month,
                region_id,
            )


            if not path.exists():

                raise FileNotFoundError(
                    path
                )


            print(
                f"\n{year}-{month:02d} "
                f"| {region_id} "
                f"| {path.name}"
            )


            structure = (
                structures[
                    region_id
                ]
            )


            result = process_region_month(
                path,
                structure,
            )


            timestamps = result[
                "timestamps"
            ]


            hour_indices = np.asarray(
                [
                    global_time_index[
                        pd.Timestamp(
                            timestamp
                        )
                    ]
                    for timestamp
                    in timestamps
                ],
                dtype=int,
            )


            regional_city_ids = (
                structure[
                    "cities"
                ][
                    "city_id"
                ]
                .astype(str)
                .tolist()
            )


            city_indices = np.asarray(
                [
                    global_city_index[
                        city_id
                    ]
                    for city_id
                    in regional_city_ids
                ],
                dtype=int,
            )


            numerator[
                np.ix_(
                    city_indices,
                    hour_indices,
                )
            ] += result[
                "weighted_temperature"
            ]


            region_weight = (
                result[
                    "regional_weight"
                ][
                    :,
                    None
                ]
            )


            total_weight[
                np.ix_(
                    city_indices,
                    hour_indices,
                )
            ] += np.repeat(
                region_weight,
                len(
                    hour_indices
                ),
                axis=1,
            )


            processed_files += 1


    # ========================================================
    # FINAL SPATIAL QA
    # ========================================================

    if not np.allclose(
        total_weight,
        1.0,
        atol=1e-6,
    ):

        raise RuntimeError(
            "Combined regional T2m weights do not equal 1. "
            f"Range: {total_weight.min()} "
            f"to {total_weight.max()}"
        )


    t2m_c = (
        numerator
        /
        total_weight
    )


    if not np.all(
        np.isfinite(
            t2m_c
        )
    ):

        raise RuntimeError(
            "Unexpected missing final city T2m values."
        )


    # ========================================================
    # BUILD LONG TABLE
    # ========================================================

    output = pd.DataFrame(
        {

            "city_id":
                np.repeat(
                    np.asarray(
                        city_ids,
                        dtype=object,
                    ),
                    n_hours,
                ),

            "time":
                np.tile(
                    expected_times.values,
                    n_cities,
                ),

            "t2m_c":
                t2m_c.reshape(
                    -1
                ),

            "weight_sum":
                total_weight.reshape(
                    -1
                ),
        }
    )


    output[
        "year"
    ] = int(
        year
    )


    dt = pd.DatetimeIndex(
        output[
            "time"
        ]
    )


    output[
        "month"
    ] = dt.month.astype(
        np.int8
    )


    output[
        "day"
    ] = dt.day.astype(
        np.int8
    )


    output[
        "hour"
    ] = dt.hour.astype(
        np.int8
    )


    # ========================================================
    # OPTIONAL CITY IDENTITY
    # ========================================================

    if CITY_FILE.exists():

        cities = pd.read_parquet(
            CITY_FILE
        )


        identity_columns = [
            column
            for column
            in [
                "city_id",
                "city_name",
                "country",
                "un_m49_subregion",
                "scope_latitude",
                "scope_longitude",
            ]
            if column
            in cities.columns
        ]


        if (
            "city_id"
            in identity_columns
        ):

            identity = (
                cities[
                    identity_columns
                ]
                .copy()
            )


            identity[
                "city_id"
            ] = (
                identity[
                    "city_id"
                ]
                .astype(str)
            )


            output = output.merge(
                identity,
                how="left",
                on="city_id",
                validate="many_to_one",
            )


    # ========================================================
    # STRUCTURAL QA
    # ========================================================

    expected_rows = (
        EXPECTED_CITIES
        *
        EXPECTED_HOURS
    )


    if len(
        output
    ) != expected_rows:

        raise RuntimeError(
            f"Expected {expected_rows} rows, "
            f"found {len(output)}."
        )


    duplicate_count = int(
        output
        .duplicated(
            [
                "city_id",
                "time",
            ]
        )
        .sum()
    )


    if duplicate_count != 0:

        raise RuntimeError(
            f"Duplicate city-hours: "
            f"{duplicate_count}"
        )


    city_count = (
        output[
            "city_id"
        ]
        .nunique()
    )


    time_count = (
        output[
            "time"
        ]
        .nunique()
    )


    if city_count != EXPECTED_CITIES:

        raise RuntimeError(
            "Incorrect city count."
        )


    if time_count != EXPECTED_HOURS:

        raise RuntimeError(
            "Incorrect timestamp count."
        )


    # ========================================================
    # PHYSICAL QA
    # ========================================================

    minimum = float(
        output[
            "t2m_c"
        ]
        .min()
    )


    mean = float(
        output[
            "t2m_c"
        ]
        .mean()
    )


    maximum = float(
        output[
            "t2m_c"
        ]
        .max()
    )


    if (
        minimum < -80
        or
        maximum > 65
    ):

        raise RuntimeError(
            "Implausible city-hour T2m values."
        )


    # ========================================================
    # WRITE
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    output_file = (
        OUTPUT_DIR
        /
        f"t2m_city_hour_{year}_jja.parquet"
    )


    output.to_parquet(
        output_file,
        index=False,
    )


    summary = {

        "year":
            year,

        "cities":
            city_count,

        "timestamps":
            time_count,

        "rows":
            len(
                output
            ),

        "processed_files":
            processed_files,

        "missing_t2m":
            int(
                output[
                    "t2m_c"
                ]
                .isna()
                .sum()
            ),

        "min_weight_sum":
            float(
                output[
                    "weight_sum"
                ]
                .min()
            ),

        "max_weight_sum":
            float(
                output[
                    "weight_sum"
                ]
                .max()
            ),

        "t2m_min_c":
            minimum,

        "t2m_mean_c":
            mean,

        "t2m_max_c":
            maximum,

        "duplicate_city_hours":
            duplicate_count,

        "output_file":
            str(
                output_file.relative_to(
                    PROJECT_ROOT
                )
            ),
    }


    banner(
        f"T2M YEAR {year} COMPLETE"
    )


    for key, value in summary.items():

        print(
            f"{key}: {value}"
        )


    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 25 — PROCESS T2M PILOT CITY-HOUR"
    )


    weights, city_ids = (
        load_spatial_inputs()
    )


    structures = (
        build_region_structures(
            weights
        )
    )


    print(
        "\nCITIES:",
        len(
            city_ids
        ),
    )


    print(
        "REGIONS:",
        sorted(
            structures
        ),
    )


    print(
        "\nREGION MATRIX DIMENSIONS"
    )

    print("-" * 80)


    for (
        region_id,
        structure
    ) in structures.items():

        print(
            region_id,
            "| cities:",
            len(
                structure[
                    "cities"
                ]
            ),
            "| cells:",
            len(
                structure[
                    "cells"
                ]
            ),
            "| matrix:",
            structure[
                "W"
            ].shape,
        )


    summaries = []


    for year in PILOT_YEARS:

        summaries.append(
            process_year(
                year,
                city_ids,
                structures,
            )
        )


    summary = pd.DataFrame(
        summaries
    )


    summary.to_parquet(
        SUMMARY_FILE,
        index=False,
    )


    banner(
        "T2M PILOT CITY-HOUR SUMMARY"
    )


    print(
        summary.to_string(
            index=False
        )
    )


    print(
        "\nSUMMARY OUTPUT:"
    )

    print(
        SUMMARY_FILE
    )


    banner(
        "STEP 25 — PASS"
    )


if __name__ == "__main__":

    main()