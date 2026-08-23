from pathlib import Path
from io import BytesIO
import json
import zipfile

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 22
#
# PROCESS ERA5-HEAT UTCI PILOT TO CITY × HOUR
#
# YEARS:
#   1991
#   2005
#   2020
#
# OUTPUT:
#   one Parquet file per year
#
# POLICY:
#   finite spatial weight >= 0.95 -> retain + renormalize
#   finite spatial weight < 0.95  -> UTCI missing
#
# NO temporal interpolation
# NO neighbouring-cell imputation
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

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "interim"
    / "utci"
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

POLICY_FILE = (
    CONFIG_DIR
    / "phase2_utci_missing_data_policy.json"
)

CITY_FILE = (
    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)


SUMMARY_OUTPUT = (
    VALIDATION_DIR
    / "utci_pilot_city_hour_processing_summary.parquet"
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

EXPECTED_HOURS_PER_YEAR = 2208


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


def convert_utci_to_celsius(
    values,
    units,
):

    values = np.asarray(
        values,
        dtype=float,
    )


    unit_text = str(
        units or ""
    ).strip().lower()


    finite_values = values[
        np.isfinite(
            values
        )
    ]


    if finite_values.size == 0:

        return values


    mean_value = float(
        np.nanmean(
            finite_values
        )
    )


    if (
        unit_text in {
            "k",
            "kelvin",
        }
        or
        "kelvin" in unit_text
        or
        mean_value > 150
    ):

        return (
            values
            -
            273.15
        )


    return values


def expected_jja_index(year):

    return pd.date_range(
        start=f"{year}-06-01 00:00:00",
        end=f"{year}-08-31 23:00:00",
        freq="h",
    )


# ============================================================
# LOAD CONFIGURATION
# ============================================================

def load_inputs():

    for path in [
        WEIGHTS_FILE,
        REGION_FILE,
        POLICY_FILE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    weights = pd.read_parquet(
        WEIGHTS_FILE
    )


    regions = pd.read_parquet(
        REGION_FILE
    )


    with POLICY_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        policy = json.load(
            file
        )


    minimum_finite_weight = float(
        policy[
            "city_hour_policy"
        ][
            "minimum_finite_spatial_weight"
        ]
    )


    # --------------------------------------------------------
    # NORMALISE WEIGHTS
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


    # --------------------------------------------------------
    # ROBUST COORDINATE KEYS
    # --------------------------------------------------------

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
            "Some city-to-grid weights have no "
            "regional assignment."
        )


    # --------------------------------------------------------
    # WEIGHT QA
    # --------------------------------------------------------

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
            "Frozen city spatial weights do not sum to 1."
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
        minimum_finite_weight,
    )


# ============================================================
# BUILD REGION MATRICES
# ============================================================

def build_region_structures(
    weights,
):

    structures = {}


    for region_id, region_weights in weights.groupby(
        "region_id",
        sort=True,
    ):

        cell_table = (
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


        cell_table[
            "cell_index"
        ] = np.arange(
            len(
                cell_table
            )
        )


        city_table = (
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


        city_table[
            "city_index"
        ] = np.arange(
            len(
                city_table
            )
        )


        matrix_rows = (
            region_weights
            .merge(
                cell_table,
                on=[
                    "lat_key",
                    "lon_key",
                ],
                how="left",
            )
            .merge(
                city_table,
                on="city_id",
                how="left",
            )
        )


        # city × required-cell weight matrix

        W = np.zeros(
            (
                len(
                    city_table
                ),
                len(
                    cell_table
                ),
            ),
            dtype=np.float64,
        )


        for row in matrix_rows.itertuples(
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
                cell_table,

            "cities":
                city_table,

            "W":
                W,
        }


    return structures


# ============================================================
# PROCESS ONE DAILY MEMBER
# ============================================================

def process_daily_member(
    raw,
    region_structure,
):

    with xr.open_dataset(
        BytesIO(
            raw
        ),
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


        if len(
            timestamps
        ) != 24:

            raise RuntimeError(
                "Daily UTCI member does not contain "
                f"24 hours: {len(timestamps)}"
            )


        cells = region_structure[
            "cells"
        ]


        n_cells = len(
            cells
        )


        # hours × cells

        values = np.full(
            (
                24,
                n_cells,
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
                    "Required UTCI latitude not found: "
                    f"{target_lat}"
                )


            if not np.isclose(
                longitudes[
                    lon_index
                ],
                target_lon,
                atol=1e-6,
            ):

                raise RuntimeError(
                    "Required UTCI longitude not found: "
                    f"{target_lon}"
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


            if len(
                cell_values
            ) != 24:

                raise RuntimeError(
                    "Unexpected UTCI cell time length."
                )


            values[
                :,
                int(
                    cell.cell_index
                ),
            ] = cell_values


        values = convert_utci_to_celsius(
            values,
            units,
        )


        W = region_structure[
            "W"
        ]


        finite = np.isfinite(
            values
        )


        values_filled = np.nan_to_num(
            values,
            nan=0.0,
        )


        # ----------------------------------------------------
        # Matrix operations
        #
        # W:              city × cell
        # values.T:       cell × hour
        #
        # result:         city × hour
        # ----------------------------------------------------

        weighted_numerator = (
            W
            @
            values_filled.T
        )


        finite_weight = (
            W
            @
            finite.astype(
                np.float64
            ).T
        )


        total_region_weight = (
            W.sum(
                axis=1
            )
        )


        return {

            "timestamps":
                timestamps,

            "weighted_numerator":
                weighted_numerator,

            "finite_weight":
                finite_weight,

            "total_region_weight":
                total_region_weight,
        }


# ============================================================
# PROCESS ONE YEAR
# ============================================================

def process_year(
    year,
    weights,
    city_ids,
    region_structures,
    minimum_finite_weight,
):

    banner(
        f"PROCESSING UTCI PILOT YEAR {year}"
    )


    city_index = {

        city_id:
            index

        for index, city_id
        in enumerate(
            city_ids
        )
    }


    expected_times = expected_jja_index(
        year
    )


    time_index = {

        timestamp:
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


    if n_hours != EXPECTED_HOURS_PER_YEAR:

        raise RuntimeError(
            f"Expected {EXPECTED_HOURS_PER_YEAR} JJA hours, "
            f"generated {n_hours}."
        )


    # --------------------------------------------------------
    # GLOBAL CITY × HOUR ACCUMULATORS
    # --------------------------------------------------------

    numerator = np.zeros(
        (
            n_cities,
            n_hours,
        ),
        dtype=np.float64,
    )


    finite_weight = np.zeros(
        (
            n_cities,
            n_hours,
        ),
        dtype=np.float64,
    )


    expected_weight = np.zeros(
        (
            n_cities,
            n_hours,
        ),
        dtype=np.float64,
    )


    processed_members = 0


    # ========================================================
    # MONTH × REGION
    # ========================================================

    for month in MONTHS:

        for region_id in sorted(
            region_structures
        ):

            archive = archive_path(
                year,
                month,
                region_id,
            )


            if not archive.exists():

                raise FileNotFoundError(
                    archive
                )


            if not zipfile.is_zipfile(
                archive
            ):

                raise RuntimeError(
                    f"Not a ZIP archive:\n{archive}"
                )


            structure = (
                region_structures[
                    region_id
                ]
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


            global_city_indices = np.asarray(
                [
                    city_index[
                        city_id
                    ]
                    for city_id
                    in regional_city_ids
                ],
                dtype=int,
            )


            print(
                f"\n{year}-{month:02d} | "
                f"{region_id} | "
                f"{archive.name}"
            )


            with zipfile.ZipFile(
                archive,
                "r",
            ) as zf:

                members = sorted(
                    [
                        name
                        for name
                        in zf.namelist()
                        if name.lower().endswith(
                            ".nc"
                        )
                    ]
                )


                expected_days = (
                    pd.Period(
                        f"{year}-{month:02d}"
                    )
                    .days_in_month
                )


                if len(
                    members
                ) != expected_days:

                    raise RuntimeError(
                        f"{archive.name}: expected "
                        f"{expected_days} NetCDF members, "
                        f"found {len(members)}."
                    )


                for day_index, member in enumerate(
                    members,
                    start=1,
                ):

                    raw = zf.read(
                        member
                    )


                    result = process_daily_member(
                        raw,
                        structure,
                    )


                    timestamps = result[
                        "timestamps"
                    ]


                    hour_indices = []


                    for timestamp in timestamps:

                        timestamp = pd.Timestamp(
                            timestamp
                        )


                        if timestamp not in time_index:

                            raise RuntimeError(
                                "Unexpected UTCI timestamp: "
                                f"{timestamp}"
                            )


                        hour_indices.append(
                            time_index[
                                timestamp
                            ]
                        )


                    hour_indices = np.asarray(
                        hour_indices,
                        dtype=int,
                    )


                    numerator[
                        np.ix_(
                            global_city_indices,
                            hour_indices,
                        )
                    ] += result[
                        "weighted_numerator"
                    ]


                    finite_weight[
                        np.ix_(
                            global_city_indices,
                            hour_indices,
                        )
                    ] += result[
                        "finite_weight"
                    ]


                    regional_total_weight = (
                        result[
                            "total_region_weight"
                        ][
                            :,
                            None
                        ]
                    )


                    expected_weight[
                        np.ix_(
                            global_city_indices,
                            hour_indices,
                        )
                    ] += np.repeat(
                        regional_total_weight,
                        len(
                            hour_indices
                        ),
                        axis=1,
                    )


                    processed_members += 1


                    if (
                        day_index == 1
                        or
                        day_index % 10 == 0
                        or
                        day_index == len(
                            members
                        )
                    ):

                        print(
                            f"  DAY {day_index}/{len(members)} "
                            f"| {Path(member).name}"
                        )


    # ========================================================
    # WEIGHT QA
    # ========================================================

    expected_weight_min = float(
        np.nanmin(
            expected_weight
        )
    )


    expected_weight_max = float(
        np.nanmax(
            expected_weight
        )
    )


    if not np.allclose(
        expected_weight,
        1.0,
        atol=1e-6,
    ):

        raise RuntimeError(
            "Combined regional weights do not equal 1 "
            "for every city-hour. "
            f"Range: {expected_weight_min} "
            f"to {expected_weight_max}"
        )


    # Numerical clean-up.

    finite_weight = np.clip(
        finite_weight,
        0.0,
        1.0,
    )


    # ========================================================
    # APPLY FROZEN COVERAGE POLICY
    # ========================================================

    qa_pass = (
        finite_weight
        >=
        minimum_finite_weight
    )


    utci_c = np.full(
        numerator.shape,
        np.nan,
        dtype=np.float64,
    )


    valid_denominator = (
        qa_pass
        &
        (
            finite_weight
            >
            0
        )
    )


    utci_c[
        valid_denominator
    ] = (
        numerator[
            valid_denominator
        ]
        /
        finite_weight[
            valid_denominator
        ]
    )


    # ========================================================
    # BUILD LONG TABLE
    # ========================================================

    city_array = np.repeat(
        np.asarray(
            city_ids,
            dtype=object,
        ),
        n_hours,
    )


    time_array = np.tile(
        expected_times.values,
        n_cities,
    )


    output = pd.DataFrame(
        {

            "city_id":
                city_array,

            "time":
                time_array,

            "utci_c":
                utci_c.reshape(
                    -1
                ),

            "finite_weight":
                finite_weight.reshape(
                    -1
                ),

            "qa_pass":
                qa_pass.reshape(
                    -1
                ),
        }
    )


    output[
        "year"
    ] = int(
        year
    )


    output[
        "month"
    ] = pd.DatetimeIndex(
        output[
            "time"
        ]
    ).month.astype(
        np.int8
    )


    output[
        "day"
    ] = pd.DatetimeIndex(
        output[
            "time"
        ]
    ).day.astype(
        np.int8
    )


    output[
        "hour"
    ] = pd.DatetimeIndex(
        output[
            "time"
        ]
    ).hour.astype(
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
            ]
            if column in cities.columns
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
    # FINAL YEAR QA
    # ========================================================

    expected_rows = (
        EXPECTED_CITIES
        *
        EXPECTED_HOURS_PER_YEAR
    )


    if len(
        output
    ) != expected_rows:

        raise RuntimeError(
            f"Expected {expected_rows} city-hour rows, "
            f"found {len(output)}."
        )


    duplicate_rows = int(
        output
        .duplicated(
            [
                "city_id",
                "time",
            ]
        )
        .sum()
    )


    if duplicate_rows != 0:

        raise RuntimeError(
            f"Duplicate city-hour records: "
            f"{duplicate_rows}"
        )


    # ========================================================
    # WRITE YEAR
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    output_file = (
        OUTPUT_DIR
        / (
            f"utci_city_hour_"
            f"{year}_jja.parquet"
        )
    )


    output.to_parquet(
        output_file,
        index=False,
    )


    valid_rows = int(
        output[
            "utci_c"
        ]
        .notna()
        .sum()
    )


    missing_rows = (
        len(
            output
        )
        -
        valid_rows
    )


    below_95 = int(
        (
            output[
                "finite_weight"
            ]
            <
            minimum_finite_weight
        )
        .sum()
    )


    minimum_weight = float(
        output[
            "finite_weight"
        ]
        .min()
    )


    summary = {

        "year":
            year,

        "cities":
            EXPECTED_CITIES,

        "expected_hours_per_city":
            EXPECTED_HOURS_PER_YEAR,

        "rows":
            len(
                output
            ),

        "processed_daily_members":
            processed_members,

        "valid_city_hours":
            valid_rows,

        "missing_city_hours":
            missing_rows,

        "city_hours_below_0_95":
            below_95,

        "minimum_finite_weight":
            minimum_weight,

        "utci_min_c":
            float(
                output[
                    "utci_c"
                ]
                .min()
            ),

        "utci_mean_c":
            float(
                output[
                    "utci_c"
                ]
                .mean()
            ),

        "utci_max_c":
            float(
                output[
                    "utci_c"
                ]
                .max()
            ),

        "duplicate_city_hours":
            duplicate_rows,

        "output_file":
            str(
                output_file.relative_to(
                    PROJECT_ROOT
                )
            ),
    }


    banner(
        f"YEAR {year} COMPLETE"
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
        "STEP 22 — PROCESS UTCI PILOT CITY-HOUR"
    )


    (
        weights,
        city_ids,
        minimum_finite_weight,
    ) = load_inputs()


    print(
        "\nCITIES:",
        len(
            city_ids
        ),
    )


    print(
        "MIN FINITE WEIGHT POLICY:",
        minimum_finite_weight,
    )


    region_structures = (
        build_region_structures(
            weights
        )
    )


    print(
        "REGIONS:",
        sorted(
            region_structures
        ),
    )


    print(
        "\nREGION MATRIX DIMENSIONS"
    )

    print("-" * 80)


    for region_id, structure in region_structures.items():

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
                weights,
                city_ids,
                region_structures,
                minimum_finite_weight,
            )
        )


    summary_df = pd.DataFrame(
        summaries
    )


    summary_df.to_parquet(
        SUMMARY_OUTPUT,
        index=False,
    )


    banner(
        "UTCI PILOT CITY-HOUR SUMMARY"
    )


    print(
        summary_df.to_string(
            index=False
        )
    )


    print(
        "\nSUMMARY OUTPUT:"
    )

    print(
        SUMMARY_OUTPUT
    )


    banner(
        "STEP 22 — PASS"
    )


if __name__ == "__main__":

    main()