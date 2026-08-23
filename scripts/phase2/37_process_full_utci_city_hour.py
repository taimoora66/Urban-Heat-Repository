from pathlib import Path
from io import BytesIO
from datetime import datetime, timezone
import json
import time
import zipfile

import numpy as np
import pandas as pd
import xarray as xr


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 37
#
# PROCESS FULL ERA5-HEAT UTCI TO CITY × HOUR
#
# STUDY:
#   1991-2025
#   JJA
#   1,100 cities
#
# INPUT:
#   840 validated UTCI monthly-region archives
#   Step-36 QA determines exact validated archive path.
#
# OUTPUT:
#   one city-hour Parquet file per year
#
# POLICY — FROZEN IN STEP 21:
#   finite spatial weight >= 0.95
#       -> retain hour
#       -> renormalize over finite cells
#
#   finite spatial weight < 0.95
#       -> city-hour UTCI = missing
#
# NO temporal interpolation.
# NO neighbouring-cell imputation.
#
# Resume-safe:
#   already valid yearly outputs are skipped.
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

CONFIG_DIR = (
    PHASE2_ROOT
    / "config"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "interim"
    / "utci"
    / "city_hour"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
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

PROTOCOL_FILE = (
    CONFIG_DIR
    / "phase2_full_study_protocol.json"
)

CITY_FILE = (
    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)

UTCI_QA_FILE = (
    VALIDATION_DIR
    / "utci_full_final_qa.parquet"
)

SUMMARY_OUTPUT = (
    VALIDATION_DIR
    / "utci_full_city_hour_processing_summary.parquet"
)

RUN_LOG = (
    METADATA_DIR
    / "utci_full_city_hour_processing_log.json"
)


# ============================================================
# STUDY CONSTANTS
# ============================================================

YEARS = list(
    range(
        1991,
        2026,
    )
)

MONTHS = [
    6,
    7,
    8,
]

REGIONS = [
    f"R{i:02d}"
    for i in range(
        1,
        9,
    )
]

EXPECTED_CITIES = 1100
EXPECTED_HOURS_PER_YEAR = 2208
EXPECTED_ARCHIVES = 840

COORDINATE_TOLERANCE = 1e-6
WEIGHT_TOLERANCE = 1e-6


# ============================================================
# GENERAL HELPERS
# ============================================================

def banner(text):

    print(
        "\n"
        +
        "=" * 88
    )

    print(text)

    print(
        "=" * 88
    )


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def write_json_atomic(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix
        +
        ".tmp"
    )

    with temporary.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            default=str,
        )

    temporary.replace(
        path
    )


def first_existing(
    available,
    candidates,
):

    for candidate in candidates:

        if candidate in available:

            return candidate

    return None


def normalize_lon(value):

    value = float(
        value
    )

    if value > 180:

        value -= 360

    return value


def coordinate_key(value):

    return round(
        float(
            value
        ),
        6,
    )


# ============================================================
# COLUMN DETECTION
# ============================================================

def detect_coordinate_columns(df):

    latitude = first_existing(
        list(
            df.columns
        ),
        [
            "cell_lat",
            "latitude",
            "lat",
        ],
    )

    longitude = first_existing(
        list(
            df.columns
        ),
        [
            "cell_lon",
            "longitude",
            "lon",
        ],
    )

    if (
        latitude is None
        or
        longitude is None
    ):

        raise RuntimeError(
            "Could not identify ERA5 coordinate columns. "
            f"Available columns: {list(df.columns)}"
        )

    return (
        latitude,
        longitude,
    )


def detect_weight_column(df):

    column = first_existing(
        list(
            df.columns
        ),
        [
            "weight",
            "spatial_weight",
            "area_weight",
        ],
    )

    if column is None:

        raise RuntimeError(
            "Could not identify spatial-weight column. "
            f"Columns: {list(df.columns)}"
        )

    return column


# ============================================================
# UTCI NETCDF SCHEMA
# ============================================================

def identify_schema(ds):

    variable_name = first_existing(
        list(
            ds.data_vars
        ),
        [
            "utci",
            "UTCI",
            "universal_thermal_climate_index",
        ],
    )


    if variable_name is None:

        if len(
            ds.data_vars
        ) == 1:

            variable_name = list(
                ds.data_vars
            )[0]

        else:

            raise RuntimeError(
                "Cannot identify UTCI variable. "
                f"Variables: {list(ds.data_vars)}"
            )


    lat_name = first_existing(
        list(
            ds.coords
        ),
        [
            "lat",
            "latitude",
        ],
    )


    lon_name = first_existing(
        list(
            ds.coords
        ),
        [
            "lon",
            "longitude",
        ],
    )


    time_name = first_existing(
        list(
            ds.coords
        ),
        [
            "time",
            "valid_time",
        ],
    )


    if (
        lat_name is None
        or
        lon_name is None
        or
        time_name is None
    ):

        raise RuntimeError(
            "Cannot identify UTCI coordinates. "
            f"Coordinates: {list(ds.coords)}"
        )


    return (
        variable_name,
        lat_name,
        lon_name,
        time_name,
    )


def convert_utci_to_celsius(
    values,
    units,
):

    values = np.asarray(
        values,
        dtype=np.float64,
    )

    units_text = (
        str(
            units
        )
        .strip()
        .lower()
    )


    if (
        units_text
        in {
            "k",
            "kelvin",
            "degrees_k",
            "degree_k",
        }
    ):

        return (
            values
            -
            273.15
        )


    if any(
        token in units_text
        for token in [
            "celsius",
            "degc",
            "degree_c",
            "degrees_c",
            "°c",
        ]
    ):

        return values


    # Defensive fallback:
    # UTCI in Kelvin would be ~250-330;
    # UTCI in Celsius is normally far below 100.

    finite = values[
        np.isfinite(
            values
        )
    ]

    if (
        finite.size > 0
        and
        np.nanmedian(
            finite
        )
        >
        100
    ):

        return (
            values
            -
            273.15
        )


    return values


# ============================================================
# TEMPORAL HELPERS
# ============================================================

def expected_jja_index(
    year,
):

    return pd.date_range(
        start=pd.Timestamp(
            f"{year}-06-01T00:00:00"
        ),
        end=pd.Timestamp(
            f"{year}-08-31T23:00:00"
        ),
        freq="h",
    )


# ============================================================
# LOAD + VALIDATE INPUTS
# ============================================================

def load_inputs():

    required_files = [

        WEIGHTS_FILE,
        REGION_FILE,
        POLICY_FILE,
        PROTOCOL_FILE,
        CITY_FILE,
        UTCI_QA_FILE,

    ]


    for path in required_files:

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


    cities = pd.read_parquet(
        CITY_FILE
    )


    archive_qa = pd.read_parquet(
        UTCI_QA_FILE
    )


    policy = read_json(
        POLICY_FILE
    )


    protocol = read_json(
        PROTOCOL_FILE
    )


    # --------------------------------------------------------
    # Core QA
    # --------------------------------------------------------

    if len(
        archive_qa
    ) != EXPECTED_ARCHIVES:

        raise RuntimeError(
            f"Expected {EXPECTED_ARCHIVES} UTCI QA rows, "
            f"found {len(archive_qa)}."
        )


    if not archive_qa[
        "valid"
    ].astype(bool).all():

        bad = archive_qa.loc[
            ~archive_qa[
                "valid"
            ].astype(bool)
        ]

        raise RuntimeError(
            "Step-36 UTCI QA contains invalid archives:\n"
            +
            bad.to_string(
                index=False
            )
        )


    # --------------------------------------------------------
    # Policy
    # --------------------------------------------------------

    minimum_finite_weight = float(
        policy[
            "city_hour_policy"
        ][
            "minimum_finite_spatial_weight"
        ]
    )


    if not np.isclose(
        minimum_finite_weight,
        0.95,
        atol=1e-12,
    ):

        raise RuntimeError(
            "Frozen UTCI finite-weight threshold "
            f"is {minimum_finite_weight}, expected 0.95."
        )


    # --------------------------------------------------------
    # Standardize city IDs
    # --------------------------------------------------------

    if "city_id" not in weights.columns:

        raise RuntimeError(
            "Weights file missing city_id."
        )


    if "city_id" not in cities.columns:

        raise RuntimeError(
            "City file missing city_id."
        )


    weights[
        "city_id"
    ] = (
        weights[
            "city_id"
        ]
        .astype(str)
    )


    cities[
        "city_id"
    ] = (
        cities[
            "city_id"
        ]
        .astype(str)
    )


    city_ids = (
        weights[
            "city_id"
        ]
        .drop_duplicates()
        .sort_values()
        .tolist()
    )


    if len(
        city_ids
    ) != EXPECTED_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} cities in weights, "
            f"found {len(city_ids)}."
        )


    # --------------------------------------------------------
    # Standardize coordinate keys
    # --------------------------------------------------------

    weight_lat_col, weight_lon_col = (
        detect_coordinate_columns(
            weights
        )
    )


    region_lat_col, region_lon_col = (
        detect_coordinate_columns(
            regions
        )
    )


    weight_col = detect_weight_column(
        weights
    )


    weights = weights.copy()

    regions = regions.copy()


    weights[
        "lat_key"
    ] = (
        weights[
            weight_lat_col
        ]
        .map(
            coordinate_key
        )
    )


    weights[
        "lon_key"
    ] = (
        weights[
            weight_lon_col
        ]
        .map(
            lambda x:
                coordinate_key(
                    normalize_lon(
                        x
                    )
                )
        )
    )


    regions[
        "lat_key"
    ] = (
        regions[
            region_lat_col
        ]
        .map(
            coordinate_key
        )
    )


    regions[
        "lon_key"
    ] = (
        regions[
            region_lon_col
        ]
        .map(
            lambda x:
                coordinate_key(
                    normalize_lon(
                        x
                    )
                )
        )
    )


    if "region_id" not in regions.columns:

        raise RuntimeError(
            "Region-cell file missing region_id."
        )


    regions[
        "region_id"
    ] = (
        regions[
            "region_id"
        ]
        .astype(str)
    )


    # --------------------------------------------------------
    # Ensure every weight has region assignment
    # --------------------------------------------------------

    if "region_id" not in weights.columns:

        region_lookup = (
            regions[
                [
                    "lat_key",
                    "lon_key",
                    "region_id",
                ]
            ]
            .drop_duplicates()
        )


        weights = weights.merge(
            region_lookup,
            on=[
                "lat_key",
                "lon_key",
            ],
            how="left",
            validate="many_to_one",
        )


    else:

        weights[
            "region_id"
        ] = (
            weights[
                "region_id"
            ]
            .astype(str)
        )


    if weights[
        "region_id"
    ].isna().any():

        bad = weights.loc[
            weights[
                "region_id"
            ].isna()
        ]

        raise RuntimeError(
            "Some weighted ERA5 cells have no "
            "acquisition-region assignment:\n"
            +
            bad.head(
                20
            ).to_string(
                index=False
            )
        )


    # --------------------------------------------------------
    # Standardize weight name
    # --------------------------------------------------------

    weights[
        "weight"
    ] = weights[
        weight_col
    ].astype(
        np.float64
    )


    # --------------------------------------------------------
    # Frozen global weight QA
    # --------------------------------------------------------

    sums = (
        weights
        .groupby(
            "city_id",
            as_index=False,
        )[
            "weight"
        ]
        .sum()
    )


    minimum_sum = float(
        sums[
            "weight"
        ].min()
    )

    maximum_sum = float(
        sums[
            "weight"
        ].max()
    )


    if not np.allclose(
        sums[
            "weight"
        ].to_numpy(),
        1.0,
        atol=WEIGHT_TOLERANCE,
    ):

        raise RuntimeError(
            "Frozen city ERA5 weights do not sum to 1. "
            f"Range: {minimum_sum} to {maximum_sum}"
        )


    # --------------------------------------------------------
    # Archive path normalization
    # --------------------------------------------------------

    archive_qa = archive_qa.copy()


    archive_qa[
        "region_id"
    ] = (
        archive_qa[
            "region_id"
        ]
        .astype(str)
    )


    archive_qa[
        "year"
    ] = (
        archive_qa[
            "year"
        ]
        .astype(int)
    )


    archive_qa[
        "month"
    ] = (
        archive_qa[
            "month"
        ]
        .astype(int)
    )


    # --------------------------------------------------------
    # Identity columns
    # --------------------------------------------------------

    identity_columns = [

        column
        for column in [

            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",

        ]
        if column in cities.columns

    ]


    identity = (
        cities[
            identity_columns
        ]
        .drop_duplicates(
            subset=[
                "city_id"
            ]
        )
        .copy()
    )


    # --------------------------------------------------------
    # Protocol sanity
    # --------------------------------------------------------

    protocol_text = json.dumps(
        protocol
    )

    if (
        "1991"
        not in protocol_text
        or
        "2025"
        not in protocol_text
    ):

        raise RuntimeError(
            "Full-study protocol does not appear "
            "to contain 1991-2025."
        )


    return {

        "weights":
            weights,

        "regions":
            regions,

        "cities":
            cities,

        "identity":
            identity,

        "city_ids":
            city_ids,

        "archive_qa":
            archive_qa,

        "minimum_finite_weight":
            minimum_finite_weight,

        "weight_sum_min":
            minimum_sum,

        "weight_sum_max":
            maximum_sum,

    }


# ============================================================
# BUILD REGION-SPECIFIC MATRICES
# ============================================================

def build_region_structures(
    weights,
):

    structures = {}


    for region_id in REGIONS:

        region_weights = (
            weights.loc[
                weights[
                    "region_id"
                ].astype(str)
                ==
                region_id
            ]
            .copy()
        )


        if region_weights.empty:

            raise RuntimeError(
                f"No spatial weights found for {region_id}."
            )


        # ----------------------------------------------------
        # Region cells
        # ----------------------------------------------------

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
            ),
            dtype=int,
        )


        # ----------------------------------------------------
        # Region cities
        # ----------------------------------------------------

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
            ),
            dtype=int,
        )


        # ----------------------------------------------------
        # Join matrix indices
        # ----------------------------------------------------

        matrix_rows = (
            region_weights
            .merge(
                cell_table,
                on=[
                    "lat_key",
                    "lon_key",
                ],
                how="left",
                validate="many_to_one",
            )
            .merge(
                city_table,
                on="city_id",
                how="left",
                validate="many_to_one",
            )
        )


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


        total_region_weight = (
            W.sum(
                axis=1
            )
        )


        structures[
            region_id
        ] = {

            "cells":
                cell_table,

            "cities":
                city_table,

            "W":
                W,

            "total_region_weight":
                total_region_weight,

        }


    return structures


# ============================================================
# RESOLVE VALIDATED ARCHIVE
# ============================================================

def resolve_archive(
    archive_qa,
    year,
    month,
    region_id,
):

    match = archive_qa.loc[

        (
            archive_qa[
                "year"
            ]
            ==
            int(
                year
            )
        )
        &
        (
            archive_qa[
                "month"
            ]
            ==
            int(
                month
            )
        )
        &
        (
            archive_qa[
                "region_id"
            ]
            ==
            str(
                region_id
            )
        )

    ]


    if len(
        match
    ) != 1:

        raise RuntimeError(
            "Expected exactly one validated UTCI archive "
            f"for {year}-{month:02d} {region_id}, "
            f"found {len(match)}."
        )


    row = match.iloc[
        0
    ]


    if not bool(
        row[
            "valid"
        ]
    ):

        raise RuntimeError(
            f"Archive QA not valid: "
            f"{year}-{month:02d} {region_id}"
        )


    archive = Path(
        str(
            row[
                "path"
            ]
        )
    )


    if not archive.is_absolute():

        archive = (
            PROJECT_ROOT
            /
            archive
        )


    if not archive.exists():

        raise FileNotFoundError(
            archive
        )


    if not zipfile.is_zipfile(
        archive
    ):

        raise RuntimeError(
            f"Not a valid ZIP archive:\n{archive}"
        )


    return archive


# ============================================================
# PROCESS ONE DAILY NETCDF MEMBER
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
            ""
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


        if pd.Index(
            timestamps
        ).duplicated().any():

            raise RuntimeError(
                "Duplicate UTCI timestamps in daily member."
            )


        latitudes = np.asarray(
            ds[
                lat_name
            ].values,
            dtype=np.float64,
        )


        longitudes_raw = np.asarray(
            ds[
                lon_name
            ].values,
            dtype=np.float64,
        )


        longitudes = np.asarray(
            [
                normalize_lon(
                    value
                )
                for value
                in longitudes_raw
            ],
            dtype=np.float64,
        )


        cells = region_structure[
            "cells"
        ]


        lat_indices = []

        lon_indices = []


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
                atol=COORDINATE_TOLERANCE,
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
                atol=COORDINATE_TOLERANCE,
            ):

                raise RuntimeError(
                    "Required UTCI longitude not found: "
                    f"{target_lon}"
                )


            lat_indices.append(
                lat_index
            )

            lon_indices.append(
                lon_index
            )


        lat_indexer = xr.DataArray(
            np.asarray(
                lat_indices,
                dtype=int,
            ),
            dims="point",
        )


        lon_indexer = xr.DataArray(
            np.asarray(
                lon_indices,
                dtype=int,
            ),
            dims="point",
        )


        selected = variable.isel(
            {
                lat_name:
                    lat_indexer,

                lon_name:
                    lon_indexer,
            }
        )


        # Ensure orientation is:
        # time × point

        selected = selected.transpose(
            time_name,
            "point",
        )


        values = np.asarray(
            selected.values,
            dtype=np.float64,
        )


        expected_shape = (
            24,
            len(
                cells
            ),
        )


        if values.shape != expected_shape:

            raise RuntimeError(
                "Unexpected UTCI extracted-cell shape. "
                f"{values.shape} != {expected_shape}"
            )


        values = convert_utci_to_celsius(
            values,
            units,
        )


        # ----------------------------------------------------
        # Spatial weighting
        # ----------------------------------------------------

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


        # values:
        #     hour × cell
        #
        # W:
        #     city × cell
        #
        # output:
        #     city × hour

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
            region_structure[
                "total_region_weight"
            ]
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
# VALIDATE EXISTING YEAR OUTPUT
# ============================================================

def validate_year_output(
    output_file,
    year,
    minimum_finite_weight,
):

    if not output_file.exists():

        return (
            False,
            "missing",
            None,
        )


    try:

        df = pd.read_parquet(
            output_file
        )


        expected_rows = (
            EXPECTED_CITIES
            *
            EXPECTED_HOURS_PER_YEAR
        )


        if len(
            df
        ) != expected_rows:

            return (
                False,
                (
                    f"rows={len(df)} "
                    f"expected={expected_rows}"
                ),
                None,
            )


        required_columns = {

            "city_id",
            "time",
            "utci_c",
            "finite_weight",
            "qa_pass",

        }


        missing = (
            required_columns
            -
            set(
                df.columns
            )
        )


        if missing:

            return (
                False,
                f"missing columns={sorted(missing)}",
                None,
            )


        df[
            "city_id"
        ] = (
            df[
                "city_id"
            ]
            .astype(str)
        )


        if (
            df[
                "city_id"
            ].nunique()
            !=
            EXPECTED_CITIES
        ):

            return (
                False,
                "city count mismatch",
                None,
            )


        times = pd.to_datetime(
            df[
                "time"
            ]
        )


        if (
            times.nunique()
            !=
            EXPECTED_HOURS_PER_YEAR
        ):

            return (
                False,
                "hour count mismatch",
                None,
            )


        expected_times = (
            expected_jja_index(
                year
            )
        )


        if (
            times.min()
            !=
            expected_times.min()
            or
            times.max()
            !=
            expected_times.max()
        ):

            return (
                False,
                "time range mismatch",
                None,
            )


        duplicates = int(
            df
            .duplicated(
                [
                    "city_id",
                    "time",
                ]
            )
            .sum()
        )


        if duplicates != 0:

            return (
                False,
                f"duplicates={duplicates}",
                None,
            )


        finite_weight = (
            df[
                "finite_weight"
            ]
            .astype(float)
        )


        qa_expected = (
            finite_weight
            >=
            minimum_finite_weight
        )


        qa_recorded = (
            df[
                "qa_pass"
            ]
            .astype(bool)
        )


        if not np.array_equal(
            qa_expected.to_numpy(),
            qa_recorded.to_numpy(),
        ):

            return (
                False,
                "qa_pass inconsistent with frozen policy",
                None,
            )


        invalid_nonmissing = (
            (~qa_recorded)
            &
            df[
                "utci_c"
            ].notna()
        )


        if invalid_nonmissing.any():

            return (
                False,
                "rejected city-hours contain UTCI values",
                None,
            )


        valid_rows = int(
            df[
                "utci_c"
            ]
            .notna()
            .sum()
        )


        missing_rows = (
            len(
                df
            )
            -
            valid_rows
        )


        stats = {

            "year":
                year,

            "cities":
                EXPECTED_CITIES,

            "expected_hours":
                EXPECTED_HOURS_PER_YEAR,

            "rows":
                int(
                    len(
                        df
                    )
                ),

            "valid_rows":
                valid_rows,

            "missing_rows":
                missing_rows,

            "city_hours_below_0_95":
                int(
                    (
                        finite_weight
                        <
                        minimum_finite_weight
                    )
                    .sum()
                ),

            "minimum_finite_weight":
                float(
                    finite_weight.min()
                ),

            "utci_min_c":
                float(
                    df[
                        "utci_c"
                    ].min()
                ),

            "utci_mean_c":
                float(
                    df[
                        "utci_c"
                    ].mean()
                ),

            "utci_max_c":
                float(
                    df[
                        "utci_c"
                    ].max()
                ),

            "duplicate_city_hours":
                duplicates,

            "output_file":
                str(
                    output_file.relative_to(
                        PROJECT_ROOT
                    )
                ),

        }


        return (
            True,
            "PASS",
            stats,
        )


    except Exception as error:

        return (
            False,
            repr(
                error
            ),
            None,
        )


# ============================================================
# PROCESS ONE COMPLETE YEAR
# ============================================================

def process_year(
    year,
    archive_qa,
    city_ids,
    identity,
    region_structures,
    minimum_finite_weight,
):

    output_file = (
        OUTPUT_DIR
        /
        (
            f"utci_city_hour_"
            f"{year}_jja.parquet"
        )
    )


    # ========================================================
    # RESUME CHECK
    # ========================================================

    existing_valid, existing_reason, existing_stats = (
        validate_year_output(
            output_file,
            year,
            minimum_finite_weight,
        )
    )


    if existing_valid:

        banner(
            f"UTCI {year} — VALID EXISTING OUTPUT"
        )

        print(
            "SKIPPING:",
            output_file
        )

        existing_stats[
            "status"
        ] = "SKIPPED_EXISTING"

        return existing_stats


    if output_file.exists():

        print(
            f"\n{year}: deleting invalid existing output."
        )

        print(
            "REASON:",
            existing_reason,
        )

        output_file.unlink()


    banner(
        f"PROCESSING UTCI FULL YEAR {year}"
    )


    year_start = time.perf_counter()


    city_index = {

        city_id:
            index

        for index, city_id
        in enumerate(
            city_ids
        )

    }


    expected_times = (
        expected_jja_index(
            year
        )
    )


    if len(
        expected_times
    ) != EXPECTED_HOURS_PER_YEAR:

        raise RuntimeError(
            f"{year}: expected "
            f"{EXPECTED_HOURS_PER_YEAR} JJA hours, "
            f"found {len(expected_times)}."
        )


    time_index = {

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
    processed_archives = 0


    # ========================================================
    # MONTH × REGION
    # ========================================================

    for month in MONTHS:

        for region_id in REGIONS:

            archive = resolve_archive(

                archive_qa,
                year,
                month,
                region_id,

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
                f"\n{year}-{month:02d} "
                f"| {region_id} "
                f"| {archive.name}"
            )


            with zipfile.ZipFile(
                archive,
                "r",
            ) as zf:

                bad_member = (
                    zf.testzip()
                )


                if bad_member is not None:

                    raise RuntimeError(
                        f"Corrupt ZIP member: "
                        f"{bad_member}"
                    )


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
                        f"{archive.name}: "
                        f"NetCDF members "
                        f"{len(members)} != {expected_days}"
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


                    timestamps = [

                        pd.Timestamp(
                            value
                        )

                        for value
                        in result[
                            "timestamps"
                        ]

                    ]


                    hour_indices = []


                    for timestamp in timestamps:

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


                    # ------------------------------------------------
                    # Accumulate weighted numerator
                    # ------------------------------------------------

                    numerator[
                        np.ix_(
                            global_city_indices,
                            hour_indices,
                        )
                    ] += result[
                        "weighted_numerator"
                    ]


                    # ------------------------------------------------
                    # Accumulate finite spatial weight
                    # ------------------------------------------------

                    finite_weight[
                        np.ix_(
                            global_city_indices,
                            hour_indices,
                        )
                    ] += result[
                        "finite_weight"
                    ]


                    # ------------------------------------------------
                    # Expected region contribution
                    # ------------------------------------------------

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
                        day_index == len(
                            members
                        )
                    ):

                        print(
                            f"  day "
                            f"{day_index:02d}/"
                            f"{len(members):02d} "
                            f"| {member}"
                        )


            processed_archives += 1


    # ========================================================
    # STRUCTURAL QA
    # ========================================================

    expected_archive_count = (
        len(
            MONTHS
        )
        *
        len(
            REGIONS
        )
    )


    if processed_archives != expected_archive_count:

        raise RuntimeError(
            f"{year}: processed archives "
            f"{processed_archives} != "
            f"{expected_archive_count}"
        )


    # 92 JJA days × 8 regions

    expected_members = (
        92
        *
        len(
            REGIONS
        )
    )


    if processed_members != expected_members:

        raise RuntimeError(
            f"{year}: processed daily members "
            f"{processed_members} != "
            f"{expected_members}"
        )


    # ========================================================
    # EXPECTED WEIGHT QA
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
        atol=WEIGHT_TOLERANCE,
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
    # APPLY FROZEN MISSING-DATA POLICY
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
    # BUILD LONG CITY-HOUR TABLE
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


    # Reduce storage while retaining sufficient precision.

    output[
        "utci_c"
    ] = output[
        "utci_c"
    ].astype(
        np.float32
    )


    output[
        "finite_weight"
    ] = output[
        "finite_weight"
    ].astype(
        np.float32
    )


    # ========================================================
    # ADD CITY IDENTITY
    # ========================================================

    output[
        "city_id"
    ] = (
        output[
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
            f"{year}: expected "
            f"{expected_rows:,} city-hour rows, "
            f"found {len(output):,}."
        )


    if (
        output[
            "city_id"
        ].nunique()
        !=
        EXPECTED_CITIES
    ):

        raise RuntimeError(
            f"{year}: city count mismatch."
        )


    if (
        pd.to_datetime(
            output[
                "time"
            ]
        ).nunique()
        !=
        EXPECTED_HOURS_PER_YEAR
    ):

        raise RuntimeError(
            f"{year}: JJA hour count mismatch."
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
            f"{year}: duplicate city-hour "
            f"records = {duplicate_rows}"
        )


    # UTCI must be missing exactly where QA rejects.

    rejected_with_value = (
        (~output["qa_pass"])
        &
        output["utci_c"].notna()
    )


    if rejected_with_value.any():

        raise RuntimeError(
            f"{year}: rejected city-hours "
            "contain UTCI values."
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


    below_threshold = int(
        (
            output[
                "finite_weight"
            ]
            <
            minimum_finite_weight
        )
        .sum()
    )


    if missing_rows != below_threshold:

        raise RuntimeError(
            f"{year}: missing UTCI rows "
            f"{missing_rows} != "
            f"coverage-policy failures "
            f"{below_threshold}."
        )


    # ========================================================
    # WRITE TEMPORARY THEN PROMOTE
    # ========================================================

    temporary_file = (
        OUTPUT_DIR
        /
        (
            f"utci_city_hour_"
            f"{year}_jja.part.parquet"
        )
    )


    if temporary_file.exists():

        temporary_file.unlink()


    output.to_parquet(
        temporary_file,
        index=False,
    )


    # Read back the written file before promotion.

    written = pd.read_parquet(
        temporary_file
    )


    if len(
        written
    ) != expected_rows:

        raise RuntimeError(
            f"{year}: temporary Parquet "
            "failed row-count QA."
        )


    temporary_file.replace(
        output_file
    )


    elapsed = (
        time.perf_counter()
        -
        year_start
    )


    summary = {

        "year":
            year,

        "status":
            "PROCESSED",

        "cities":
            EXPECTED_CITIES,

        "expected_hours":
            EXPECTED_HOURS_PER_YEAR,

        "rows":
            int(
                len(
                    output
                )
            ),

        "valid_rows":
            valid_rows,

        "missing_rows":
            missing_rows,

        "city_hours_below_0_95":
            below_threshold,

        "minimum_finite_weight":
            float(
                output[
                    "finite_weight"
                ].min()
            ),

        "utci_min_c":
            float(
                output[
                    "utci_c"
                ].min()
            ),

        "utci_mean_c":
            float(
                output[
                    "utci_c"
                ].mean()
            ),

        "utci_max_c":
            float(
                output[
                    "utci_c"
                ].max()
            ),

        "duplicate_city_hours":
            duplicate_rows,

        "processed_archives":
            processed_archives,

        "processed_daily_members":
            processed_members,

        "expected_weight_min":
            expected_weight_min,

        "expected_weight_max":
            expected_weight_max,

        "elapsed_seconds":
            float(
                elapsed
            ),

        "output_mb":
            float(
                output_file.stat().st_size
                /
                1024**2
            ),

        "output_file":
            str(
                output_file.relative_to(
                    PROJECT_ROOT
                )
            ),

    }


    print(
        "\n"
        +
        "-" * 88
    )

    print(
        f"{year} COMPLETE"
    )

    print(
        "ROWS:",
        f"{len(output):,}"
    )

    print(
        "VALID:",
        f"{valid_rows:,}"
    )

    print(
        "MISSING:",
        f"{missing_rows:,}"
    )

    print(
        "BELOW 0.95:",
        f"{below_threshold:,}"
    )

    print(
        "UTCI RANGE:",
        round(
            summary[
                "utci_min_c"
            ],
            3,
        ),
        "to",
        round(
            summary[
                "utci_max_c"
            ],
            3,
        ),
        "°C",
    )

    print(
        "SECONDS:",
        round(
            elapsed,
            2,
        ),
    )

    print(
        "OUTPUT MB:",
        round(
            summary[
                "output_mb"
            ],
            2,
        ),
    )


    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 37 — PROCESS FULL UTCI CITY-HOUR 1991-2025"
    )


    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    inputs = load_inputs()


    weights = inputs[
        "weights"
    ]

    city_ids = inputs[
        "city_ids"
    ]

    identity = inputs[
        "identity"
    ]

    archive_qa = inputs[
        "archive_qa"
    ]

    minimum_finite_weight = inputs[
        "minimum_finite_weight"
    ]


    print(
        "\nYEARS:",
        f"{YEARS[0]}-{YEARS[-1]}"
    )

    print(
        "NUMBER OF YEARS:",
        len(
            YEARS
        )
    )

    print(
        "CITIES:",
        len(
            city_ids
        )
    )

    print(
        "VALID UTCI ARCHIVES:",
        len(
            archive_qa
        )
    )

    print(
        "MIN FINITE WEIGHT POLICY:",
        minimum_finite_weight
    )

    print(
        "GLOBAL CITY WEIGHT RANGE:",
        inputs[
            "weight_sum_min"
        ],
        "to",
        inputs[
            "weight_sum_max"
        ],
    )


    # ========================================================
    # BUILD REGION MATRICES ONCE
    # ========================================================

    banner(
        "BUILDING REGION WEIGHT MATRICES"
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
        )
    )


    for region_id in sorted(
        region_structures
    ):

        structure = (
            region_structures[
                region_id
            ]
        )

        print(
            region_id,
            "| cities=",
            len(
                structure[
                    "cities"
                ]
            ),
            "| cells=",
            len(
                structure[
                    "cells"
                ]
            ),
        )


    # ========================================================
    # RUN LOG
    # ========================================================

    run_log = {

        "started_utc":
            utc_now(),

        "study":
            "ORBIDENSE Phase 2",

        "source":
            "ERA5-HEAT UTCI",

        "years":
            YEARS,

        "cities":
            EXPECTED_CITIES,

        "hours_per_year":
            EXPECTED_HOURS_PER_YEAR,

        "validated_archives":
            EXPECTED_ARCHIVES,

        "minimum_finite_weight":
            minimum_finite_weight,

        "records":
            [],

    }


    write_json_atomic(
        RUN_LOG,
        run_log,
    )


    # ========================================================
    # PROCESS 35 YEARS
    # ========================================================

    summaries = []


    for year_index, year in enumerate(
        YEARS,
        start=1,
    ):

        banner(
            f"YEAR {year_index}/{len(YEARS)} — {year}"
        )


        try:

            summary = process_year(

                year=year,

                archive_qa=archive_qa,

                city_ids=city_ids,

                identity=identity,

                region_structures=region_structures,

                minimum_finite_weight=(
                    minimum_finite_weight
                ),

            )


        except KeyboardInterrupt:

            print(
                "\nPROCESSING INTERRUPTED BY USER."
            )

            print(
                "Completed yearly Parquet files "
                "are preserved."
            )

            print(
                "Run Step 37 again to resume."
            )


            run_log[
                "interrupted_utc"
            ] = utc_now()


            run_log[
                "records"
            ] = summaries


            write_json_atomic(
                RUN_LOG,
                run_log,
            )


            raise


        except Exception as error:

            summary = {

                "year":
                    year,

                "status":
                    "FAILED",

                "error":
                    repr(
                        error
                    ),

            }


            print(
                f"\nYEAR {year} FAILED:"
            )

            print(
                repr(
                    error
                )
            )


            summaries.append(
                summary
            )


            run_log[
                "records"
            ] = summaries


            write_json_atomic(
                RUN_LOG,
                run_log,
            )


            # Stop immediately.
            # We do not continue silently after a
            # scientific/structural failure.

            raise


        summaries.append(
            summary
        )


        run_log[
            "records"
        ] = summaries


        write_json_atomic(
            RUN_LOG,
            run_log,
        )


    # ========================================================
    # FINAL 35-YEAR REVALIDATION
    # ========================================================

    banner(
        "FINAL 35-YEAR UTCI CITY-HOUR INVENTORY"
    )


    final_records = []


    for year in YEARS:

        output_file = (
            OUTPUT_DIR
            /
            (
                f"utci_city_hour_"
                f"{year}_jja.parquet"
            )
        )


        valid, reason, stats = (
            validate_year_output(
                output_file,
                year,
                minimum_finite_weight,
            )
        )


        record = {

            "year":
                year,

            "final_valid":
                bool(
                    valid
                ),

            "final_reason":
                reason,

        }


        if stats is not None:

            record.update(
                stats
            )


        final_records.append(
            record
        )


        print(
            year,
            "|",
            (
                "PASS"
                if valid
                else
                "FAIL"
            ),
            "|",
            reason,
        )


    summary_df = pd.DataFrame(
        final_records
    )


    summary_df.to_parquet(
        SUMMARY_OUTPUT,
        index=False,
    )


    valid_years = int(
        summary_df[
            "final_valid"
        ].sum()
    )


    total_rows = int(
        summary_df[
            "rows"
        ]
        .fillna(
            0
        )
        .sum()
    )


    total_valid_rows = int(
        summary_df[
            "valid_rows"
        ]
        .fillna(
            0
        )
        .sum()
    )


    total_missing_rows = int(
        summary_df[
            "missing_rows"
        ]
        .fillna(
            0
        )
        .sum()
    )


    expected_total_rows = (
        EXPECTED_CITIES
        *
        EXPECTED_HOURS_PER_YEAR
        *
        len(
            YEARS
        )
    )


    run_log[
        "finished_utc"
    ] = utc_now()


    run_log[
        "valid_years"
    ] = valid_years


    run_log[
        "expected_years"
    ] = len(
        YEARS
    )


    run_log[
        "total_rows"
    ] = total_rows


    run_log[
        "expected_total_rows"
    ] = expected_total_rows


    run_log[
        "total_valid_rows"
    ] = total_valid_rows


    run_log[
        "total_missing_rows"
    ] = total_missing_rows


    write_json_atomic(
        RUN_LOG,
        run_log,
    )


    # ========================================================
    # FINAL REPORT
    # ========================================================

    banner(
        "UTCI FULL CITY-HOUR SUMMARY"
    )


    print(
        "VALID YEARS:",
        valid_years,
        "/",
        len(
            YEARS
        ),
    )


    print(
        "TOTAL CITY-HOUR ROWS:",
        f"{total_rows:,}"
    )


    print(
        "EXPECTED TOTAL ROWS:",
        f"{expected_total_rows:,}"
    )


    print(
        "VALID UTCI VALUES:",
        f"{total_valid_rows:,}"
    )


    print(
        "MISSING UTCI VALUES:",
        f"{total_missing_rows:,}"
    )


    print(
        "\nSUMMARY OUTPUT:"
    )

    print(
        SUMMARY_OUTPUT
    )


    print(
        "\nRUN LOG:"
    )

    print(
        RUN_LOG
    )


    if (
        valid_years
        ==
        len(
            YEARS
        )
        and
        total_rows
        ==
        expected_total_rows
    ):

        banner(
            "STEP 37 — PASS"
        )

        print(
            "UTCI CITY-HOUR PANEL COMPLETE:"
        )

        print(
            "1991-2025 | 35 JJA seasons"
        )

        print(
            "1,100 cities"
        )

        print(
            f"{expected_total_rows:,} city-hour rows"
        )


    else:

        banner(
            "STEP 37 — FAIL"
        )

        raise RuntimeError(
            "Full UTCI city-hour processing "
            "did not pass final validation."
        )


if __name__ == "__main__":

    main()