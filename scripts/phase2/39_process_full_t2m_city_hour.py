from pathlib import Path
from datetime import datetime, timezone
import json
import time

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 39
#
# PROCESS FULL ERA5 ARCO T2M CELL-HOUR
# TO CITY-HOUR
#
# STUDY:
#   1991-2025
#   JJA
#   1,848 frozen ERA5 cells
#   1,100 GHSL Urban Centres
#
# INPUT:
#   Step 34D yearly ARCO cell-hour Parquet files
#
# OUTPUT:
#   one city-hour Parquet per year
#
# EXPECTED FINAL SCALE:
#   35 × 1,100 × 2,208
#   = 85,008,000 city-hour rows
#
# Spatial method:
#   frozen intersection-area weights
#
# No interpolation.
# No extrapolation.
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

INPUT_DIR = (
    PHASE2_ROOT
    / "raw"
    / "t2m_arco"
    / "cell_hour"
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

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


WEIGHTS_FILE = (
    CONFIG_DIR
    / "phase2_city_era5_weights.parquet"
)

REQUIRED_CELLS_FILE = (
    CONFIG_DIR
    / "phase2_required_era5_cells.parquet"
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
    / "t2m_full_city_hour_processing_summary.parquet"
)

RUN_LOG_FILE = (
    METADATA_DIR
    / "t2m_full_city_hour_processing_log.json"
)


# Optional pilot comparison.
PILOT_CITY_HOUR_DIR = (
    PHASE2_ROOT
    / "interim"
    / "t2m"
    / "city_hour"
)


# ============================================================
# CONSTANTS
# ============================================================

YEARS = list(
    range(
        1991,
        2026,
    )
)

PILOT_REFERENCE_YEARS = [
    1991,
    2005,
    2020,
]

EXPECTED_YEARS = 35
EXPECTED_CITIES = 1100
EXPECTED_CELLS = 1848
EXPECTED_HOURS = 2208

EXPECTED_ROWS_PER_YEAR = (
    EXPECTED_CITIES
    *
    EXPECTED_HOURS
)

EXPECTED_TOTAL_ROWS = (
    EXPECTED_ROWS_PER_YEAR
    *
    EXPECTED_YEARS
)

WEIGHT_TOLERANCE = 1e-6
COORDINATE_DECIMALS = 6


# ============================================================
# HELPERS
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


def write_json_atomic(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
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


def coord_key(value):

    return round(
        float(value),
        COORDINATE_DECIMALS,
    )


# ============================================================
# COLUMN DETECTION
# ============================================================

def detect_coordinate_columns(df):

    lat = first_existing(
        list(df.columns),
        [
            "cell_lat",
            "latitude",
            "lat",
        ],
    )

    lon = first_existing(
        list(df.columns),
        [
            "cell_lon",
            "longitude",
            "lon",
        ],
    )

    if lat is None or lon is None:

        raise RuntimeError(
            "Could not identify ERA5 coordinates. "
            f"Columns: {list(df.columns)}"
        )

    return lat, lon


def detect_weight_column(df):

    column = first_existing(
        list(df.columns),
        [
            "weight",
            "spatial_weight",
            "area_weight",
        ],
    )

    if column is None:

        raise RuntimeError(
            "Could not identify weight column. "
            f"Columns: {list(df.columns)}"
        )

    return column


# ============================================================
# LOAD FROZEN SPATIAL ARCHITECTURE
# ============================================================

def load_spatial_inputs():

    for path in [
        WEIGHTS_FILE,
        REQUIRED_CELLS_FILE,
        CITY_FILE,
    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    weights = pd.read_parquet(
        WEIGHTS_FILE
    )

    required_cells = pd.read_parquet(
        REQUIRED_CELLS_FILE
    )

    cities = pd.read_parquet(
        CITY_FILE
    )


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


    weight_lat, weight_lon = (
        detect_coordinate_columns(
            weights
        )
    )

    required_lat, required_lon = (
        detect_coordinate_columns(
            required_cells
        )
    )

    weight_column = (
        detect_weight_column(
            weights
        )
    )


    weights = weights.copy()

    weights[
        "lat_key"
    ] = (
        weights[
            weight_lat
        ]
        .map(
            coord_key
        )
    )

    weights[
        "lon_key"
    ] = (
        weights[
            weight_lon
        ]
        .map(
            coord_key
        )
    )


    required_cells = required_cells.copy()

    required_cells[
        "lat_key"
    ] = (
        required_cells[
            required_lat
        ]
        .map(
            coord_key
        )
    )

    required_cells[
        "lon_key"
    ] = (
        required_cells[
            required_lon
        ]
        .map(
            coord_key
        )
    )


    cell_table = (
        required_cells[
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


    if len(
        cell_table
    ) != EXPECTED_CELLS:

        raise RuntimeError(
            f"Expected {EXPECTED_CELLS} frozen cells, "
            f"found {len(cell_table)}."
        )


    cell_table[
        "cell_index"
    ] = np.arange(
        EXPECTED_CELLS,
        dtype=int,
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
            f"Expected {EXPECTED_CITIES} cities, "
            f"found {len(city_ids)}."
        )


    city_table = pd.DataFrame(
        {
            "city_id":
                city_ids
        }
    )


    city_table[
        "city_index"
    ] = np.arange(
        EXPECTED_CITIES,
        dtype=int,
    )


    matrix_rows = (
        weights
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


    if matrix_rows[
        "cell_index"
    ].isna().any():

        bad = matrix_rows.loc[
            matrix_rows[
                "cell_index"
            ].isna()
        ]

        raise RuntimeError(
            "Weighted cells missing from "
            "the frozen 1,848-cell table:\n"
            +
            bad.head(20).to_string(
                index=False
            )
        )


    W = np.zeros(
        (
            EXPECTED_CITIES,
            EXPECTED_CELLS,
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
            getattr(
                row,
                weight_column
            )
        )


    weight_sums = (
        W.sum(
            axis=1
        )
    )


    minimum_weight_sum = float(
        weight_sums.min()
    )

    maximum_weight_sum = float(
        weight_sums.max()
    )


    if not np.allclose(
        weight_sums,
        1.0,
        atol=WEIGHT_TOLERANCE,
    ):

        raise RuntimeError(
            "Frozen spatial weights do not sum to 1. "
            f"Range: {minimum_weight_sum} "
            f"to {maximum_weight_sum}"
        )


    identity_columns = [

        column
        for column in [

            "city_id",
            "city_name",
            "country",
            "un_m49_subregion",
            "population_2025",
            "scope_latitude",
            "scope_longitude",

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


    return {

        "W":
            W,

        "cell_table":
            cell_table,

        "city_ids":
            city_ids,

        "identity":
            identity,

        "weight_sum_min":
            minimum_weight_sum,

        "weight_sum_max":
            maximum_weight_sum,

    }


# ============================================================
# EXPECTED TIME INDEX
# ============================================================

def expected_jja_index(
    year,
):

    index = pd.date_range(

        start=pd.Timestamp(
            f"{year}-06-01T00:00:00"
        ),

        end=pd.Timestamp(
            f"{year}-08-31T23:00:00"
        ),

        freq="h",

    )


    if len(
        index
    ) != EXPECTED_HOURS:

        raise RuntimeError(
            f"{year}: expected "
            f"{EXPECTED_HOURS} JJA hours, "
            f"found {len(index)}."
        )


    return index


# ============================================================
# VALIDATE EXISTING CITY-HOUR OUTPUT
# ============================================================

def validate_output(
    path,
    year,
):

    if not path.exists():

        return (
            False,
            "missing",
            None,
        )


    try:

        df = pd.read_parquet(
            path
        )


        required_columns = {

            "city_id",
            "time",
            "t2m_c",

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


        if len(
            df
        ) != EXPECTED_ROWS_PER_YEAR:

            return (
                False,
                (
                    f"rows={len(df)} "
                    f"expected="
                    f"{EXPECTED_ROWS_PER_YEAR}"
                ),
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


        times = pd.to_datetime(
            df[
                "time"
            ]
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


        if (
            times.nunique()
            !=
            EXPECTED_HOURS
        ):

            return (
                False,
                "hour count mismatch",
                None,
            )


        if (
            df[
                "t2m_c"
            ].isna().any()
        ):

            return (
                False,
                "missing T2M values",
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


        stats = {

            "year":
                year,

            "cities":
                EXPECTED_CITIES,

            "hours":
                EXPECTED_HOURS,

            "rows":
                int(
                    len(
                        df
                    )
                ),

            "missing_rows":
                int(
                    df[
                        "t2m_c"
                    ]
                    .isna()
                    .sum()
                ),

            "duplicate_city_hours":
                duplicates,

            "minimum_t2m_c":
                float(
                    df[
                        "t2m_c"
                    ].min()
                ),

            "mean_t2m_c":
                float(
                    df[
                        "t2m_c"
                    ].mean()
                ),

            "maximum_t2m_c":
                float(
                    df[
                        "t2m_c"
                    ].max()
                ),

            "output_mb":
                float(
                    path.stat().st_size
                    /
                    1024**2
                ),

            "output_file":
                str(
                    path.relative_to(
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
            repr(error),
            None,
        )


# ============================================================
# PROCESS ONE YEAR
# ============================================================

def process_year(
    year,
    spatial,
):

    input_file = (
        INPUT_DIR
        /
        (
            f"era5_arco_t2m_cells_"
            f"{year}_jja.parquet"
        )
    )


    output_file = (
        OUTPUT_DIR
        /
        (
            f"t2m_city_hour_"
            f"{year}_jja.parquet"
        )
    )


    # --------------------------------------------------------
    # Resume
    # --------------------------------------------------------

    valid, reason, stats = (
        validate_output(
            output_file,
            year,
        )
    )


    if valid:

        banner(
            f"T2M {year} — VALID EXISTING OUTPUT"
        )

        print(
            "SKIP:",
            output_file
        )

        stats[
            "status"
        ] = "SKIPPED_EXISTING"

        return stats


    if output_file.exists():

        print(
            f"{year}: removing invalid output."
        )

        print(
            "REASON:",
            reason
        )

        output_file.unlink()


    if not input_file.exists():

        raise FileNotFoundError(
            input_file
        )


    banner(
        f"PROCESSING T2M CITY-HOUR {year}"
    )


    start_time = (
        time.perf_counter()
    )


    df = pd.read_parquet(
        input_file
    )


    required_columns = {

        "time",
        "cell_lat",
        "cell_lon",
        "t2m_c",

    }


    missing_columns = (
        required_columns
        -
        set(
            df.columns
        )
    )


    if missing_columns:

        raise RuntimeError(
            f"{year}: missing ARCO columns "
            f"{sorted(missing_columns)}"
        )


    expected_cell_rows = (
        EXPECTED_CELLS
        *
        EXPECTED_HOURS
    )


    if len(
        df
    ) != expected_cell_rows:

        raise RuntimeError(
            f"{year}: cell-hour rows "
            f"{len(df):,} != "
            f"{expected_cell_rows:,}"
        )


    df[
        "time"
    ] = pd.to_datetime(
        df[
            "time"
        ]
    )


    df[
        "lat_key"
    ] = (
        df[
            "cell_lat"
        ]
        .map(
            coord_key
        )
    )


    df[
        "lon_key"
    ] = (
        df[
            "cell_lon"
        ]
        .map(
            coord_key
        )
    )


    if (
        df[
            "t2m_c"
        ].isna().any()
    ):

        raise RuntimeError(
            f"{year}: ARCO input contains "
            "missing T2M values."
        )


    if (
        df[
            "time"
        ].nunique()
        !=
        EXPECTED_HOURS
    ):

        raise RuntimeError(
            f"{year}: ARCO hour count mismatch."
        )


    if (
        df[
            [
                "lat_key",
                "lon_key",
            ]
        ]
        .drop_duplicates()
        .shape[
            0
        ]
        !=
        EXPECTED_CELLS
    ):

        raise RuntimeError(
            f"{year}: ARCO cell count mismatch."
        )


    if (
        df
        .duplicated(
            [
                "time",
                "lat_key",
                "lon_key",
            ]
        )
        .any()
    ):

        raise RuntimeError(
            f"{year}: duplicate ERA5 cell-hours."
        )


    # ========================================================
    # ALIGN SOURCE CELLS TO FROZEN CELL ORDER
    # ========================================================

    cell_table = (
        spatial[
            "cell_table"
        ]
    )


    cell_lookup = (
        cell_table[
            [
                "lat_key",
                "lon_key",
                "cell_index",
            ]
        ]
    )


    df = df.merge(
        cell_lookup,
        on=[
            "lat_key",
            "lon_key",
        ],
        how="left",
        validate="many_to_one",
    )


    if df[
        "cell_index"
    ].isna().any():

        bad = df.loc[
            df[
                "cell_index"
            ].isna()
        ]

        raise RuntimeError(
            f"{year}: ARCO cells do not match "
            "frozen ERA5 cell set.\n"
            +
            bad.head(20).to_string(
                index=False
            )
        )


    # ========================================================
    # BUILD TIME × CELL MATRIX
    # ========================================================

    expected_times = (
        expected_jja_index(
            year
        )
    )


    time_lookup = pd.DataFrame(
        {
            "time":
                expected_times,

            "time_index":
                np.arange(
                    EXPECTED_HOURS,
                    dtype=int,
                ),
        }
    )


    df = df.merge(
        time_lookup,
        on="time",
        how="left",
        validate="many_to_one",
    )


    if df[
        "time_index"
    ].isna().any():

        raise RuntimeError(
            f"{year}: unexpected timestamp "
            "in ARCO input."
        )


    # Sort explicitly so reshape is deterministic.

    df = df.sort_values(
        [
            "time_index",
            "cell_index",
        ]
    )


    observed_pairs = df[
        [
            "time_index",
            "cell_index",
        ]
    ].to_numpy()


    # Each time must contain exactly 1,848 cells.

    counts = (
        df
        .groupby(
            "time_index"
        )
        .size()
    )


    if not (
        counts
        ==
        EXPECTED_CELLS
    ).all():

        raise RuntimeError(
            f"{year}: not every hour "
            f"contains {EXPECTED_CELLS} cells."
        )


    values = (
        df[
            "t2m_c"
        ]
        .to_numpy(
            dtype=np.float64
        )
        .reshape(
            EXPECTED_HOURS,
            EXPECTED_CELLS,
        )
    )


    # ========================================================
    # CITY WEIGHTING
    # ========================================================

    W = spatial[
        "W"
    ]


    # W:
    #   city × cell
    #
    # values.T:
    #   cell × hour
    #
    # result:
    #   city × hour

    city_values = (
        W
        @
        values.T
    )


    expected_shape = (
        EXPECTED_CITIES,
        EXPECTED_HOURS,
    )


    if city_values.shape != expected_shape:

        raise RuntimeError(
            f"{year}: city matrix shape "
            f"{city_values.shape} != "
            f"{expected_shape}"
        )


    if not np.isfinite(
        city_values
    ).all():

        raise RuntimeError(
            f"{year}: non-finite city T2M "
            "values produced."
        )


    # ========================================================
    # LONG OUTPUT
    # ========================================================

    city_ids = spatial[
        "city_ids"
    ]


    output = pd.DataFrame(
        {

            "city_id":
                np.repeat(
                    np.asarray(
                        city_ids,
                        dtype=object,
                    ),
                    EXPECTED_HOURS,
                ),

            "time":
                np.tile(
                    expected_times.values,
                    EXPECTED_CITIES,
                ),

            "t2m_c":
                city_values.reshape(
                    -1
                ).astype(
                    np.float32
                ),

        }
    )


    # --------------------------------------------------------
    # Add identity
    # --------------------------------------------------------

    output[
        "city_id"
    ] = (
        output[
            "city_id"
        ]
        .astype(str)
    )


    output = output.merge(
        spatial[
            "identity"
        ],
        on="city_id",
        how="left",
        validate="many_to_one",
    )


    # ========================================================
    # FINAL QA
    # ========================================================

    if len(
        output
    ) != EXPECTED_ROWS_PER_YEAR:

        raise RuntimeError(
            f"{year}: city-hour rows "
            f"{len(output):,} != "
            f"{EXPECTED_ROWS_PER_YEAR:,}"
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
        EXPECTED_HOURS
    ):

        raise RuntimeError(
            f"{year}: city-hour time count mismatch."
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
            f"{year}: duplicate city-hours="
            f"{duplicate_rows}"
        )


    missing_rows = int(
        output[
            "t2m_c"
        ]
        .isna()
        .sum()
    )


    if missing_rows != 0:

        raise RuntimeError(
            f"{year}: missing city T2M="
            f"{missing_rows}"
        )


    # ========================================================
    # ATOMIC WRITE
    # ========================================================

    temporary_file = (
        OUTPUT_DIR
        /
        (
            f"t2m_city_hour_"
            f"{year}_jja.part.parquet"
        )
    )


    if temporary_file.exists():

        temporary_file.unlink()


    output.to_parquet(
        temporary_file,
        index=False,
    )


    written = pd.read_parquet(
        temporary_file,
        columns=[
            "city_id",
            "time",
            "t2m_c",
        ],
    )


    if len(
        written
    ) != EXPECTED_ROWS_PER_YEAR:

        raise RuntimeError(
            f"{year}: written output failed QA."
        )


    temporary_file.replace(
        output_file
    )


    elapsed_seconds = (
        time.perf_counter()
        -
        start_time
    )


    stats = {

        "year":
            year,

        "status":
            "PROCESSED",

        "cities":
            EXPECTED_CITIES,

        "hours":
            EXPECTED_HOURS,

        "rows":
            int(
                len(
                    output
                )
            ),

        "missing_rows":
            0,

        "duplicate_city_hours":
            duplicate_rows,

        "minimum_t2m_c":
            float(
                output[
                    "t2m_c"
                ].min()
            ),

        "mean_t2m_c":
            float(
                output[
                    "t2m_c"
                ].mean()
            ),

        "maximum_t2m_c":
            float(
                output[
                    "t2m_c"
                ].max()
            ),

        "elapsed_seconds":
            float(
                elapsed_seconds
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
        year,
        "COMPLETE"
    )

    print(
        "ROWS:",
        f"{len(output):,}"
    )

    print(
        "T2M RANGE:",
        round(
            stats[
                "minimum_t2m_c"
            ],
            3,
        ),
        "to",
        round(
            stats[
                "maximum_t2m_c"
            ],
            3,
        ),
        "°C",
    )

    print(
        "MEAN:",
        round(
            stats[
                "mean_t2m_c"
            ],
            3,
        ),
        "°C",
    )

    print(
        "SECONDS:",
        round(
            elapsed_seconds,
            2,
        ),
    )

    print(
        "OUTPUT MB:",
        round(
            stats[
                "output_mb"
            ],
            2,
        ),
    )


    return stats


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 39 — PROCESS FULL T2M CITY-HOUR"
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


    spatial = load_spatial_inputs()


    print(
        "\nYEARS:",
        f"{YEARS[0]}-{YEARS[-1]}"
    )

    print(
        "YEARS COUNT:",
        len(
            YEARS
        )
    )

    print(
        "CITIES:",
        EXPECTED_CITIES
    )

    print(
        "FROZEN CELLS:",
        EXPECTED_CELLS
    )

    print(
        "HOURS / YEAR:",
        EXPECTED_HOURS
    )

    print(
        "WEIGHT SUM RANGE:",
        spatial[
            "weight_sum_min"
        ],
        "to",
        spatial[
            "weight_sum_max"
        ],
    )


    run_log = {

        "started_utc":
            utc_now(),

        "study":
            "ORBIDENSE Phase 2",

        "source":
            "ERA5 ARCO 2 metre temperature",

        "years":
            YEARS,

        "cities":
            EXPECTED_CITIES,

        "cells":
            EXPECTED_CELLS,

        "hours_per_year":
            EXPECTED_HOURS,

        "records":
            [],

    }


    write_json_atomic(
        RUN_LOG_FILE,
        run_log,
    )


    summaries = []


    for index, year in enumerate(
        YEARS,
        start=1,
    ):

        banner(
            f"YEAR {index}/{len(YEARS)} — {year}"
        )


        try:

            stats = process_year(
                year,
                spatial,
            )


        except KeyboardInterrupt:

            print(
                "\nINTERRUPTED."
            )

            print(
                "Completed yearly T2M outputs "
                "are preserved."
            )

            print(
                "Run Step 39 again to resume."
            )

            run_log[
                "interrupted_utc"
            ] = utc_now()

            run_log[
                "records"
            ] = summaries

            write_json_atomic(
                RUN_LOG_FILE,
                run_log,
            )

            raise


        summaries.append(
            stats
        )


        run_log[
            "records"
        ] = summaries


        write_json_atomic(
            RUN_LOG_FILE,
            run_log,
        )


    # ========================================================
    # FINAL INVENTORY
    # ========================================================

    banner(
        "FINAL T2M CITY-HOUR INVENTORY"
    )


    final_records = []


    for year in YEARS:

        output_file = (
            OUTPUT_DIR
            /
            (
                f"t2m_city_hour_"
                f"{year}_jja.parquet"
            )
        )


        valid, reason, stats = (
            validate_output(
                output_file,
                year,
            )
        )


        record = {

            "year":
                year,

            "valid":
                bool(
                    valid
                ),

            "reason":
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
        SUMMARY_FILE,
        index=False,
    )


    valid_years = int(
        summary_df[
            "valid"
        ].sum()
    )


    total_rows = int(
        summary_df[
            "rows"
        ]
        .fillna(0)
        .sum()
    )


    total_missing = int(
        summary_df[
            "missing_rows"
        ]
        .fillna(0)
        .sum()
    )


    run_log[
        "finished_utc"
    ] = utc_now()

    run_log[
        "valid_years"
    ] = valid_years

    run_log[
        "total_rows"
    ] = total_rows

    run_log[
        "total_missing"
    ] = total_missing


    write_json_atomic(
        RUN_LOG_FILE,
        run_log,
    )


    banner(
        "T2M FULL CITY-HOUR SUMMARY"
    )


    print(
        "VALID YEARS:",
        valid_years,
        "/",
        EXPECTED_YEARS,
    )

    print(
        "TOTAL ROWS:",
        f"{total_rows:,}"
    )

    print(
        "EXPECTED ROWS:",
        f"{EXPECTED_TOTAL_ROWS:,}"
    )

    print(
        "MISSING VALUES:",
        f"{total_missing:,}"
    )


    print(
        "\nSUMMARY:"
    )

    print(
        SUMMARY_FILE
    )


    if (
        valid_years
        ==
        EXPECTED_YEARS
        and
        total_rows
        ==
        EXPECTED_TOTAL_ROWS
        and
        total_missing
        ==
        0
    ):

        banner(
            "STEP 39 — PASS"
        )

        print(
            "FULL T2M CITY-HOUR PANEL COMPLETE"
        )

        print(
            "1991-2025 | 1,100 cities"
        )

        print(
            "85,008,000 city-hour rows"
        )

    else:

        banner(
            "STEP 39 — FAIL"
        )

        raise RuntimeError(
            "Full T2M city-hour panel "
            "failed final QA."
        )


if __name__ == "__main__":

    main()