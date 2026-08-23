from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 33
#
# ESTIMATE FULL 1991-2025 STORAGE + DOWNLOAD FOOTPRINT
#
# Uses ACTUAL pilot file sizes to estimate:
# - remaining raw T2m volume
# - remaining raw UTCI volume
# - total raw archive footprint
# - hourly Parquet footprint
# - processed annual footprint
# - recommended free-space safety margin
#
# NO DOWNLOADS OCCUR IN THIS STEP.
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

REQUEST_DIR = (
    PHASE2_ROOT
    / "requests"
    / "full"
)


T2M_PILOT_DIR = (
    PHASE2_ROOT
    / "raw"
    / "t2m"
    / "pilot"
)

UTCI_PILOT_DIR = (
    PHASE2_ROOT
    / "raw"
    / "utci"
    / "pilot"
)

UTCI_CITY_HOUR_DIR = (
    PHASE2_ROOT
    / "interim"
    / "utci"
    / "city_hour"
)

T2M_CITY_HOUR_DIR = (
    PHASE2_ROOT
    / "interim"
    / "t2m"
    / "city_hour"
)


PROTOCOL_FILE = (
    CONFIG_DIR
    / "phase2_full_study_protocol.json"
)

MANIFEST_SUMMARY_FILE = (
    VALIDATION_DIR
    / "phase2_full_acquisition_manifest_summary.json"
)

T2M_MANIFEST_FILE = (
    REQUEST_DIR
    / "t2m_full_manifest.parquet"
)

UTCI_MANIFEST_FILE = (
    REQUEST_DIR
    / "utci_full_manifest.parquet"
)


OUTPUT_JSON = (
    VALIDATION_DIR
    / "phase2_full_storage_estimate.json"
)

OUTPUT_TABLE = (
    VALIDATION_DIR
    / "phase2_full_storage_estimate.parquet"
)


# ============================================================
# CONSTANTS
# ============================================================

EXPECTED_YEARS = 35
EXPECTED_CITIES = 1100
EXPECTED_JJA_HOURS = 2208

SAFETY_MULTIPLIER = 1.50


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)


def read_json(path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        return json.load(f)


def bytes_to_gb(value):

    return float(
        value
    ) / (1024 ** 3)


def mb(value):

    return float(
        value
    ) / (1024 ** 2)


def describe_sizes(paths):

    sizes = np.asarray(
        [
            path.stat().st_size
            for path in paths
        ],
        dtype=np.float64,
    )

    if sizes.size == 0:

        raise RuntimeError(
            "No files available for empirical size estimation."
        )

    return {

        "count":
            int(
                sizes.size
            ),

        "min_bytes":
            int(
                sizes.min()
            ),

        "mean_bytes":
            float(
                sizes.mean()
            ),

        "median_bytes":
            float(
                np.median(
                    sizes
                )
            ),

        "p95_bytes":
            float(
                np.percentile(
                    sizes,
                    95,
                )
            ),

        "max_bytes":
            int(
                sizes.max()
            ),

        "total_bytes":
            int(
                sizes.sum()
            ),

    }


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 33 — ESTIMATE FULL STUDY STORAGE"
    )


    # --------------------------------------------------------
    # CHECK INPUTS
    # --------------------------------------------------------

    for path in [

        PROTOCOL_FILE,
        MANIFEST_SUMMARY_FILE,
        T2M_MANIFEST_FILE,
        UTCI_MANIFEST_FILE,

    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    protocol = read_json(
        PROTOCOL_FILE
    )


    manifest_summary = read_json(
        MANIFEST_SUMMARY_FILE
    )


    t2m_manifest = pd.read_parquet(
        T2M_MANIFEST_FILE
    )


    utci_manifest = pd.read_parquet(
        UTCI_MANIFEST_FILE
    )


    # --------------------------------------------------------
    # PILOT RAW FILE SIZES
    # --------------------------------------------------------

    t2m_files = sorted(
        T2M_PILOT_DIR.glob(
            "*.nc"
        )
    )


    utci_files = sorted(
        UTCI_PILOT_DIR.glob(
            "*.download"
        )
    )


    if len(
        t2m_files
    ) != 72:

        raise RuntimeError(
            f"Expected 72 pilot T2m files, "
            f"found {len(t2m_files)}."
        )


    if len(
        utci_files
    ) != 72:

        raise RuntimeError(
            f"Expected 72 pilot UTCI archives, "
            f"found {len(utci_files)}."
        )


    t2m_stats = describe_sizes(
        t2m_files
    )


    utci_stats = describe_sizes(
        utci_files
    )


    print("\nPILOT RAW FILE SIZE STATISTICS")
    print("-" * 88)


    print(
        "T2M FILES:",
        t2m_stats[
            "count"
        ],
    )


    print(
        "T2M MEAN MB:",
        round(
            mb(
                t2m_stats[
                    "mean_bytes"
                ]
            ),
            3,
        ),
    )


    print(
        "T2M P95 MB:",
        round(
            mb(
                t2m_stats[
                    "p95_bytes"
                ]
            ),
            3,
        ),
    )


    print(
        "UTCI FILES:",
        utci_stats[
            "count"
        ],
    )


    print(
        "UTCI MEAN MB:",
        round(
            mb(
                utci_stats[
                    "mean_bytes"
                ]
            ),
            3,
        ),
    )


    print(
        "UTCI P95 MB:",
        round(
            mb(
                utci_stats[
                    "p95_bytes"
                ]
            ),
            3,
        ),
    )


    # ========================================================
    # RAW FULL-STUDY ESTIMATES
    # ========================================================

    t2m_total_requests = len(
        t2m_manifest
    )


    utci_total_requests = len(
        utci_manifest
    )


    t2m_pending = int(
        (
            t2m_manifest[
                "status"
            ]
            ==
            "PENDING"
        )
        .sum()
    )


    utci_pending = int(
        (
            utci_manifest[
                "status"
            ]
            ==
            "PENDING"
        )
        .sum()
    )


    # Mean-based estimate.

    estimated_t2m_full_raw = (
        t2m_stats[
            "mean_bytes"
        ]
        *
        t2m_total_requests
    )


    estimated_utci_full_raw = (
        utci_stats[
            "mean_bytes"
        ]
        *
        utci_total_requests
    )


    estimated_t2m_remaining = (
        t2m_stats[
            "mean_bytes"
        ]
        *
        t2m_pending
    )


    estimated_utci_remaining = (
        utci_stats[
            "mean_bytes"
        ]
        *
        utci_pending
    )


    # Conservative p95 file-size estimate.

    conservative_t2m_remaining = (
        t2m_stats[
            "p95_bytes"
        ]
        *
        t2m_pending
    )


    conservative_utci_remaining = (
        utci_stats[
            "p95_bytes"
        ]
        *
        utci_pending
    )


    # ========================================================
    # HOURLY PARQUET ESTIMATE
    # ========================================================

    utci_hour_files = sorted(
        UTCI_CITY_HOUR_DIR.glob(
            "utci_city_hour_*_jja.parquet"
        )
    )


    t2m_hour_files = sorted(
        T2M_CITY_HOUR_DIR.glob(
            "t2m_city_hour_*_jja.parquet"
        )
    )


    if len(
        utci_hour_files
    ) != 3:

        raise RuntimeError(
            "Expected 3 UTCI pilot city-hour files."
        )


    if len(
        t2m_hour_files
    ) != 3:

        raise RuntimeError(
            "Expected 3 T2m pilot city-hour files."
        )


    utci_hour_stats = describe_sizes(
        utci_hour_files
    )


    t2m_hour_stats = describe_sizes(
        t2m_hour_files
    )


    estimated_utci_city_hour_35y = (
        utci_hour_stats[
            "mean_bytes"
        ]
        *
        EXPECTED_YEARS
    )


    estimated_t2m_city_hour_35y = (
        t2m_hour_stats[
            "mean_bytes"
        ]
        *
        EXPECTED_YEARS
    )


    # ========================================================
    # TOTAL CORE STORAGE ESTIMATE
    # ========================================================

    raw_full = (
        estimated_t2m_full_raw
        +
        estimated_utci_full_raw
    )


    hourly_full = (
        estimated_utci_city_hour_35y
        +
        estimated_t2m_city_hour_35y
    )


    # Annual products are tiny relative to hourly/raw layers.
    # Reserve a conservative 1 GB for:
    # annual metrics
    # QA tables
    # timezone/night outputs
    # trend results
    # derived tables
    # visualization products.

    derived_reserve_bytes = (
        1
        *
        1024 ** 3
    )


    estimated_core_storage = (
        raw_full
        +
        hourly_full
        +
        derived_reserve_bytes
    )


    recommended_free_space = (
        estimated_core_storage
        *
        SAFETY_MULTIPLIER
    )


    conservative_remaining_download = (
        conservative_t2m_remaining
        +
        conservative_utci_remaining
    )


    # ========================================================
    # ANALYTICAL SCALE
    # ========================================================

    city_year_rows = (
        EXPECTED_CITIES
        *
        EXPECTED_YEARS
    )


    city_hour_rows_per_variable = (
        EXPECTED_CITIES
        *
        EXPECTED_JJA_HOURS
        *
        EXPECTED_YEARS
    )


    # ========================================================
    # BUILD OUTPUT TABLE
    # ========================================================

    table = pd.DataFrame(
        [

            {

                "component":
                    "T2m raw full archive",

                "estimate_gb":
                    bytes_to_gb(
                        estimated_t2m_full_raw
                    ),

            },

            {

                "component":
                    "UTCI raw full archive",

                "estimate_gb":
                    bytes_to_gb(
                        estimated_utci_full_raw
                    ),

            },

            {

                "component":
                    "T2m city-hour Parquet",

                "estimate_gb":
                    bytes_to_gb(
                        estimated_t2m_city_hour_35y
                    ),

            },

            {

                "component":
                    "UTCI city-hour Parquet",

                "estimate_gb":
                    bytes_to_gb(
                        estimated_utci_city_hour_35y
                    ),

            },

            {

                "component":
                    "Derived/QA reserve",

                "estimate_gb":
                    bytes_to_gb(
                        derived_reserve_bytes
                    ),

            },

            {

                "component":
                    "Estimated core total",

                "estimate_gb":
                    bytes_to_gb(
                        estimated_core_storage
                    ),

            },

            {

                "component":
                    "Recommended free space (1.5x)",

                "estimate_gb":
                    bytes_to_gb(
                        recommended_free_space
                    ),

            },

        ]
    )


    # ========================================================
    # SUMMARY JSON
    # ========================================================

    summary = {

        "study": {

            "years":
                EXPECTED_YEARS,

            "cities":
                EXPECTED_CITIES,

            "jja_hours_per_year":
                EXPECTED_JJA_HOURS,

            "city_year_rows":
                city_year_rows,

            "city_hour_rows_per_hourly_variable":
                city_hour_rows_per_variable,

        },

        "pilot_empirical_sizes": {

            "t2m_monthly_file_mean_mb":
                mb(
                    t2m_stats[
                        "mean_bytes"
                    ]
                ),

            "t2m_monthly_file_p95_mb":
                mb(
                    t2m_stats[
                        "p95_bytes"
                    ]
                ),

            "utci_monthly_archive_mean_mb":
                mb(
                    utci_stats[
                        "mean_bytes"
                    ]
                ),

            "utci_monthly_archive_p95_mb":
                mb(
                    utci_stats[
                        "p95_bytes"
                    ]
                ),

            "t2m_city_hour_year_mean_mb":
                mb(
                    t2m_hour_stats[
                        "mean_bytes"
                    ]
                ),

            "utci_city_hour_year_mean_mb":
                mb(
                    utci_hour_stats[
                        "mean_bytes"
                    ]
                ),

        },

        "remaining_downloads": {

            "t2m_requests":
                t2m_pending,

            "utci_requests":
                utci_pending,

            "total_requests":
                (
                    t2m_pending
                    +
                    utci_pending
                ),

            "mean_based_remaining_download_gb":
                bytes_to_gb(
                    estimated_t2m_remaining
                    +
                    estimated_utci_remaining
                ),

            "p95_conservative_remaining_download_gb":
                bytes_to_gb(
                    conservative_remaining_download
                ),

        },

        "full_storage_estimate": {

            "t2m_raw_gb":
                bytes_to_gb(
                    estimated_t2m_full_raw
                ),

            "utci_raw_gb":
                bytes_to_gb(
                    estimated_utci_full_raw
                ),

            "t2m_city_hour_gb":
                bytes_to_gb(
                    estimated_t2m_city_hour_35y
                ),

            "utci_city_hour_gb":
                bytes_to_gb(
                    estimated_utci_city_hour_35y
                ),

            "derived_reserve_gb":
                bytes_to_gb(
                    derived_reserve_bytes
                ),

            "estimated_core_total_gb":
                bytes_to_gb(
                    estimated_core_storage
                ),

            "recommended_free_space_gb":
                bytes_to_gb(
                    recommended_free_space
                ),

        },

        "method":

            (
                "Raw-data estimates use empirical mean sizes "
                "from the 72 validated pilot files per dataset. "
                "A conservative remaining-download estimate "
                "also uses pilot P95 file sizes. "
                "Hourly Parquet estimates use the observed "
                "three pilot-year city-hour outputs."
            ),

    }


    # ========================================================
    # SAVE
    # ========================================================

    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    table.to_parquet(
        OUTPUT_TABLE,
        index=False,
    )


    with OUTPUT_JSON.open(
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
        "FULL STUDY STORAGE ESTIMATE"
    )


    print(
        table.to_string(
            index=False
        )
    )


    print("\nREMAINING DOWNLOAD ESTIMATE")
    print("-" * 88)


    print(
        "T2M PENDING REQUESTS:",
        t2m_pending,
    )


    print(
        "UTCI PENDING REQUESTS:",
        utci_pending,
    )


    print(
        "TOTAL PENDING REQUESTS:",
        t2m_pending
        +
        utci_pending,
    )


    print(
        "MEAN-BASED DOWNLOAD GB:",
        round(
            bytes_to_gb(
                estimated_t2m_remaining
                +
                estimated_utci_remaining
            ),
            3,
        ),
    )


    print(
        "CONSERVATIVE P95 DOWNLOAD GB:",
        round(
            bytes_to_gb(
                conservative_remaining_download
            ),
            3,
        ),
    )


    print("\nANALYTICAL SCALE")
    print("-" * 88)


    print(
        "CITY-YEAR ROWS:",
        f"{city_year_rows:,}",
    )


    print(
        "CITY-HOUR ROWS / VARIABLE:",
        f"{city_hour_rows_per_variable:,}",
    )


    print(
        "\nRECOMMENDED FREE SPACE:",
        round(
            bytes_to_gb(
                recommended_free_space
            ),
            2,
        ),
        "GB",
    )


    print("\nOUTPUT:")
    print(OUTPUT_JSON)


    banner(
        "STEP 33 — PASS"
    )


if __name__ == "__main__":

    main()