from pathlib import Path
import json
import hashlib
from datetime import datetime, timezone

import pandas as pd


# ============================================================
# PROJECT PATHS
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

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


# ============================================================
# AUTHORITATIVE SCOPE V2 INPUTS
# ============================================================

CITY_FILE = (
    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_urban_centres_scope_v2.parquet"
)

WEIGHT_CANDIDATES = [

    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "spatial"
    / "europe_city_era5_weights_scope_v2.parquet",

    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "spatial"
    / "europe_scope_v2_city_era5_weights.parquet",

    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2"
    / "europe_city_era5_weights_scope_v2.parquet",
]


# ============================================================
# PHASE 2 SCIENTIFIC DEFINITION
# ============================================================

START_YEAR = 1991
END_YEAR = 2025

BASELINE_START = 1991
BASELINE_END = 2020

MONTHS = [6, 7, 8]

PILOT_YEARS = [
    1991,
    2005,
    2020,
]

EXPECTED_SCOPE_CITIES = 1100

EXPECTED_HOURS_PER_JJA_NONLEAP = (
    30 + 31 + 31
) * 24

EXPECTED_HOURS_PER_JJA = 2208


# ============================================================
# HELPERS
# ============================================================

def sha256_file(path: Path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def find_weight_file():

    for path in WEIGHT_CANDIDATES:

        if path.exists():

            return path

    return None


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2 LONG-TERM HEAT RESEARCH")
    print("SCIENTIFIC SCOPE FREEZE")
    print("=" * 80)

    CONFIG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # CITY SCOPE
    # --------------------------------------------------------

    if not CITY_FILE.exists():

        raise FileNotFoundError(
            f"Scope V2 city file not found:\n{CITY_FILE}"
        )


    cities = pd.read_parquet(
        CITY_FILE
    )


    print("\nCITY SCOPE")
    print("-" * 80)

    print(
        "CITY FILE:",
        CITY_FILE,
    )

    print(
        "CITY COUNT:",
        len(cities),
    )


    if len(cities) != EXPECTED_SCOPE_CITIES:

        raise RuntimeError(
            f"Expected {EXPECTED_SCOPE_CITIES} Scope V2 cities "
            f"but found {len(cities)}."
        )


    # --------------------------------------------------------
    # WEIGHTS
    # --------------------------------------------------------

    weight_file = find_weight_file()


    print("\nSPATIAL WEIGHTS")
    print("-" * 80)


    if weight_file is None:

        print(
            "WARNING: Authoritative Scope V2 weight parquet "
            "was not automatically located."
        )

        print(
            "Phase 2 scope can still be created, but acquisition "
            "planning must locate the weights before downloads."
        )

        weight_hash = None

        required_cells = None

    else:

        print(
            "WEIGHT FILE:",
            weight_file,
        )

        weights = pd.read_parquet(
            weight_file
        )


        # Try likely cell-coordinate names.

        lat_candidates = [
            "cell_lat",
            "lat_key",
            "latitude",
            "grid_lat",
        ]

        lon_candidates = [
            "cell_lon",
            "lon_key",
            "longitude",
            "grid_lon",
        ]


        lat_col = next(
            (
                column
                for column in lat_candidates
                if column in weights.columns
            ),
            None,
        )

        lon_col = next(
            (
                column
                for column in lon_candidates
                if column in weights.columns
            ),
            None,
        )


        if lat_col and lon_col:

            required_cells = (
                weights[
                    [
                        lat_col,
                        lon_col,
                    ]
                ]
                .drop_duplicates()
                .shape[0]
            )

        else:

            required_cells = None


        weight_hash = sha256_file(
            weight_file
        )


        print(
            "WEIGHT ROWS:",
            len(weights),
        )

        print(
            "REQUIRED UNIQUE CELLS:",
            required_cells,
        )


    # --------------------------------------------------------
    # SCIENTIFIC CONFIGURATION
    # --------------------------------------------------------

    scope = {

        "project":
            "ORBIDENSE Phase 2 Long-Term European Urban Heat",

        "scope_id":
            "europe_scope_v2_longterm_1991_2025",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "geography": {

            "city_scope":
                "Europe Scope V2",

            "expected_city_count":
                EXPECTED_SCOPE_CITIES,

            "city_file":
                str(
                    CITY_FILE.relative_to(
                        PROJECT_ROOT
                    )
                ),

            "city_file_sha256":
                sha256_file(
                    CITY_FILE
                ),

            "weight_file":
                (
                    str(
                        weight_file.relative_to(
                            PROJECT_ROOT
                        )
                    )
                    if weight_file
                    else None
                ),

            "weight_file_sha256":
                weight_hash,

            "required_era5_cells":
                required_cells,

            "spatial_aggregation":
                (
                    "Area-weighted overlap of GHSL Urban Centre "
                    "geometry with native ERA5 grid cells."
                ),

            "important_constraint":
                (
                    "Spatial weighting does not increase the "
                    "native meteorological resolution."
                ),
        },


        "time": {

            "analysis_start_year":
                START_YEAR,

            "analysis_end_year":
                END_YEAR,

            "analysis_year_count":
                END_YEAR
                - START_YEAR
                + 1,

            "baseline_start_year":
                BASELINE_START,

            "baseline_end_year":
                BASELINE_END,

            "baseline_year_count":
                BASELINE_END
                - BASELINE_START
                + 1,

            "months":
                MONTHS,

            "season":
                "JJA",

            "expected_hours_per_city_year":
                EXPECTED_HOURS_PER_JJA,

            "pilot_years":
                PILOT_YEARS,
        },


        "metrics": {

            "utci": {

                "source":
                    "ERA5-HEAT",

                "primary_annual_metrics": [
                    "mean",
                    "p90",
                    "p95",
                    "p99",
                    "max",
                    "hours_ge_26",
                    "hours_ge_32",
                    "hours_ge_38",
                ],
            },


            "air_temperature": {

                "source":
                    "ERA5 2m air temperature",

                "primary_annual_metrics": [
                    "mean",
                    "p90",
                    "p95",
                    "p99",
                    "max",
                ],
            },


            "night_heat": {

                "source":
                    "ERA5 2m air temperature",

                "night_definition":
                    "Local civil time 22:00-06:00",

                "primary_annual_metrics": [
                    "night_mean",
                    "night_min",
                    "night_p95",
                    "nights_tmean_ge_20",
                    "nights_tmean_ge_22",
                    "nights_tmin_ge_20",
                    "nights_tmin_ge_22",
                ],
            },
        },


        "research_questions": [

            (
                "What is the 1991-2020 city-specific summer "
                "climatology for UTCI, air temperature and "
                "nighttime heat?"
            ),

            (
                "How anomalous are recent summers relative to "
                "the 1991-2020 city-specific climatology?"
            ),

            (
                "Do long-term changes differ across UTCI, "
                "air temperature and nighttime heat?"
            ),

            (
                "Does cross-metric city ranking disagreement "
                "change through time?"
            ),
        ],


        "trend_methods": {

            "primary":
                (
                    "Linear trend with uncertainty; serial "
                    "correlation treatment to be evaluated."
                ),

            "robustness":
                "Theil-Sen slope",

            "reporting_unit":
                "change per decade",
        },


        "qa": {

            "expected_scope_cities":
                EXPECTED_SCOPE_CITIES,

            "expected_hours_per_city_year":
                EXPECTED_HOURS_PER_JJA,

            "duplicate_timestamp_tolerance":
                0,

            "missing_city_year_tolerance":
                0,

            "spatial_weight_sum_target":
                1.0,

            "spatial_weight_sum_tolerance":
                1e-6,
        },


        "interpretation_constraints": [

            (
                "ERA5 and ERA5-HEAT are reanalysis products; "
                "do not label them direct observations."
            ),

            (
                "Do not interpret area-weighted coarse-grid "
                "results as neighbourhood-scale heat."
            ),

            (
                "Do not claim urban heat island intensity unless "
                "an explicit urban-rural contrast is calculated."
            ),

            (
                "Do not infer causal effects of interventions "
                "from Phase 2."
            ),
        ],
    }


    # --------------------------------------------------------
    # WRITE CONFIG
    # --------------------------------------------------------

    output = (
        CONFIG_DIR
        / "phase2_scope.json"
    )


    with output.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            scope,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\nTIME SCOPE")
    print("-" * 80)

    print(
        "ANALYSIS:",
        f"{START_YEAR}-{END_YEAR}",
    )

    print(
        "BASELINE:",
        f"{BASELINE_START}-{BASELINE_END}",
    )

    print(
        "SEASON:",
        "JJA",
    )

    print(
        "PILOT YEARS:",
        PILOT_YEARS,
    )

    print(
        "EXPECTED HOURS/CITY/YEAR:",
        EXPECTED_HOURS_PER_JJA,
    )


    print("\nOUTPUT")
    print("-" * 80)

    print(
        output
    )


    print("\n" + "=" * 80)
    print("PHASE 2 SCIENTIFIC SCOPE FREEZE: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()