from pathlib import Path
import json

import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2 LONG-TERM HEAT RESEARCH
#
# OPTIMIZED HISTORICAL ACQUISITION PLAN
#
# PURPOSE
# ------------------------------------------------------------
# 1. Read the frozen set of required ERA5 grid cells.
# 2. Assign every cell to exactly one regional acquisition zone.
# 3. Build compact bounding boxes from the actual required cells.
# 4. Verify:
#       - all 1,848 cells are assigned
#       - no cell is duplicated
#       - no cell is omitted
# 5. Estimate pilot and full historical request counts.
#
# IMPORTANT
# ------------------------------------------------------------
# This script DOES NOT download climate data.
# It only builds the acquisition architecture.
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

CELLS_FILE = (
    CONFIG_DIR
    / "phase2_required_era5_cells.parquet"
)

OUTPUT_PLAN = (
    CONFIG_DIR
    / "phase2_optimized_acquisition_plan.json"
)

OUTPUT_ASSIGNMENTS = (
    CONFIG_DIR
    / "phase2_required_cells_by_region.parquet"
)


# ============================================================
# TEMPORAL SCOPE
# ============================================================

START_YEAR = 1991
END_YEAR = 2025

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

EXPECTED_REQUIRED_CELLS = 1848


# ============================================================
# ERA5 GRID
# ============================================================

GRID_STEP = 0.25

HALF_GRID = (
    GRID_STEP
    / 2
)


# ============================================================
# REGION CLASSIFICATION
# ============================================================
#
# These are NOT manually drawn geographic boxes.
#
# Instead, cells are assigned according to deterministic
# latitude/longitude bands.
#
# Bounding boxes are calculated afterwards directly from
# the cells assigned to each region.
#
# This avoids coverage gaps such as the previous
# (35.75, 14.5) failure.
# ============================================================


def classify_region(
    latitude,
    longitude,
):

    """
    Assign one and only one region to every required ERA5 cell.

    Geographic strategy:

    R01 = Atlantic/Iberian south
    R02 = Atlantic/north-west
    R03 = western/central south
    R04 = western/central north
    R05 = central/eastern south
    R06 = central/eastern north
    R07 = eastern Europe
    R08 = far-eastern Scope V2 territory

    The rules are exhaustive.
    """

    # --------------------------------------------------------
    # LONGITUDES WEST OF 0°
    # --------------------------------------------------------

    if longitude < 0:

        if latitude < 50:

            return "R01"

        return "R02"


    # --------------------------------------------------------
    # 0° <= LONGITUDE < 15°
    # --------------------------------------------------------

    if longitude < 15:

        if latitude < 50:

            return "R03"

        return "R04"


    # --------------------------------------------------------
    # 15° <= LONGITUDE < 30°
    # --------------------------------------------------------

    if longitude < 30:

        if latitude < 50:

            return "R05"

        return "R06"


    # --------------------------------------------------------
    # 30° <= LONGITUDE < 45°
    # --------------------------------------------------------

    if longitude < 45:

        return "R07"


    # --------------------------------------------------------
    # LONGITUDE >= 45°
    # --------------------------------------------------------

    return "R08"


# ============================================================
# REGION LABELS
# ============================================================

REGION_LABELS = {

    "R01":
        "Atlantic_and_Iberian_South",

    "R02":
        "Atlantic_and_Northwest",

    "R03":
        "Western_and_Central_South",

    "R04":
        "Western_and_Central_North",

    "R05":
        "Central_and_Southeast_South",

    "R06":
        "Central_and_Northern_East",

    "R07":
        "Eastern_Europe",

    "R08":
        "Far_East_Scope",
}


# ============================================================
# HELPERS
# ============================================================

def rounded_coordinate(
    value,
):

    return round(
        float(value),
        3,
    )


def build_region_record(
    region_id,
    group,
):

    """
    Construct a CDS-style bounding box around the actual
    required ERA5 cell centres assigned to this region.

    CDS area order:

        North, West, South, East
    """

    lat_min = float(
        group[
            "cell_lat"
        ]
        .min()
    )

    lat_max = float(
        group[
            "cell_lat"
        ]
        .max()
    )

    lon_min = float(
        group[
            "cell_lon"
        ]
        .min()
    )

    lon_max = float(
        group[
            "cell_lon"
        ]
        .max()
    )


    north = (
        lat_max
        +
        HALF_GRID
    )

    south = (
        lat_min
        -
        HALF_GRID
    )

    west = (
        lon_min
        -
        HALF_GRID
    )

    east = (
        lon_max
        +
        HALF_GRID
    )


    return {

        "region_id":
            region_id,

        "label":
            REGION_LABELS[
                region_id
            ],

        "required_cells":
            int(
                len(
                    group
                )
            ),

        "cell_lat_min":
            rounded_coordinate(
                lat_min
            ),

        "cell_lat_max":
            rounded_coordinate(
                lat_max
            ),

        "cell_lon_min":
            rounded_coordinate(
                lon_min
            ),

        "cell_lon_max":
            rounded_coordinate(
                lon_max
            ),

        "north":
            rounded_coordinate(
                north
            ),

        "west":
            rounded_coordinate(
                west
            ),

        "south":
            rounded_coordinate(
                south
            ),

        "east":
            rounded_coordinate(
                east
            ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2 OPTIMIZED ACQUISITION PLAN")
    print("=" * 80)


    # --------------------------------------------------------
    # INPUT EXISTENCE
    # --------------------------------------------------------

    if not CELLS_FILE.exists():

        raise FileNotFoundError(
            "Required ERA5 cell file does not exist:\n"
            f"{CELLS_FILE}\n\n"
            "Run Step 03 first."
        )


    # --------------------------------------------------------
    # LOAD FROZEN ERA5 CELLS
    # --------------------------------------------------------

    cells = pd.read_parquet(
        CELLS_FILE
    )


    required_columns = {

        "cell_lat",
        "cell_lon",

    }


    missing_columns = (
        required_columns
        -
        set(
            cells.columns
        )
    )


    if missing_columns:

        raise RuntimeError(
            "Required ERA5-cell file is missing columns: "
            f"{sorted(missing_columns)}"
        )


    cells = (
        cells[
            [
                "cell_lat",
                "cell_lon",
            ]
        ]
        .copy()
    )


    cells[
        "cell_lat"
    ] = pd.to_numeric(
        cells[
            "cell_lat"
        ],
        errors="raise",
    )


    cells[
        "cell_lon"
    ] = pd.to_numeric(
        cells[
            "cell_lon"
        ],
        errors="raise",
    )


    # --------------------------------------------------------
    # INPUT QA
    # --------------------------------------------------------

    duplicate_input_cells = int(
        cells
        .duplicated(
            [
                "cell_lat",
                "cell_lon",
            ]
        )
        .sum()
    )


    if duplicate_input_cells != 0:

        raise RuntimeError(
            "Frozen required-cell input contains "
            f"{duplicate_input_cells} duplicate cells."
        )


    cell_count = len(
        cells
    )


    print(
        "\nTOTAL REQUIRED ERA5 CELLS:",
        cell_count,
    )


    if cell_count != EXPECTED_REQUIRED_CELLS:

        raise RuntimeError(
            f"Expected {EXPECTED_REQUIRED_CELLS} ERA5 cells "
            f"but found {cell_count}."
        )


    # --------------------------------------------------------
    # ASSIGN EVERY CELL
    # --------------------------------------------------------

    cells[
        "region_id"
    ] = [

        classify_region(
            float(latitude),
            float(longitude),
        )

        for (
            latitude,
            longitude
        )
        in zip(
            cells[
                "cell_lat"
            ],
            cells[
                "cell_lon"
            ],
        )
    ]


    # --------------------------------------------------------
    # ASSIGNMENT QA
    # --------------------------------------------------------

    missing_region_count = int(
        cells[
            "region_id"
        ]
        .isna()
        .sum()
    )


    if missing_region_count != 0:

        raise RuntimeError(
            f"{missing_region_count} ERA5 cells "
            "were not assigned to a region."
        )


    duplicate_assignments = int(
        cells
        .duplicated(
            [
                "cell_lat",
                "cell_lon",
            ]
        )
        .sum()
    )


    if duplicate_assignments != 0:

        raise RuntimeError(
            f"{duplicate_assignments} ERA5 cells "
            "have duplicate regional assignments."
        )


    assigned_count = len(
        cells
    )


    if assigned_count != cell_count:

        raise RuntimeError(
            "Regional assignment changed the number "
            "of required ERA5 cells."
        )


    # --------------------------------------------------------
    # BUILD REGIONAL BOUNDING BOXES
    # --------------------------------------------------------

    region_records = []


    for region_id in sorted(
        cells[
            "region_id"
        ]
        .unique()
    ):

        group = (
            cells[
                cells[
                    "region_id"
                ]
                ==
                region_id
            ]
            .copy()
        )


        if group.empty:

            continue


        record = build_region_record(
            region_id,
            group,
        )


        region_records.append(
            record
        )


    region_count = len(
        region_records
    )


    # --------------------------------------------------------
    # VERIFY REGION CELL COUNTS
    # --------------------------------------------------------

    region_cell_total = sum(

        region[
            "required_cells"
        ]

        for region
        in region_records

    )


    if region_cell_total != EXPECTED_REQUIRED_CELLS:

        raise RuntimeError(
            "Regional cell total does not equal "
            f"{EXPECTED_REQUIRED_CELLS}."
        )


    # --------------------------------------------------------
    # REQUEST COUNTS
    # --------------------------------------------------------

    year_count = (
        END_YEAR
        -
        START_YEAR
        +
        1
    )


    pilot_requests_per_dataset = (

        len(
            PILOT_YEARS
        )

        *

        len(
            MONTHS
        )

        *

        region_count

    )


    full_requests_per_dataset = (

        year_count

        *

        len(
            MONTHS
        )

        *

        region_count

    )


    pilot_total = (
        pilot_requests_per_dataset
        *
        2
    )


    full_total = (
        full_requests_per_dataset
        *
        2
    )


    # --------------------------------------------------------
    # WRITE CELL ASSIGNMENTS
    # --------------------------------------------------------

    cells = cells.sort_values(
        [
            "region_id",
            "cell_lat",
            "cell_lon",
        ]
    )


    cells.to_parquet(
        OUTPUT_ASSIGNMENTS,
        index=False,
    )


    # --------------------------------------------------------
    # BUILD PLAN
    # --------------------------------------------------------

    plan = {

        "project":
            "ORBIDENSE Phase 2 Long-Term European Urban Heat",

        "scope":
            "Europe Scope V2",

        "strategy_version":
            "optimized_regions_v2",

        "analysis_period": {

            "start_year":
                START_YEAR,

            "end_year":
                END_YEAR,

            "year_count":
                year_count,

        },

        "baseline_period": {

            "start_year":
                1991,

            "end_year":
                2020,

        },

        "season":
            "JJA",

        "months":
            MONTHS,

        "pilot_years":
            PILOT_YEARS,

        "required_era5_cells":
            int(
                cell_count
            ),

        "region_count":
            region_count,

        "regional_method":
            (
                "Required ERA5 cells are assigned deterministically "
                "to exhaustive latitude-longitude bands. Regional "
                "bounding boxes are then calculated directly from "
                "the assigned required cells."
            ),

        "regions":
            region_records,

        "request_counts": {

            "pilot_per_dataset":
                pilot_requests_per_dataset,

            "pilot_utci_plus_t2m":
                pilot_total,

            "full_per_dataset":
                full_requests_per_dataset,

            "full_utci_plus_t2m":
                full_total,

        },

        "frozen_cell_constraint":
            (
                "Downloaded regional fields will be reduced after "
                "acquisition to the authoritative frozen set of "
                "1,848 Scope V2 ERA5 grid cells."
            ),

        "spatial_interpretation":
            (
                "Regional acquisition boxes are download containers "
                "only. Scientific spatial aggregation remains defined "
                "by the frozen city-to-ERA5 area weights."
            ),
    }


    with OUTPUT_PLAN.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            plan,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # --------------------------------------------------------
    # REPORT
    # --------------------------------------------------------

    print("\nREGIONAL ASSIGNMENTS")
    print("-" * 80)


    for region in region_records:

        print(
            f"{region['region_id']} | "
            f"{region['label']} | "
            f"CELLS: {region['required_cells']}"
        )

        print(
            "    AREA:",
            [
                region[
                    "north"
                ],
                region[
                    "west"
                ],
                region[
                    "south"
                ],
                region[
                    "east"
                ],
            ],
        )


    print("\nASSIGNMENT QA")
    print("-" * 80)

    print(
        "INPUT CELLS:",
        cell_count,
    )

    print(
        "ASSIGNED CELLS:",
        assigned_count,
    )

    print(
        "REGIONAL CELL TOTAL:",
        region_cell_total,
    )

    print(
        "UNASSIGNED CELLS:",
        missing_region_count,
    )

    print(
        "DUPLICATE CELLS:",
        duplicate_assignments,
    )


    print("\nREQUEST PLAN")
    print("-" * 80)

    print(
        "REGIONS:",
        region_count,
    )

    print(
        "PILOT YEARS:",
        PILOT_YEARS,
    )

    print(
        "MONTHS:",
        MONTHS,
    )

    print(
        "PILOT REQUESTS PER DATASET:",
        pilot_requests_per_dataset,
    )

    print(
        "PILOT UTCI + T2M REQUESTS:",
        pilot_total,
    )

    print(
        "FULL REQUESTS PER DATASET:",
        full_requests_per_dataset,
    )

    print(
        "FULL UTCI + T2M REQUESTS:",
        full_total,
    )


    print("\nOUTPUT PLAN")
    print("-" * 80)

    print(
        OUTPUT_PLAN
    )


    print("\nCELL ASSIGNMENT OUTPUT")
    print("-" * 80)

    print(
        OUTPUT_ASSIGNMENTS
    )


    print("\n" + "=" * 80)
    print("PHASE 2 OPTIMIZED ACQUISITION PLAN: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()