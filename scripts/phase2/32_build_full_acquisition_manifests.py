from pathlib import Path
from datetime import datetime, timezone
import json
import zipfile

import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 32
#
# BUILD FULL 1991-2025 ACQUISITION MANIFESTS
#
# IMPORTANT
# ------------------------------------------------------------
# This step DOES NOT download anything.
#
# It creates authoritative manifests for:
#
#   ERA5 T2m
#   ERA5-HEAT UTCI
#
# Scope is read from the frozen Step-31 protocol.
# Existing pilot files are detected and marked COMPLETE.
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

REQUEST_DIR = (
    PHASE2_ROOT
    / "requests"
    / "full"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)


PROTOCOL_FILE = (
    CONFIG_DIR
    / "phase2_full_study_protocol.json"
)

REGION_PLAN_FILE = (
    CONFIG_DIR
    / "phase2_optimized_acquisition_plan.json"
)

REGION_CELL_FILE = (
    CONFIG_DIR
    / "phase2_required_cells_by_region.parquet"
)


T2M_RAW_ROOT = (
    PHASE2_ROOT
    / "raw"
    / "t2m"
)

UTCI_RAW_ROOT = (
    PHASE2_ROOT
    / "raw"
    / "utci"
)


T2M_MANIFEST_JSON = (
    REQUEST_DIR
    / "t2m_full_manifest.json"
)

UTCI_MANIFEST_JSON = (
    REQUEST_DIR
    / "utci_full_manifest.json"
)

T2M_MANIFEST_PARQUET = (
    REQUEST_DIR
    / "t2m_full_manifest.parquet"
)

UTCI_MANIFEST_PARQUET = (
    REQUEST_DIR
    / "utci_full_manifest.parquet"
)

SUMMARY_JSON = (
    VALIDATION_DIR
    / "phase2_full_acquisition_manifest_summary.json"
)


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
    ) as file:

        return json.load(file)


def write_json(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            payload,
            file,
            indent=2,
            ensure_ascii=False,
        )


def month_days(
    year,
    month,
):

    return int(
        pd.Period(
            f"{year}-{month:02d}"
        ).days_in_month
    )


def expected_month_hours(
    year,
    month,
):

    return (
        month_days(
            year,
            month,
        )
        *
        24
    )


def detect_t2m_existing(
    year,
    month,
    region_id,
):

    candidates = [

        T2M_RAW_ROOT
        / "pilot"
        / f"era5_t2m_{year}_{month:02d}_{region_id}.nc",

        T2M_RAW_ROOT
        / "full"
        / f"era5_t2m_{year}_{month:02d}_{region_id}.nc",

    ]


    for path in candidates:

        if path.exists():

            return path


    return None


def detect_utci_existing(
    year,
    month,
    region_id,
):

    candidates = [

        UTCI_RAW_ROOT
        / "pilot"
        / (
            f"era5_heat_utci_"
            f"{year}_{month:02d}_{region_id}.download"
        ),

        UTCI_RAW_ROOT
        / "full"
        / (
            f"era5_heat_utci_"
            f"{year}_{month:02d}_{region_id}.download"
        ),

    ]


    for path in candidates:

        if path.exists():

            return path


    return None


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 32 — BUILD FULL ACQUISITION MANIFESTS"
    )


    # --------------------------------------------------------
    # REQUIRED FILES
    # --------------------------------------------------------

    for path in [

        PROTOCOL_FILE,
        REGION_PLAN_FILE,
        REGION_CELL_FILE,

    ]:

        if not path.exists():

            raise FileNotFoundError(
                path
            )


    protocol = read_json(
        PROTOCOL_FILE
    )


    region_plan = read_json(
        REGION_PLAN_FILE
    )


    region_cells = pd.read_parquet(
        REGION_CELL_FILE
    )


    # --------------------------------------------------------
    # READ FROZEN SCOPE
    # --------------------------------------------------------

    scope = protocol[
        "study_scope"
    ]


    years = [

        int(year)

        for year
        in scope[
            "years"
        ]

    ]


    months = [

        int(month)

        for month
        in scope[
            "months"
        ]

    ]


    if len(
        years
    ) != 35:

        raise RuntimeError(
            f"Expected 35 years, found {len(years)}."
        )


    if years[
        0
    ] != 1991 or years[
        -1
    ] != 2025:

        raise RuntimeError(
            "Frozen study period is not 1991-2025."
        )


    if months != [
        6,
        7,
        8,
    ]:

        raise RuntimeError(
            f"Unexpected months: {months}"
        )


    # --------------------------------------------------------
    # REGION IDS
    # --------------------------------------------------------

    region_ids = sorted(

        region_cells[
            "region_id"
        ]
        .astype(str)
        .unique()
        .tolist()

    )


    print(
        "\nYEARS:",
        f"{years[0]}-{years[-1]}",
    )

    print(
        "NUMBER OF YEARS:",
        len(
            years
        ),
    )

    print(
        "MONTHS:",
        months,
    )

    print(
        "REGIONS:",
        region_ids,
    )


    if len(
        region_ids
    ) != 8:

        raise RuntimeError(
            f"Expected 8 regions, found {len(region_ids)}."
        )


    # --------------------------------------------------------
    # MAP REGION GEOMETRY
    # --------------------------------------------------------

    region_geometry = {}


    # Optimized acquisition-plan schemas can vary slightly,
    # therefore inspect common containers.

    plan_candidates = [

        region_plan.get(
            "regions"
        ),

        region_plan.get(
            "acquisition_regions"
        ),

        region_plan.get(
            "tiles"
        ),

    ]


    plan_regions = next(

        (
            candidate

            for candidate
            in plan_candidates

            if isinstance(
                candidate,
                list,
            )
        ),

        None,

    )


    if plan_regions is None:

        raise RuntimeError(
            "Could not identify region list inside "
            "phase2_optimized_acquisition_plan.json"
        )


    for item in plan_regions:

        region_id = str(
            item.get(
                "region_id",
                item.get(
                    "tile_id",
                    "",
                ),
            )
        )


        if not region_id:

            continue


        north = item.get(
            "north"
        )

        west = item.get(
            "west"
        )

        south = item.get(
            "south"
        )

        east = item.get(
            "east"
        )


        if None in [

            north,
            west,
            south,
            east,

        ]:

            area = item.get(
                "area"
            )


            if (
                isinstance(
                    area,
                    list,
                )
                and
                len(
                    area
                )
                ==
                4
            ):

                north, west, south, east = (
                    area
                )


        if None in [

            north,
            west,
            south,
            east,

        ]:

            raise RuntimeError(
                f"Missing geographic bounds for {region_id}."
            )


        region_geometry[
            region_id
        ] = {

            "north":
                float(
                    north
                ),

            "west":
                float(
                    west
                ),

            "south":
                float(
                    south
                ),

            "east":
                float(
                    east
                ),

        }


    missing_regions = (

        set(
            region_ids
        )
        -
        set(
            region_geometry
        )

    )


    if missing_regions:

        raise RuntimeError(
            "Missing acquisition geometry for regions: "
            f"{sorted(missing_regions)}"
        )


    # ========================================================
    # BUILD T2M MANIFEST
    # ========================================================

    t2m_records = []


    request_number = 0


    for year in years:

        for month in months:

            for region_id in region_ids:

                request_number += 1


                geometry = region_geometry[
                    region_id
                ]


                existing = detect_t2m_existing(
                    year,
                    month,
                    region_id,
                )


                target = (
                    T2M_RAW_ROOT
                    / "full"
                    / (
                        f"era5_t2m_"
                        f"{year}_{month:02d}_{region_id}.nc"
                    )
                )


                t2m_records.append(
                    {

                        "request_id":
                            f"T2M_FULL_{request_number:04d}",

                        "dataset":
                            "reanalysis-era5-single-levels",

                        "variable":
                            "2m_temperature",

                        "year":
                            year,

                        "month":
                            month,

                        "region_id":
                            region_id,

                        "days":
                            month_days(
                                year,
                                month,
                            ),

                        "expected_hours":
                            expected_month_hours(
                                year,
                                month,
                            ),

                        "north":
                            geometry[
                                "north"
                            ],

                        "west":
                            geometry[
                                "west"
                            ],

                        "south":
                            geometry[
                                "south"
                            ],

                        "east":
                            geometry[
                                "east"
                            ],

                        "area":
                            [

                                geometry[
                                    "north"
                                ],

                                geometry[
                                    "west"
                                ],

                                geometry[
                                    "south"
                                ],

                                geometry[
                                    "east"
                                ],

                            ],

                        "target":
                            str(
                                target.relative_to(
                                    PROJECT_ROOT
                                )
                            ),

                        "existing_path":
                            (
                                str(
                                    existing.relative_to(
                                        PROJECT_ROOT
                                    )
                                )
                                if existing
                                else None
                            ),

                        "existing":
                            existing is not None,

                        "status":
                            (
                                "COMPLETE_EXISTING"
                                if existing
                                else
                                "PENDING"
                            ),

                    }
                )


    t2m_df = pd.DataFrame(
        t2m_records
    )


    # ========================================================
    # BUILD UTCI MANIFEST
    # ========================================================

    utci_records = []


    request_number = 0


    for year in years:

        for month in months:

            for region_id in region_ids:

                request_number += 1


                geometry = region_geometry[
                    region_id
                ]


                existing = detect_utci_existing(
                    year,
                    month,
                    region_id,
                )


                target = (
                    UTCI_RAW_ROOT
                    / "full"
                    / (
                        f"era5_heat_utci_"
                        f"{year}_{month:02d}_{region_id}.download"
                    )
                )


                utci_records.append(
                    {

                        "request_id":
                            f"UTCI_FULL_{request_number:04d}",

                        "dataset":
                            "derived-utci-historical",

                        "variable":
                            "utci",

                        "year":
                            year,

                        "month":
                            month,

                        "region_id":
                            region_id,

                        "days":
                            month_days(
                                year,
                                month,
                            ),

                        "expected_daily_members":
                            month_days(
                                year,
                                month,
                            ),

                        "north":
                            geometry[
                                "north"
                            ],

                        "west":
                            geometry[
                                "west"
                            ],

                        "south":
                            geometry[
                                "south"
                            ],

                        "east":
                            geometry[
                                "east"
                            ],

                        "area":
                            [

                                geometry[
                                    "north"
                                ],

                                geometry[
                                    "west"
                                ],

                                geometry[
                                    "south"
                                ],

                                geometry[
                                    "east"
                                ],

                            ],

                        "target":
                            str(
                                target.relative_to(
                                    PROJECT_ROOT
                                )
                            ),

                        "existing_path":
                            (
                                str(
                                    existing.relative_to(
                                        PROJECT_ROOT
                                    )
                                )
                                if existing
                                else None
                            ),

                        "existing":
                            existing is not None,

                        "status":
                            (
                                "COMPLETE_EXISTING"
                                if existing
                                else
                                "PENDING"
                            ),

                    }
                )


    utci_df = pd.DataFrame(
        utci_records
    )


    # ========================================================
    # STRUCTURAL QA
    # ========================================================

    expected_requests = (
        35
        *
        3
        *
        8
    )


    if len(
        t2m_df
    ) != expected_requests:

        raise RuntimeError(
            f"T2m manifest contains {len(t2m_df)} rows; "
            f"expected {expected_requests}."
        )


    if len(
        utci_df
    ) != expected_requests:

        raise RuntimeError(
            f"UTCI manifest contains {len(utci_df)} rows; "
            f"expected {expected_requests}."
        )


    for name, frame in [

        (
            "T2M",
            t2m_df,
        ),

        (
            "UTCI",
            utci_df,
        ),

    ]:

        duplicates = int(
            frame
            .duplicated(
                [
                    "year",
                    "month",
                    "region_id",
                ]
            )
            .sum()
        )


        if duplicates != 0:

            raise RuntimeError(
                f"{name} manifest contains "
                f"{duplicates} duplicate requests."
            )


    # --------------------------------------------------------
    # PILOT EXPECTATION
    # --------------------------------------------------------

    # Three pilot years were previously downloaded.
    # 3 years × 3 months × 8 regions = 72.

    expected_existing_pilot = (
        3
        *
        3
        *
        8
    )


    existing_t2m = int(
        t2m_df[
            "existing"
        ]
        .sum()
    )


    existing_utci = int(
        utci_df[
            "existing"
        ]
        .sum()
    )


    print("\nEXISTING DATA DETECTED")
    print("-" * 88)

    print(
        "T2M EXISTING:",
        existing_t2m,
    )

    print(
        "UTCI EXISTING:",
        existing_utci,
    )


    if existing_t2m < expected_existing_pilot:

        raise RuntimeError(
            "Fewer than 72 existing T2m pilot files "
            "were detected."
        )


    if existing_utci < expected_existing_pilot:

        raise RuntimeError(
            "Fewer than 72 existing UTCI pilot archives "
            "were detected."
        )


    # ========================================================
    # SAVE
    # ========================================================

    REQUEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    t2m_df.to_parquet(
        T2M_MANIFEST_PARQUET,
        index=False,
    )


    utci_df.to_parquet(
        UTCI_MANIFEST_PARQUET,
        index=False,
    )


    write_json(
        T2M_MANIFEST_JSON,
        t2m_records,
    )


    write_json(
        UTCI_MANIFEST_JSON,
        utci_records,
    )


    # ========================================================
    # SUMMARY
    # ========================================================

    pending_t2m = int(
        (
            t2m_df[
                "status"
            ]
            ==
            "PENDING"
        )
        .sum()
    )


    pending_utci = int(
        (
            utci_df[
                "status"
            ]
            ==
            "PENDING"
        )
        .sum()
    )


    summary = {

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "protocol":
            str(
                PROTOCOL_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),

        "study_period":
            "1991-2025",

        "years":
            35,

        "months_per_year":
            3,

        "regions":
            len(
                region_ids
            ),

        "requests_per_dataset":
            expected_requests,

        "total_manifest_requests":
            (
                len(
                    t2m_df
                )
                +
                len(
                    utci_df
                )
            ),

        "t2m": {

            "manifest_requests":
                len(
                    t2m_df
                ),

            "existing":
                existing_t2m,

            "pending":
                pending_t2m,

        },

        "utci": {

            "manifest_requests":
                len(
                    utci_df
                ),

            "existing":
                existing_utci,

            "pending":
                pending_utci,

        },

        "total_pending_downloads":
            (
                pending_t2m
                +
                pending_utci
            ),

    }


    write_json(
        SUMMARY_JSON,
        summary,
    )


    # ========================================================
    # REPORT
    # ========================================================

    banner(
        "FULL ACQUISITION MANIFEST SUMMARY"
    )


    print(
        "STUDY PERIOD:",
        "1991-2025",
    )

    print(
        "YEARS:",
        35,
    )

    print(
        "MONTHS/YEAR:",
        3,
    )

    print(
        "REGIONS:",
        len(
            region_ids
        ),
    )

    print(
        "\nREQUESTS PER DATASET:",
        expected_requests,
    )

    print(
        "TOTAL MANIFEST REQUESTS:",
        (
            2
            *
            expected_requests
        ),
    )


    print("\nT2M")
    print("-" * 88)

    print(
        "EXISTING:",
        existing_t2m,
    )

    print(
        "PENDING:",
        pending_t2m,
    )


    print("\nUTCI")
    print("-" * 88)

    print(
        "EXISTING:",
        existing_utci,
    )

    print(
        "PENDING:",
        pending_utci,
    )


    print("\nTOTAL PENDING DOWNLOADS:")
    print(
        pending_t2m
        +
        pending_utci
    )


    print("\nT2M MANIFEST:")
    print(
        T2M_MANIFEST_PARQUET
    )


    print("\nUTCI MANIFEST:")
    print(
        UTCI_MANIFEST_PARQUET
    )


    print("\nSUMMARY:")
    print(
        SUMMARY_JSON
    )


    banner(
        "STEP 32 — PASS"
    )


if __name__ == "__main__":

    main()