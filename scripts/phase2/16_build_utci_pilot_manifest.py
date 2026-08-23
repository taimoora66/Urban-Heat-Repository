from pathlib import Path
import json
from calendar import monthrange


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 16
#
# BUILD ERA5-HEAT UTCI PILOT MANIFEST
#
# Pilot:
# 1991 / 2005 / 2020
# JJA
# 8 acquisition regions
#
# Expected:
# 3 years × 3 months × 8 regions = 72 requests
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

PLAN_FILE = (
    PHASE2_ROOT
    / "config"
    / "phase2_optimized_acquisition_plan.json"
)

REQUEST_DIR = (
    PHASE2_ROOT
    / "requests"
    / "utci"
    / "pilot"
)

RAW_DIR = (
    PHASE2_ROOT
    / "raw"
    / "utci"
    / "pilot"
)

OUTPUT_MANIFEST = (
    REQUEST_DIR
    / "utci_pilot_manifest.json"
)


# ============================================================
# PILOT SCOPE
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

EXPECTED_REQUESTS = 72


# ============================================================
# HELPERS
# ============================================================

def build_days(
    year,
    month,
):

    day_count = monthrange(
        year,
        month,
    )[1]

    return [
        f"{day:02d}"
        for day in range(
            1,
            day_count + 1,
        )
    ]


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 16 - BUILD UTCI PILOT MANIFEST")
    print("=" * 80)


    if not PLAN_FILE.exists():

        raise FileNotFoundError(
            f"Optimized acquisition plan missing:\n{PLAN_FILE}"
        )


    REQUEST_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RAW_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    with PLAN_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        plan = json.load(
            file
        )


    regions = plan.get(
        "regions",
        []
    )


    if len(
        regions
    ) != 8:

        raise RuntimeError(
            f"Expected 8 acquisition regions but found "
            f"{len(regions)}."
        )


    manifest = []

    request_counter = 0


    for year in PILOT_YEARS:

        for month in MONTHS:

            days = build_days(
                year,
                month,
            )


            for region in regions:

                request_counter += 1


                region_id = region[
                    "region_id"
                ]


                filename = (
                    f"era5_heat_utci_"
                    f"{year}_"
                    f"{month:02d}_"
                    f"{region_id}.download"
                )


                target = (
                    RAW_DIR
                    / filename
                )


                request = {

                    "variable": [
                        "universal_thermal_climate_index"
                    ],

                    "version":
                        "1_1",

                    "product_type":
                        "consolidated_dataset",

                    "year": [
                        str(
                            year
                        )
                    ],

                    "month": [
                        f"{month:02d}"
                    ],

                    "day":
                        days,

                    "area": [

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
                }


                manifest.append(
                    {

                        "request_id":
                            f"UTCI_{request_counter:04d}",

                        "dataset":
                            "derived-utci-historical",

                        "year":
                            year,

                        "month":
                            month,

                        "region_id":
                            region_id,

                        "region_label":
                            region[
                                "label"
                            ],

                        "required_cells":
                            region[
                                "required_cells"
                            ],

                        "expected_daily_files":
                            len(
                                days
                            ),

                        "target":
                            str(
                                target.relative_to(
                                    PROJECT_ROOT
                                )
                            ),

                        "request":
                            request,

                        "status":
                            "pending",
                    }
                )


    # --------------------------------------------------------
    # QA
    # --------------------------------------------------------

    if len(
        manifest
    ) != EXPECTED_REQUESTS:

        raise RuntimeError(
            f"Expected {EXPECTED_REQUESTS} UTCI pilot "
            f"requests but built {len(manifest)}."
        )


    ids = [
        row[
            "request_id"
        ]
        for row in manifest
    ]


    if len(
        ids
    ) != len(
        set(
            ids
        )
    ):

        raise RuntimeError(
            "Duplicate request IDs detected."
        )


    targets = [
        row[
            "target"
        ]
        for row in manifest
    ]


    if len(
        targets
    ) != len(
        set(
            targets
        )
    ):

        raise RuntimeError(
            "Duplicate target paths detected."
        )


    # --------------------------------------------------------
    # WRITE
    # --------------------------------------------------------

    with OUTPUT_MANIFEST.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
            ensure_ascii=False,
        )


    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\nMANIFEST SUMMARY")
    print("-" * 80)

    print(
        "PILOT YEARS:",
        PILOT_YEARS,
    )

    print(
        "MONTHS:",
        MONTHS,
    )

    print(
        "REGIONS:",
        len(
            regions
        ),
    )

    print(
        "TOTAL REQUESTS:",
        len(
            manifest
        ),
    )


    print("\nFIRST REQUEST")
    print("-" * 80)

    print(
        json.dumps(
            manifest[
                0
            ],
            indent=2,
        )
    )


    print("\nLAST REQUEST")
    print("-" * 80)

    print(
        json.dumps(
            manifest[
                -1
            ],
            indent=2,
        )
    )


    print("\nOUTPUT")
    print("-" * 80)

    print(
        OUTPUT_MANIFEST
    )


    print("\n" + "=" * 80)
    print("UTCI PILOT MANIFEST BUILD: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()