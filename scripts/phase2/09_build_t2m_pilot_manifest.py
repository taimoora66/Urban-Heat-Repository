from pathlib import Path
import json
from calendar import monthrange

import pandas as pd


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
    / "t2m"
    / "pilot"
)

RAW_DIR = (
    PHASE2_ROOT
    / "raw"
    / "t2m"
    / "pilot"
)

PLAN_FILE = (
    CONFIG_DIR
    / "phase2_optimized_acquisition_plan.json"
)

OUTPUT_MANIFEST = (
    REQUEST_DIR
    / "t2m_pilot_manifest.json"
)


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


def build_times():

    return [
        f"{hour:02d}:00"
        for hour in range(24)
    ]


def build_days(
    year,
    month,
):

    number_of_days = monthrange(
        year,
        month,
    )[1]

    return [
        f"{day:02d}"
        for day in range(
            1,
            number_of_days + 1,
        )
    ]


def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 09 — BUILD T2M PILOT MANIFEST")
    print("=" * 80)


    if not PLAN_FILE.exists():

        raise FileNotFoundError(
            f"Missing optimized acquisition plan:\n{PLAN_FILE}"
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


    regions = plan[
        "regions"
    ]


    if not regions:

        raise RuntimeError(
            "No acquisition regions found in optimized plan."
        )


    manifest = []


    request_number = 0


    for year in PILOT_YEARS:

        for month in MONTHS:

            days = build_days(
                year,
                month,
            )


            for region in regions:

                request_number += 1


                region_id = region[
                    "region_id"
                ]


                filename = (
                    f"era5_t2m_"
                    f"{year}_"
                    f"{month:02d}_"
                    f"{region_id}.nc"
                )


                output_file = (
                    RAW_DIR
                    / filename
                )


                request = {

                    "product_type": [
                        "reanalysis"
                    ],

                    "variable": [
                        "2m_temperature"
                    ],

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

                    "time":
                        build_times(),

                    "data_format":
                        "netcdf",

                    "download_format":
                        "unarchived",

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
                            (
                                f"T2M_"
                                f"{request_number:04d}"
                            ),

                        "dataset":
                            "reanalysis-era5-single-levels",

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

                        "target":
                            str(
                                output_file.relative_to(
                                    PROJECT_ROOT
                                )
                            ),

                        "request":
                            request,

                        "status":
                            "pending",
                    }
                )


    with OUTPUT_MANIFEST.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            manifest,
            file,
            indent=2,
        )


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


    expected_requests = (
        len(
            PILOT_YEARS
        )
        *
        len(
            MONTHS
        )
        *
        len(
            regions
        )
    )


    if len(
        manifest
    ) != expected_requests:

        raise RuntimeError(
            "Pilot request count is inconsistent."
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
    print("T2M PILOT MANIFEST BUILD: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()