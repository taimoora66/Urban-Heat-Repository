from pathlib import Path
import json
import time
import zipfile
from datetime import datetime, timezone

import cdsapi


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 17
#
# RESUMABLE ERA5-HEAT UTCI PILOT DOWNLOADER
#
# Features:
# - 72 monthly regional requests
# - skip already valid archives
# - .part temporary downloads
# - retries
# - ZIP integrity validation
# - expected daily NetCDF count validation
# - atomic progress log
# - safe to rerun after interruption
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

MANIFEST_FILE = (
    PHASE2_ROOT
    / "requests"
    / "utci"
    / "pilot"
    / "utci_pilot_manifest.json"
)

LOG_FILE = (
    PHASE2_ROOT
    / "metadata"
    / "utci_pilot_download_log.json"
)


# ============================================================
# SETTINGS
# ============================================================

EXPECTED_REQUESTS = 72

MAX_RETRIES = 3

RETRY_SECONDS = 20

MIN_ARCHIVE_BYTES = 1000


# ============================================================
# HELPERS
# ============================================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def load_json(
    path,
):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def save_json_atomic(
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
            ensure_ascii=False,
        )


    temporary.replace(
        path
    )


def validate_utci_archive(
    path,
    expected_daily_files,
):

    if not path.exists():

        return (
            False,
            "file_missing",
            0,
        )


    if path.stat().st_size < MIN_ARCHIVE_BYTES:

        return (
            False,
            "file_too_small",
            0,
        )


    if not zipfile.is_zipfile(
        path
    ):

        return (
            False,
            "not_zip",
            0,
        )


    try:

        with zipfile.ZipFile(
            path,
            "r",
        ) as archive:

            bad_member = archive.testzip()


            if bad_member is not None:

                return (
                    False,
                    f"corrupt_member:{bad_member}",
                    0,
                )


            members = archive.namelist()


            netcdf_members = [

                member

                for member
                in members

                if member.lower().endswith(
                    ".nc"
                )

            ]


            if len(
                netcdf_members
            ) != expected_daily_files:

                return (
                    False,
                    (
                        f"wrong_netcdf_count:"
                        f"{len(netcdf_members)}"
                    ),
                    len(
                        netcdf_members
                    ),
                )


            return (
                True,
                "ok",
                len(
                    netcdf_members
                ),
            )


    except Exception as error:

        return (
            False,
            repr(
                error
            ),
            0,
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 17 - DOWNLOAD ERA5-HEAT UTCI PILOT")
    print("=" * 80)


    # --------------------------------------------------------
    # MANIFEST
    # --------------------------------------------------------

    if not MANIFEST_FILE.exists():

        raise FileNotFoundError(
            f"Run Step 16 first:\n{MANIFEST_FILE}"
        )


    manifest = load_json(
        MANIFEST_FILE
    )


    if len(
        manifest
    ) != EXPECTED_REQUESTS:

        raise RuntimeError(
            f"Expected {EXPECTED_REQUESTS} requests "
            f"but found {len(manifest)}."
        )


    print("\nMANIFEST")
    print("-" * 80)

    print(
        MANIFEST_FILE
    )

    print(
        "REQUESTS:",
        len(
            manifest
        ),
    )


    # --------------------------------------------------------
    # CLIENT
    # --------------------------------------------------------

    print("\nINITIALISING CDS CLIENT...")
    print("-" * 80)

    client = cdsapi.Client()

    print(
        "CDS CLIENT: PASS"
    )


    # --------------------------------------------------------
    # RUN LOG
    # --------------------------------------------------------

    log = {

        "project":
            "ORBIDENSE Phase 2",

        "dataset":
            "ERA5-HEAT UTCI",

        "manifest":
            str(
                MANIFEST_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),

        "started_utc":
            utc_now(),

        "total_requests":
            len(
                manifest
            ),

        "completed":
            0,

        "skipped_existing":
            0,

        "failed":
            0,

        "records":
            [],
    }


    # --------------------------------------------------------
    # REQUEST LOOP
    # --------------------------------------------------------

    for index, item in enumerate(
        manifest,
        start=1,
    ):

        request_id = item[
            "request_id"
        ]

        dataset = item[
            "dataset"
        ]

        request = item[
            "request"
        ]

        expected_daily_files = int(
            item[
                "expected_daily_files"
            ]
        )


        target = (
            PROJECT_ROOT
            / item[
                "target"
            ]
        )


        target.parent.mkdir(
            parents=True,
            exist_ok=True,
        )


        partial = target.with_suffix(
            target.suffix
            +
            ".part"
        )


        print("\n" + "=" * 80)

        print(
            f"REQUEST {index}/{len(manifest)}"
        )

        print("-" * 80)

        print(
            "REQUEST ID:",
            request_id,
        )

        print(
            "YEAR:",
            item[
                "year"
            ],
        )

        print(
            "MONTH:",
            f"{item['month']:02d}",
        )

        print(
            "REGION:",
            item[
                "region_id"
            ],
            "|",
            item[
                "region_label"
            ],
        )

        print(
            "EXPECTED DAILY NETCDF:",
            expected_daily_files,
        )

        print(
            "TARGET:",
            target,
        )


        # ----------------------------------------------------
        # VALID EXISTING ARCHIVE
        # ----------------------------------------------------

        (
            existing_valid,
            existing_reason,
            existing_nc_count,
        ) = validate_utci_archive(
            target,
            expected_daily_files,
        )


        if existing_valid:

            size = target.stat().st_size


            print(
                "\nSTATUS: SKIP - VALID ARCHIVE EXISTS"
            )

            print(
                "SIZE:",
                size,
                "bytes",
            )

            print(
                "NETCDF MEMBERS:",
                existing_nc_count,
            )


            log[
                "skipped_existing"
            ] += 1


            log[
                "records"
            ].append(
                {

                    "request_id":
                        request_id,

                    "status":
                        "skipped_existing",

                    "year":
                        item[
                            "year"
                        ],

                    "month":
                        item[
                            "month"
                        ],

                    "region_id":
                        item[
                            "region_id"
                        ],

                    "target":
                        str(
                            target.relative_to(
                                PROJECT_ROOT
                            )
                        ),

                    "size_bytes":
                        size,

                    "netcdf_members":
                        existing_nc_count,

                    "timestamp_utc":
                        utc_now(),
                }
            )


            save_json_atomic(
                LOG_FILE,
                log,
            )


            continue


        elif target.exists():

            print(
                "\nExisting target is invalid:"
            )

            print(
                existing_reason
            )

            print(
                "Deleting invalid target."
            )

            target.unlink()


        # ----------------------------------------------------
        # REMOVE STALE PARTIAL
        # ----------------------------------------------------

        if partial.exists():

            print(
                "\nRemoving stale partial file:"
            )

            print(
                partial
            )

            partial.unlink()


        # ----------------------------------------------------
        # DOWNLOAD
        # ----------------------------------------------------

        success = False

        last_error = None

        final_nc_count = 0


        for attempt in range(
            1,
            MAX_RETRIES + 1,
        ):

            print(
                f"\nATTEMPT {attempt}/{MAX_RETRIES}"
            )


            try:

                client.retrieve(
                    dataset,
                    request,
                    str(
                        partial
                    ),
                )


                (
                    archive_valid,
                    archive_reason,
                    nc_count,
                ) = validate_utci_archive(
                    partial,
                    expected_daily_files,
                )


                if not archive_valid:

                    raise RuntimeError(
                        "Downloaded UTCI archive failed QA: "
                        f"{archive_reason}"
                    )


                partial.replace(
                    target
                )


                final_nc_count = nc_count

                success = True


                print(
                    "\nDOWNLOAD + ARCHIVE QA: PASS"
                )

                print(
                    "SIZE:",
                    target.stat().st_size,
                    "bytes",
                )

                print(
                    "NETCDF MEMBERS:",
                    final_nc_count,
                )


                break


            except Exception as error:

                last_error = repr(
                    error
                )


                print(
                    "\nATTEMPT FAILED:"
                )

                print(
                    last_error
                )


                if partial.exists():

                    partial.unlink()


                if attempt < MAX_RETRIES:

                    print(
                        f"\nWAITING {RETRY_SECONDS} SECONDS..."
                    )

                    time.sleep(
                        RETRY_SECONDS
                    )


        # ----------------------------------------------------
        # LOG
        # ----------------------------------------------------

        if success:

            log[
                "completed"
            ] += 1


            log[
                "records"
            ].append(
                {

                    "request_id":
                        request_id,

                    "status":
                        "completed",

                    "year":
                        item[
                            "year"
                        ],

                    "month":
                        item[
                            "month"
                        ],

                    "region_id":
                        item[
                            "region_id"
                        ],

                    "target":
                        str(
                            target.relative_to(
                                PROJECT_ROOT
                            )
                        ),

                    "size_bytes":
                        target.stat().st_size,

                    "netcdf_members":
                        final_nc_count,

                    "timestamp_utc":
                        utc_now(),
                }
            )


        else:

            log[
                "failed"
            ] += 1


            log[
                "records"
            ].append(
                {

                    "request_id":
                        request_id,

                    "status":
                        "failed",

                    "year":
                        item[
                            "year"
                        ],

                    "month":
                        item[
                            "month"
                        ],

                    "region_id":
                        item[
                            "region_id"
                        ],

                    "target":
                        str(
                            target.relative_to(
                                PROJECT_ROOT
                            )
                        ),

                    "error":
                        last_error,

                    "timestamp_utc":
                        utc_now(),
                }
            )


            print(
                "\nSTATUS: FAILED AFTER ALL RETRIES"
            )


        save_json_atomic(
            LOG_FILE,
            log,
        )


        print("\nRUNNING TOTALS")
        print("-" * 80)

        print(
            "COMPLETED:",
            log[
                "completed"
            ],
        )

        print(
            "SKIPPED:",
            log[
                "skipped_existing"
            ],
        )

        print(
            "FAILED:",
            log[
                "failed"
            ],
        )


    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    log[
        "finished_utc"
    ] = utc_now()


    log[
        "successful_or_existing"
    ] = (

        log[
            "completed"
        ]

        +

        log[
            "skipped_existing"
        ]

    )


    save_json_atomic(
        LOG_FILE,
        log,
    )


    print("\n" + "=" * 80)
    print("UTCI PILOT DOWNLOAD SUMMARY")
    print("=" * 80)

    print(
        "TOTAL REQUESTS:",
        log[
            "total_requests"
        ],
    )

    print(
        "COMPLETED THIS RUN:",
        log[
            "completed"
        ],
    )

    print(
        "SKIPPED EXISTING:",
        log[
            "skipped_existing"
        ],
    )

    print(
        "FAILED:",
        log[
            "failed"
        ],
    )

    print(
        "SUCCESSFUL / EXISTING:",
        log[
            "successful_or_existing"
        ],
    )


    print("\nLOG:")
    print(
        LOG_FILE
    )


    if log[
        "failed"
    ] != 0:

        print("\n" + "=" * 80)
        print("UTCI PILOT DOWNLOAD: INCOMPLETE")
        print("=" * 80)

        raise RuntimeError(
            "One or more UTCI requests failed. "
            "Rerun this script to retry missing archives."
        )


    if (
        log[
            "successful_or_existing"
        ]
        !=
        EXPECTED_REQUESTS
    ):

        raise RuntimeError(
            "Final successful UTCI archive count "
            f"does not equal {EXPECTED_REQUESTS}."
        )


    print("\n" + "=" * 80)
    print("UTCI PILOT DOWNLOAD: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()