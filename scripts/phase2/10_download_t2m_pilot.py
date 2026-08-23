from pathlib import Path
import json
import time
from datetime import datetime, timezone

import cdsapi


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 10
#
# RESUMABLE ERA5 T2M PILOT DOWNLOADER
#
# Features:
# - reads frozen 72-request manifest
# - skips already completed files
# - downloads to .part first
# - retries failed requests
# - removes stale partial files
# - writes progress log after every request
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
    / "t2m"
    / "pilot"
    / "t2m_pilot_manifest.json"
)

LOG_FILE = (
    PHASE2_ROOT
    / "metadata"
    / "t2m_pilot_download_log.json"
)


# ============================================================
# SETTINGS
# ============================================================

EXPECTED_REQUESTS = 72

MAX_RETRIES = 3

RETRY_SECONDS = 20

MIN_VALID_FILE_BYTES = 1000


# ============================================================
# HELPERS
# ============================================================

def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def load_json(path: Path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(
            file
        )


def save_json_atomic(
    path: Path,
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
            ensure_ascii=False,
        )

    temporary.replace(
        path
    )


def valid_existing_file(path: Path):

    return (
        path.exists()
        and
        path.is_file()
        and
        path.stat().st_size >= MIN_VALID_FILE_BYTES
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 10 — DOWNLOAD ERA5 T2M PILOT")
    print("=" * 80)


    # --------------------------------------------------------
    # MANIFEST
    # --------------------------------------------------------

    if not MANIFEST_FILE.exists():

        raise FileNotFoundError(
            f"Pilot manifest not found:\n{MANIFEST_FILE}\n\n"
            "Run Step 09 first."
        )


    manifest = load_json(
        MANIFEST_FILE
    )


    if len(manifest) != EXPECTED_REQUESTS:

        raise RuntimeError(
            f"Expected {EXPECTED_REQUESTS} pilot requests "
            f"but found {len(manifest)}."
        )


    print("\nMANIFEST")
    print("-" * 80)

    print(
        MANIFEST_FILE
    )

    print(
        "REQUESTS:",
        len(manifest),
    )


    # --------------------------------------------------------
    # CDS CLIENT
    # --------------------------------------------------------

    print("\nINITIALISING CDS CLIENT...")
    print("-" * 80)

    client = cdsapi.Client()

    print(
        "CDS CLIENT: PASS"
    )


    # --------------------------------------------------------
    # LOG
    # --------------------------------------------------------

    log = {

        "project":
            "ORBIDENSE Phase 2",

        "dataset":
            "ERA5 2m temperature",

        "manifest":
            str(
                MANIFEST_FILE.relative_to(
                    PROJECT_ROOT
                )
            ),

        "started_utc":
            utc_now(),

        "total_requests":
            len(manifest),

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
    # LOOP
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
            target.suffix + ".part"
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
            "REQUIRED CELLS:",
            item[
                "required_cells"
            ],
        )

        print(
            "TARGET:",
            target,
        )


        # ----------------------------------------------------
        # SKIP COMPLETED FILES
        # ----------------------------------------------------

        if valid_existing_file(
            target
        ):

            size = target.stat().st_size

            print(
                "\nSTATUS: SKIP — VALID FILE ALREADY EXISTS"
            )

            print(
                "SIZE:",
                size,
                "bytes",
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

                    "timestamp_utc":
                        utc_now(),
                }
            )


            save_json_atomic(
                LOG_FILE,
                log,
            )

            continue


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
        # DOWNLOAD WITH RETRIES
        # ----------------------------------------------------

        success = False

        last_error = None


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


                if not partial.exists():

                    raise RuntimeError(
                        "CDS reported completion but no "
                        "downloaded file was created."
                    )


                file_size = (
                    partial.stat().st_size
                )


                if (
                    file_size <
                    MIN_VALID_FILE_BYTES
                ):

                    raise RuntimeError(
                        "Downloaded file is unexpectedly small: "
                        f"{file_size} bytes."
                    )


                partial.replace(
                    target
                )


                success = True

                print(
                    "\nDOWNLOAD: PASS"
                )

                print(
                    "SIZE:",
                    target.stat().st_size,
                    "bytes",
                )

                break


            except Exception as error:

                last_error = repr(
                    error
                )


                print(
                    "\nATTEMPT FAILED"
                )

                print(
                    last_error
                )


                if partial.exists():

                    partial.unlink()


                if (
                    attempt <
                    MAX_RETRIES
                ):

                    print(
                        f"\nWAITING {RETRY_SECONDS} SECONDS "
                        "BEFORE RETRY..."
                    )

                    time.sleep(
                        RETRY_SECONDS
                    )


        # ----------------------------------------------------
        # LOG RESULT
        # ----------------------------------------------------

        if success:

            size = (
                target.stat().st_size
            )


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
                        size,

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


        # ----------------------------------------------------
        # WRITE PROGRESS AFTER EVERY REQUEST
        # ----------------------------------------------------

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
    # FINALISE LOG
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


    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 80)
    print("T2M PILOT DOWNLOAD SUMMARY")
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


    if (
        log[
            "failed"
        ] != 0
    ):

        print("\n" + "=" * 80)
        print("T2M PILOT DOWNLOAD: INCOMPLETE")
        print("=" * 80)

        raise RuntimeError(
            "One or more pilot requests failed. "
            "Rerun this script to retry missing files."
        )


    if (
        log[
            "successful_or_existing"
        ]
        !=
        EXPECTED_REQUESTS
    ):

        raise RuntimeError(
            "Final pilot file count does not equal "
            f"{EXPECTED_REQUESTS}."
        )


    print("\n" + "=" * 80)
    print("T2M PILOT DOWNLOAD: PASS")
    print("=" * 80)


if __name__ == "__main__":

    main()