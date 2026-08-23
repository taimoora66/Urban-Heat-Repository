from pathlib import Path
import json
import time
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import cdsapi
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 34
#
# PARALLEL FULL ERA5 T2M ACQUISITION
# 1991-2025 JJA
#
# FEATURES
# ------------------------------------------------------------
# - 4 concurrent CDS requests
# - resume-safe
# - pilot files skipped
# - completed full files skipped
# - temporary .part files
# - retries
# - thread-safe progress logging
# - safe restart after Ctrl+C
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

REQUEST_DIR = (
    PHASE2_ROOT
    / "requests"
    / "full"
)

RAW_FULL_DIR = (
    PHASE2_ROOT
    / "raw"
    / "t2m"
    / "full"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)


MANIFEST_FILE = (
    REQUEST_DIR
    / "t2m_full_manifest.parquet"
)

PROGRESS_FILE = (
    METADATA_DIR
    / "t2m_full_download_progress.parquet"
)

SUMMARY_FILE = (
    METADATA_DIR
    / "t2m_full_download_summary.json"
)


DATASET = "reanalysis-era5-single-levels"

MAX_WORKERS = 2

MAX_RETRIES = 6

RETRY_WAIT_SECONDS = 180


TIMES = [
    f"{hour:02d}:00"
    for hour in range(24)
]


# ============================================================
# THREAD SAFETY
# ============================================================

progress_lock = Lock()

progress_records = []


# ============================================================
# HELPERS
# ============================================================

def banner(text):

    print("\n" + "=" * 88)
    print(text)
    print("=" * 88)


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def days_for_month(
    year,
    month,
):

    days = pd.Period(
        f"{year}-{month:02d}"
    ).days_in_month

    return [
        f"{day:02d}"
        for day in range(
            1,
            days + 1,
        )
    ]


def write_progress():

    with progress_lock:

        METADATA_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        if progress_records:

            pd.DataFrame(
                progress_records
            ).to_parquet(
                PROGRESS_FILE,
                index=False,
            )


def append_progress(
    record,
):

    with progress_lock:

        progress_records.append(
            record
        )

        METADATA_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        pd.DataFrame(
            progress_records
        ).to_parquet(
            PROGRESS_FILE,
            index=False,
        )


def save_summary(
    payload,
):

    METADATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with SUMMARY_FILE.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
        )


# ============================================================
# RESOLVE ONE REQUEST
# ============================================================

def prepare_task(
    row,
):

    request_id = str(
        row[
            "request_id"
        ]
    )

    year = int(
        row[
            "year"
        ]
    )

    month = int(
        row[
            "month"
        ]
    )

    region_id = str(
        row[
            "region_id"
        ]
    )


    # --------------------------------------------------------
    # PILOT / ALREADY EXISTING INPUT
    # --------------------------------------------------------

    existing_path = row.get(
        "existing_path"
    )


    if (
        pd.notna(
            existing_path
        )
        and
        str(
            existing_path
        ).strip()
    ):

        existing_file = (
            PROJECT_ROOT
            / str(
                existing_path
            )
        )


        if (
            existing_file.exists()
            and
            existing_file.stat().st_size
            >
            0
        ):

            return {

                "skip":
                    True,

                "status":
                    "SKIPPED_EXISTING",

                "request_id":
                    request_id,

                "year":
                    year,

                "month":
                    month,

                "region_id":
                    region_id,

                "path":
                    str(
                        existing_file
                    ),

                "size_bytes":
                    existing_file.stat().st_size,
            }


    # --------------------------------------------------------
    # FULL TARGET
    # --------------------------------------------------------

    final_path = (
        RAW_FULL_DIR
        / (
            f"era5_t2m_"
            f"{year}_{month:02d}_{region_id}.nc"
        )
    )


    if (
        final_path.exists()
        and
        final_path.stat().st_size
        >
        0
    ):

        return {

            "skip":
                True,

            "status":
                "SKIPPED_FULL_EXISTING",

            "request_id":
                request_id,

            "year":
                year,

            "month":
                month,

            "region_id":
                region_id,

            "path":
                str(
                    final_path
                ),

            "size_bytes":
                final_path.stat().st_size,
        }


    return {

        "skip":
            False,

        "request_id":
            request_id,

        "year":
            year,

        "month":
            month,

        "region_id":
            region_id,

        "final_path":
            final_path,

        "area":
            [

                float(
                    row[
                        "north"
                    ]
                ),

                float(
                    row[
                        "west"
                    ]
                ),

                float(
                    row[
                        "south"
                    ]
                ),

                float(
                    row[
                        "east"
                    ]
                ),

            ],
    }


# ============================================================
# DOWNLOAD ONE REQUEST
# ============================================================

def download_one(
    task,
):

    request_id = task[
        "request_id"
    ]

    year = task[
        "year"
    ]

    month = task[
        "month"
    ]

    region_id = task[
        "region_id"
    ]

    final_path = task[
        "final_path"
    ]

    area = task[
        "area"
    ]


    temporary_path = Path(
        str(
            final_path
        )
        +
        ".part"
    )


    request = {

        "product_type":
            [
                "reanalysis"
            ],

        "variable":
            [
                "2m_temperature"
            ],

        "year":
            [
                str(
                    year
                )
            ],

        "month":
            [
                f"{month:02d}"
            ],

        "day":
            days_for_month(
                year,
                month,
            ),

        "time":
            TIMES,

        "data_format":
            "netcdf",

        "download_format":
            "unarchived",

        "area":
            area,

    }


    for attempt in range(
        1,
        MAX_RETRIES + 1,
    ):

        start = time.time()


        try:

            if temporary_path.exists():

                temporary_path.unlink()


            print(
                f"\nSTART "
                f"{request_id} "
                f"| {year}-{month:02d} "
                f"| {region_id} "
                f"| attempt {attempt}"
            )


            # Create an independent CDS client
            # for this worker/request.

            client = cdsapi.Client()


            result = client.retrieve(
                DATASET,
                request,
            )


            result.download(
                str(
                    temporary_path
                )
            )


            if not temporary_path.exists():

                raise RuntimeError(
                    "Temporary download file missing."
                )


            size = (
                temporary_path
                .stat()
                .st_size
            )


            if size <= 0:

                raise RuntimeError(
                    "Downloaded file is empty."
                )


            temporary_path.replace(
                final_path
            )


            elapsed = (
                time.time()
                -
                start
            )


            print(
                f"PASS  "
                f"{request_id} "
                f"| {year}-{month:02d} "
                f"| {region_id} "
                f"| {size / 1024**2:.2f} MB "
                f"| {elapsed:.1f}s"
            )


            return {

                "request_id":
                    request_id,

                "year":
                    year,

                "month":
                    month,

                "region_id":
                    region_id,

                "status":
                    "DOWNLOADED",

                "path":
                    str(
                        final_path
                    ),

                "size_bytes":
                    size,

                "elapsed_seconds":
                    elapsed,

                "attempt":
                    attempt,

                "timestamp_utc":
                    utc_now(),
            }


        except Exception as error:

            if temporary_path.exists():

                temporary_path.unlink()


            print(
                f"FAIL  "
                f"{request_id} "
                f"| attempt {attempt}/{MAX_RETRIES} "
                f"| {repr(error)}"
            )


            if attempt < MAX_RETRIES:

                time.sleep(
                    RETRY_WAIT_SECONDS
                    *
                    attempt
                )


            else:

                return {

                    "request_id":
                        request_id,

                    "year":
                        year,

                    "month":
                        month,

                    "region_id":
                        region_id,

                    "status":
                        "FAILED",

                    "path":
                        str(
                            final_path
                        ),

                    "size_bytes":
                        0,

                    "attempt":
                        attempt,

                    "error":
                        repr(
                            error
                        ),

                    "timestamp_utc":
                        utc_now(),
                }


# ============================================================
# MAIN
# ============================================================

def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 34 — PARALLEL FULL ERA5 T2M DOWNLOAD"
    )


    if not MANIFEST_FILE.exists():

        raise FileNotFoundError(
            MANIFEST_FILE
        )


    manifest = pd.read_parquet(
        MANIFEST_FILE
    )


    if len(
        manifest
    ) != 840:

        raise RuntimeError(
            f"Expected 840 manifest rows, "
            f"found {len(manifest)}."
        )


    RAW_FULL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    # ========================================================
    # PREPARE TASKS
    # ========================================================

    download_tasks = []

    skipped = 0


    for _, row in manifest.iterrows():

        task = prepare_task(
            row
        )


        if task[
            "skip"
        ]:

            skipped += 1


            append_progress(
                {

                    "request_id":
                        task[
                            "request_id"
                        ],

                    "year":
                        task[
                            "year"
                        ],

                    "month":
                        task[
                            "month"
                        ],

                    "region_id":
                        task[
                            "region_id"
                        ],

                    "status":
                        task[
                            "status"
                        ],

                    "path":
                        task[
                            "path"
                        ],

                    "size_bytes":
                        task[
                            "size_bytes"
                        ],

                    "timestamp_utc":
                        utc_now(),
                }
            )


        else:

            download_tasks.append(
                task
            )


    banner(
        "DOWNLOAD PLAN"
    )


    print(
        "MANIFEST REQUESTS:",
        len(
            manifest
        ),
    )

    print(
        "ALREADY AVAILABLE:",
        skipped,
    )

    print(
        "TO DOWNLOAD:",
        len(
            download_tasks
        ),
    )

    print(
        "PARALLEL WORKERS:",
        MAX_WORKERS,
    )

    print(
        "MAX RETRIES / REQUEST:",
        MAX_RETRIES,
    )


    if not download_tasks:

        print(
            "\nNothing left to download."
        )

        return


    # ========================================================
    # PARALLEL EXECUTION
    # ========================================================

    successful = 0

    failed = 0

    completed = 0


    run_start = time.time()


    try:

        with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
        ) as executor:


            future_map = {

                executor.submit(
                    download_one,
                    task,
                ):
                task

                for task in download_tasks

            }


            total_new = len(
                future_map
            )


            for future in as_completed(
                future_map
            ):

                result = future.result()


                append_progress(
                    result
                )


                completed += 1


                if result[
                    "status"
                ] == "DOWNLOADED":

                    successful += 1

                else:

                    failed += 1


                print(
                    f"\nPROGRESS: "
                    f"{completed}/{total_new} new requests "
                    f"| success={successful} "
                    f"| failed={failed}"
                )


    except KeyboardInterrupt:

        banner(
            "DOWNLOAD INTERRUPTED"
        )

        print(
            "Completed files are preserved."
        )

        print(
            "Run the same script again to resume."
        )

        write_progress()

        raise


    # ========================================================
    # FINAL INVENTORY
    # ========================================================

    full_files = list(
        RAW_FULL_DIR.glob(
            "*.nc"
        )
    )


    pilot_existing = int(
        manifest[
            "existing"
        ]
        .sum()
    )


    total_available = (
        pilot_existing
        +
        len(
            full_files
        )
    )


    elapsed = (
        time.time()
        -
        run_start
    )


    summary = {

        "manifest_requests":
            int(
                len(
                    manifest
                )
            ),

        "pilot_existing":
            pilot_existing,

        "full_files_present":
            len(
                full_files
            ),

        "total_available":
            total_available,

        "successful_this_run":
            successful,

        "failed_this_run":
            failed,

        "workers":
            MAX_WORKERS,

        "elapsed_seconds":
            elapsed,

        "completed_utc":
            utc_now(),
    }


    save_summary(
        summary
    )


    banner(
        "PARALLEL T2M DOWNLOAD SUMMARY"
    )


    for key, value in summary.items():

        print(
            f"{key}: {value}"
        )


    if total_available == 840:

        banner(
            "STEP 34 — PASS"
        )

    else:

        banner(
            "STEP 34 — INCOMPLETE / RESUMABLE"
        )

        print(
            "Run Step 34 again."
        )


if __name__ == "__main__":

    main()