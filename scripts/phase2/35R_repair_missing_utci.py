from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import calendar
import json
import time
import zipfile

import cdsapi
import pandas as pd


# ============================================================
# ORBIDENSE
# PHASE 2
# STEP 35R
#
# REPAIR MISSING UTCI ARCHIVES
#
# - reads authoritative 840-row manifest
# - accepts valid file from FULL or PILOT
# - downloads ONLY missing/invalid records
# - 2 workers
# - 3 retries
# - ZIP integrity test
# - daily NetCDF member-count test
# - final requirement: 840 / 840 valid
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
    / "full"
    / "utci_full_manifest.parquet"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

METADATA_DIR = (
    PHASE2_ROOT
    / "metadata"
)

REPAIR_LOG = (
    METADATA_DIR
    / "utci_missing_repair_log.json"
)

FINAL_QA = (
    VALIDATION_DIR
    / "utci_full_manifest_final_coverage.parquet"
)


EXPECTED_TOTAL = 840

WORKERS = 2
MAX_RETRIES = 3
RETRY_WAIT_SECONDS = 30

MIN_ARCHIVE_BYTES = 1000


def utc_now():

    return datetime.now(
        timezone.utc
    ).isoformat()


def write_json(
    path,
    payload,
):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temp.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            payload,
            f,
            indent=2,
        )

    temp.replace(
        path
    )


def build_request(
    row,
):

    year = int(
        row["year"]
    )

    month = int(
        row["month"]
    )

    days = calendar.monthrange(
        year,
        month,
    )[1]

    return {

        "variable": [
            "universal_thermal_climate_index"
        ],

        "version":
            "1_1",

        "product_type":
            "consolidated_dataset",

        "year": [
            str(year)
        ],

        "month": [
            f"{month:02d}"
        ],

        "day": [
            f"{day:02d}"
            for day in range(
                1,
                days + 1,
            )
        ],

        "area": [

            float(
                row["north"]
            ),

            float(
                row["west"]
            ),

            float(
                row["south"]
            ),

            float(
                row["east"]
            ),

        ],
    }


def validate_archive(
    path,
    expected_members,
):

    if path is None:

        return (
            False,
            "missing",
            0,
        )

    if not path.exists():

        return (
            False,
            "missing",
            0,
        )

    if path.stat().st_size < MIN_ARCHIVE_BYTES:

        return (
            False,
            "too_small",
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

            bad_member = (
                archive.testzip()
            )

            if bad_member is not None:

                return (
                    False,
                    f"corrupt:{bad_member}",
                    0,
                )

            members = [
                name
                for name in archive.namelist()
                if name.lower().endswith(
                    ".nc"
                )
            ]

            count = len(
                members
            )

            if count != expected_members:

                return (
                    False,
                    (
                        f"members="
                        f"{count}/"
                        f"{expected_members}"
                    ),
                    count,
                )

    except Exception as error:

        return (
            False,
            repr(error),
            0,
        )

    return (
        True,
        "PASS",
        count,
    )


def resolve_existing(
    row,
):

    expected = int(
        row[
            "expected_daily_members"
        ]
    )

    target = (
        PROJECT_ROOT
        / str(
            row[
                "target"
            ]
        )
    )

    existing_path = row.get(
        "existing_path"
    )

    fallback = None

    if (
        pd.notna(
            existing_path
        )
        and
        str(
            existing_path
        ).strip()
    ):

        fallback = (
            PROJECT_ROOT
            / str(
                existing_path
            )
        )

    # Prefer production/full archive.

    valid, reason, members = (
        validate_archive(
            target,
            expected,
        )
    )

    if valid:

        return (
            target,
            "full",
            members,
        )

    # Otherwise reuse validated pilot archive.

    if fallback is not None:

        valid, reason, members = (
            validate_archive(
                fallback,
                expected,
            )
        )

        if valid:

            return (
                fallback,
                "pilot",
                members,
            )

    return (
        None,
        None,
        0,
    )


def download_one(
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

    dataset = str(
        row[
            "dataset"
        ]
    )

    expected_members = int(
        row[
            "expected_daily_members"
        ]
    )

    target = (
        PROJECT_ROOT
        / str(
            row[
                "target"
            ]
        )
    )

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    partial = Path(
        str(target)
        +
        ".part"
    )

    request = build_request(
        row
    )

    client = cdsapi.Client()

    last_error = None

    for attempt in range(
        1,
        MAX_RETRIES + 1,
    ):

        if partial.exists():

            partial.unlink()

        print(
            f"\nSTART {request_id} "
            f"| {year}-{month:02d} "
            f"| {region_id} "
            f"| attempt {attempt}",
            flush=True,
        )

        start = time.time()

        try:

            client.retrieve(
                dataset,
                request,
                str(
                    partial
                ),
            )

            valid, reason, member_count = (
                validate_archive(
                    partial,
                    expected_members,
                )
            )

            if not valid:

                raise RuntimeError(
                    "Downloaded archive "
                    f"failed QA: {reason}"
                )

            partial.replace(
                target
            )

            elapsed = (
                time.time()
                -
                start
            )

            print(
                f"PASS  {request_id} "
                f"| {year}-{month:02d} "
                f"| {region_id} "
                f"| "
                f"{target.stat().st_size / 1024**2:.2f} MB "
                f"| {elapsed:.1f}s",
                flush=True,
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
                    "REPAIRED",

                "attempt":
                    attempt,

                "members":
                    member_count,

                "size_bytes":
                    target.stat().st_size,

                "elapsed_seconds":
                    elapsed,

                "timestamp_utc":
                    utc_now(),
            }

        except Exception as error:

            last_error = repr(
                error
            )

            print(
                f"FAIL {request_id} "
                f"| attempt "
                f"{attempt}/"
                f"{MAX_RETRIES} "
                f"| {last_error}",
                flush=True,
            )

            if partial.exists():

                partial.unlink()

            if attempt < MAX_RETRIES:

                time.sleep(
                    RETRY_WAIT_SECONDS
                    *
                    attempt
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
            "FAILED",

        "error":
            last_error,

        "timestamp_utc":
            utc_now(),
    }


def audit_manifest(
    manifest,
):

    records = []

    for _, row in manifest.iterrows():

        path, source, members = (
            resolve_existing(
                row
            )
        )

        records.append(
            {

                "request_id":
                    row[
                        "request_id"
                    ],

                "year":
                    int(
                        row[
                            "year"
                        ]
                    ),

                "month":
                    int(
                        row[
                            "month"
                        ]
                    ),

                "region_id":
                    row[
                        "region_id"
                    ],

                "valid":
                    path is not None,

                "source":
                    source,

                "path":
                    (
                        str(path)
                        if path
                        else None
                    ),

                "daily_members":
                    members,
            }
        )

    return pd.DataFrame(
        records
    )


def main():

    print("=" * 88)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 35R — REPAIR MISSING UTCI")
    print("=" * 88)


    manifest = pd.read_parquet(
        MANIFEST_FILE
    )

    if len(
        manifest
    ) != EXPECTED_TOTAL:

        raise RuntimeError(
            f"Expected {EXPECTED_TOTAL} rows, "
            f"found {len(manifest)}."
        )


    # ========================================================
    # PRE-REPAIR AUDIT
    # ========================================================

    audit_before = audit_manifest(
        manifest
    )

    valid_before = int(
        audit_before[
            "valid"
        ].sum()
    )

    missing_ids = set(
        audit_before.loc[
            ~audit_before[
                "valid"
            ],
            "request_id",
        ]
        .astype(str)
    )

    repair_rows = (
        manifest[
            manifest[
                "request_id"
            ]
            .astype(str)
            .isin(
                missing_ids
            )
        ]
        .copy()
    )


    print(
        "\nMANIFEST:",
        len(
            manifest
        ),
    )

    print(
        "VALID BEFORE:",
        valid_before,
    )

    print(
        "TO REPAIR:",
        len(
            repair_rows
        ),
    )

    print(
        "WORKERS:",
        WORKERS,
    )


    # Our known state should be 767/840.

    if valid_before != 767:

        print(
            "\nWARNING:"
        )

        print(
            "Current coverage differs from "
            "the previous 767-record audit."
        )

        print(
            "Proceeding from current filesystem state."
        )


    # ========================================================
    # REPAIR
    # ========================================================

    repair_log = {

        "started_utc":
            utc_now(),

        "valid_before":
            valid_before,

        "requested_repairs":
            len(
                repair_rows
            ),

        "workers":
            WORKERS,

        "records":
            [],
    }


    write_json(
        REPAIR_LOG,
        repair_log,
    )


    if len(
        repair_rows
    ) > 0:

        with ThreadPoolExecutor(
            max_workers=WORKERS
        ) as executor:

            futures = {

                executor.submit(
                    download_one,
                    row.to_dict(),
                ):
                row[
                    "request_id"
                ]

                for _, row
                in repair_rows.iterrows()

            }


            completed = 0

            successes = 0

            failures = 0


            for future in as_completed(
                futures
            ):

                result = future.result()

                repair_log[
                    "records"
                ].append(
                    result
                )

                completed += 1

                if result[
                    "status"
                ] == "REPAIRED":

                    successes += 1

                else:

                    failures += 1


                print(
                    f"\nREPAIR PROGRESS: "
                    f"{completed}/"
                    f"{len(repair_rows)} "
                    f"| success={successes} "
                    f"| failed={failures}"
                )


                repair_log[
                    "completed"
                ] = completed

                repair_log[
                    "success"
                ] = successes

                repair_log[
                    "failed"
                ] = failures


                write_json(
                    REPAIR_LOG,
                    repair_log,
                )


    # ========================================================
    # FINAL MANIFEST AUDIT
    # ========================================================

    final_audit = audit_manifest(
        manifest
    )


    VALIDATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    final_audit.to_parquet(
        FINAL_QA,
        index=False,
    )


    valid_final = int(
        final_audit[
            "valid"
        ].sum()
    )


    missing_final = int(
        (
            ~final_audit[
                "valid"
            ]
        ).sum()
    )


    full_count = int(
        (
            final_audit[
                "source"
            ]
            ==
            "full"
        ).sum()
    )


    pilot_count = int(
        (
            final_audit[
                "source"
            ]
            ==
            "pilot"
        ).sum()
    )


    repair_log[
        "finished_utc"
    ] = utc_now()

    repair_log[
        "valid_final"
    ] = valid_final

    repair_log[
        "missing_final"
    ] = missing_final

    repair_log[
        "full_source_records"
    ] = full_count

    repair_log[
        "pilot_source_records"
    ] = pilot_count


    write_json(
        REPAIR_LOG,
        repair_log,
    )


    print("\n" + "=" * 88)
    print("UTCI FINAL COVERAGE")
    print("=" * 88)

    print(
        "VALID:",
        valid_final,
        "/",
        EXPECTED_TOTAL,
    )

    print(
        "MISSING:",
        missing_final,
    )

    print(
        "FULL ARCHIVE SOURCE:",
        full_count,
    )

    print(
        "PILOT ARCHIVE SOURCE:",
        pilot_count,
    )

    print(
        "\nFINAL QA:"
    )

    print(
        FINAL_QA
    )


    if (
        valid_final
        ==
        EXPECTED_TOTAL
        and
        missing_final
        ==
        0
    ):

        print(
            "\n"
            +
            "=" * 88
        )

        print(
            "STEP 35R — PASS"
        )

        print(
            "UTCI 1991-2025 MANIFEST COVERAGE: "
            "840 / 840"
        )

        print(
            "=" * 88
        )

    else:

        print(
            "\n"
            +
            "=" * 88
        )

        print(
            "STEP 35R — INCOMPLETE / RESUMABLE"
        )

        print(
            "Run this same script again."
        )

        print(
            "=" * 88
        )


if __name__ == "__main__":

    main()