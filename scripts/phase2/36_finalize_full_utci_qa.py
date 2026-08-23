from pathlib import Path
from datetime import datetime, timezone
import json
import zipfile

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = PROJECT_ROOT / "work" / "phase2_longterm"

MANIFEST_FILE = (
    PHASE2_ROOT
    / "requests"
    / "full"
    / "utci_full_manifest.parquet"
)

FINAL_COVERAGE_FILE = (
    PHASE2_ROOT
    / "validation"
    / "utci_full_manifest_final_coverage.parquet"
)

OUTPUT_JSON = (
    PHASE2_ROOT
    / "validation"
    / "utci_full_final_qa_summary.json"
)

OUTPUT_PARQUET = (
    PHASE2_ROOT
    / "validation"
    / "utci_full_final_qa.parquet"
)

EXPECTED_REQUESTS = 840
EXPECTED_YEARS = list(range(1991, 2026))


def validate_archive(path, expected_members):

    path = Path(path)

    if not path.exists():
        return False, "missing", 0, 0

    if not zipfile.is_zipfile(path):
        return False, "not_zip", 0, path.stat().st_size

    try:

        with zipfile.ZipFile(path, "r") as z:

            bad = z.testzip()

            members = [
                name
                for name in z.namelist()
                if name.lower().endswith(".nc")
            ]

            n = len(members)

            if bad is not None:
                return False, f"corrupt:{bad}", n, path.stat().st_size

            if n != expected_members:
                return (
                    False,
                    f"members={n}/{expected_members}",
                    n,
                    path.stat().st_size,
                )

    except Exception as error:
        return False, repr(error), 0, path.stat().st_size

    return True, "PASS", n, path.stat().st_size


def main():

    print("=" * 88)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 36 — FINAL FULL UTCI QA")
    print("=" * 88)

    if not MANIFEST_FILE.exists():
        raise FileNotFoundError(MANIFEST_FILE)

    if not FINAL_COVERAGE_FILE.exists():
        raise FileNotFoundError(FINAL_COVERAGE_FILE)

    manifest = pd.read_parquet(MANIFEST_FILE)

    coverage = pd.read_parquet(FINAL_COVERAGE_FILE)

    if len(manifest) != EXPECTED_REQUESTS:
        raise RuntimeError(
            f"Expected {EXPECTED_REQUESTS} manifest rows, "
            f"found {len(manifest)}."
        )

    if len(coverage) != EXPECTED_REQUESTS:
        raise RuntimeError(
            f"Expected {EXPECTED_REQUESTS} coverage rows, "
            f"found {len(coverage)}."
        )

    rows = []

    for _, row in manifest.iterrows():

        request_id = str(row["request_id"])

        cov = coverage.loc[
            coverage["request_id"].astype(str) == request_id
        ]

        if len(cov) != 1:
            raise RuntimeError(
                f"Coverage record mismatch for {request_id}."
            )

        cov = cov.iloc[0]

        if not bool(cov["valid"]):
            rows.append(
                {
                    "request_id": request_id,
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "region_id": str(row["region_id"]),
                    "valid": False,
                    "reason": "coverage_invalid",
                }
            )
            continue

        path = Path(str(cov["path"]))

        valid, reason, members, size_bytes = validate_archive(
            path,
            int(row["expected_daily_members"]),
        )

        rows.append(
            {
                "request_id": request_id,
                "year": int(row["year"]),
                "month": int(row["month"]),
                "region_id": str(row["region_id"]),
                "source": str(cov["source"]),
                "path": str(path),
                "valid": bool(valid),
                "reason": reason,
                "daily_members": int(members),
                "size_bytes": int(size_bytes),
            }
        )

    qa = pd.DataFrame(rows)

    valid_count = int(qa["valid"].sum())

    invalid_count = int((~qa["valid"]).sum())

    years = sorted(
        qa["year"].unique().tolist()
    )

    total_daily_members = int(
        qa.loc[
            qa["valid"],
            "daily_members",
        ].sum()
    )

    full_source_count = int(
        (qa["source"] == "full").sum()
    )

    pilot_source_count = int(
        (qa["source"] == "pilot").sum()
    )

    if years != EXPECTED_YEARS:
        raise RuntimeError(
            "Year coverage is incomplete."
        )

    qa.to_parquet(
        OUTPUT_PARQUET,
        index=False,
    )

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_requests": len(manifest),
        "valid_archives": valid_count,
        "invalid_archives": invalid_count,
        "years": years,
        "year_count": len(years),
        "full_source_archives": full_source_count,
        "pilot_source_archives": pilot_source_count,
        "total_daily_netcdf_members": total_daily_members,
        "expected_total_daily_members": 25760,
        "overall_pass": (
            valid_count == 840
            and invalid_count == 0
            and total_daily_members == 25760
        ),
    }

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
        )

    print("\nFINAL UTCI QA")
    print("-" * 88)

    print("VALID ARCHIVES:", valid_count)
    print("INVALID ARCHIVES:", invalid_count)
    print("YEAR COUNT:", len(years))
    print("FULL SOURCE:", full_source_count)
    print("PILOT SOURCE:", pilot_source_count)
    print("DAILY NETCDF MEMBERS:", total_daily_members)
    print("EXPECTED DAILY MEMBERS:", 25760)

    print("\nQA TABLE:")
    print(OUTPUT_PARQUET)

    print("\nSUMMARY:")
    print(OUTPUT_JSON)

    if summary["overall_pass"]:
        print("\n" + "=" * 88)
        print("STEP 36 — PASS")
        print("=" * 88)
    else:
        raise RuntimeError(
            "Final UTCI QA failed."
        )


if __name__ == "__main__":
    main()