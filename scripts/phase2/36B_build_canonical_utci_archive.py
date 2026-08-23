from pathlib import Path
import os
import shutil

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
)

QA_FILE = (
    PHASE2_ROOT
    / "validation"
    / "utci_full_final_qa.parquet"
)

CANONICAL_DIR = (
    PHASE2_ROOT
    / "raw"
    / "utci"
    / "canonical"
)

EXPECTED = 840


def main():

    print("=" * 88)
    print("ORBIDENSE")
    print("PHASE 2")
    print("STEP 36B — BUILD CANONICAL UTCI ARCHIVE LAYER")
    print("=" * 88)

    qa = pd.read_parquet(QA_FILE)

    qa = qa.loc[
        qa["valid"] == True
    ].copy()

    if len(qa) != EXPECTED:
        raise RuntimeError(
            f"Expected {EXPECTED} valid UTCI archives, "
            f"found {len(qa)}."
        )

    CANONICAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    created = 0
    existing = 0
    copied = 0

    for _, row in qa.iterrows():

        year = int(row["year"])
        month = int(row["month"])
        region_id = str(row["region_id"])

        source = Path(
            str(row["path"])
        )

        if not source.is_absolute():
            source = PROJECT_ROOT / source

        if not source.exists():
            raise FileNotFoundError(source)

        target = (
            CANONICAL_DIR
            / (
                f"era5_heat_utci_"
                f"{year:04d}_"
                f"{month:02d}_"
                f"{region_id}.download"
            )
        )

        if target.exists():

            if (
                target.stat().st_size
                ==
                source.stat().st_size
            ):
                existing += 1
                continue

            target.unlink()

        try:

            # Hard link: no duplicate data storage.
            os.link(
                source,
                target,
            )

            created += 1

        except OSError:

            # Safe fallback if hard links are unavailable.
            shutil.copy2(
                source,
                target,
            )

            copied += 1

    files = sorted(
        CANONICAL_DIR.glob(
            "era5_heat_utci_*.download"
        )
    )

    print("\nCANONICAL ARCHIVES:", len(files))
    print("HARD LINKS CREATED:", created)
    print("ALREADY PRESENT:", existing)
    print("PHYSICAL COPIES:", copied)

    if len(files) != EXPECTED:
        raise RuntimeError(
            f"Canonical archive count "
            f"{len(files)} != {EXPECTED}"
        )

    print("\nCANONICAL DIRECTORY:")
    print(CANONICAL_DIR)

    print("\n" + "=" * 88)
    print("STEP 36B — PASS")
    print("=" * 88)


if __name__ == "__main__":
    main()