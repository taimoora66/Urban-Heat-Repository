from pathlib import Path
import json

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

SCOPE_CONFIG = (
    PROJECT_ROOT
    / "work"
    / "phase2_longterm"
    / "config"
    / "phase2_scope.json"
)

SEARCH_ROOTS = [

    PROJECT_ROOT
    / "work"
    / "processed"
    / "europe_scope_v2",

    PROJECT_ROOT
    / "work"
    / "outputs"
    / "europe_scope_v2",

    PROJECT_ROOT
    / "work"
    / "validation"
    / "europe_scope_v2",
]


def parquet_columns(path: Path):

    try:

        return list(
            pd.read_parquet(
                path
            ).columns
        )

    except Exception:

        return []


def score_weight_candidate(
    path: Path,
    columns,
):

    score = 0

    name = path.name.lower()


    if "weight" in name:
        score += 10

    if "spatial" in str(path).lower():
        score += 4

    if "city" in name:
        score += 2


    required_groups = [

        [
            "city_id",
            "id_uc_g0",
        ],

        [
            "weight",
            "area_weight",
            "overlap_weight",
        ],

        [
            "cell_lat",
            "lat_key",
            "grid_lat",
        ],

        [
            "cell_lon",
            "lon_key",
            "grid_lon",
        ],
    ]


    lower_columns = {
        column.lower()
        for column in columns
    }


    for group in required_groups:

        if any(
            item in lower_columns
            for item in group
        ):
            score += 5


    return score


def main():

    print("=" * 80)
    print("ORBIDENSE")
    print("PHASE 2 INPUT AUDIT")
    print("=" * 80)


    if not SCOPE_CONFIG.exists():

        raise FileNotFoundError(
            f"Run Step 2 first. Missing:\n{SCOPE_CONFIG}"
        )


    with SCOPE_CONFIG.open(
        "r",
        encoding="utf-8",
    ) as file:

        config = json.load(
            file
        )


    print("\nSCOPE CONFIG: PASS")

    print(
        "CITY COUNT EXPECTED:",
        config[
            "geography"
        ][
            "expected_city_count"
        ],
    )


    candidates = []


    print("\nSEARCHING FOR PARQUET INPUTS")
    print("-" * 80)


    for root in SEARCH_ROOTS:

        if not root.exists():

            continue


        for path in root.rglob(
            "*.parquet"
        ):

            columns = parquet_columns(
                path
            )


            score = score_weight_candidate(
                path,
                columns,
            )


            candidates.append(
                {
                    "path":
                        path,

                    "score":
                        score,

                    "columns":
                        columns,
                }
            )


    candidates.sort(
        key=lambda row:
            row["score"],
        reverse=True,
    )


    print(
        "PARQUET FILES FOUND:",
        len(candidates),
    )


    print("\nTOP WEIGHT CANDIDATES")
    print("-" * 80)


    for candidate in candidates[:15]:

        print(
            "\nSCORE:",
            candidate[
                "score"
            ]
        )

        print(
            "FILE:",
            candidate[
                "path"
            ]
        )

        print(
            "COLUMNS:",
            candidate[
                "columns"
            ]
        )


    output = (
        PROJECT_ROOT
        / "work"
        / "phase2_longterm"
        / "metadata"
        / "phase2_input_audit.txt"
    )


    with output.open(
        "w",
        encoding="utf-8",
    ) as file:

        for candidate in candidates:

            file.write(
                f"SCORE: {candidate['score']}\n"
            )

            file.write(
                f"FILE: {candidate['path']}\n"
            )

            file.write(
                f"COLUMNS: {candidate['columns']}\n\n"
            )


    print("\nOUTPUT:")
    print(
        output
    )


    print("\n" + "=" * 80)
    print("PHASE 2 INPUT AUDIT: PASS")
    print("=" * 80)


if __name__ == "__main__":
    main()