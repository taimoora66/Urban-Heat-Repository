from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PHASE2_ROOT = PROJECT_ROOT / "work" / "phase2_longterm"

INPUT_FILE = (
    PHASE2_ROOT
    / "processed"
    / "pilot_multimetric"
    / "phase2_multimetric_pilot_1991_2005_2020.parquet"
)

OUTPUT_DIR = (
    PHASE2_ROOT
    / "processed"
    / "pilot_temporal"
)

VALIDATION_DIR = (
    PHASE2_ROOT
    / "validation"
)

CITY_OUTPUT = (
    OUTPUT_DIR
    / "phase2_temporal_rank_stability_by_city.parquet"
)

SUMMARY_OUTPUT = (
    OUTPUT_DIR
    / "phase2_temporal_rank_stability_summary.parquet"
)


EXPECTED_CITIES = 1100


def banner(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def main():

    banner(
        "ORBIDENSE\n"
        "PHASE 2\n"
        "STEP 29 — TEMPORAL RANK STABILITY"
    )

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_parquet(INPUT_FILE)

    df["city_id"] = df["city_id"].astype(str)

    required_years = {1991, 2005, 2020}

    if set(df["year"].unique()) != required_years:
        raise RuntimeError(
            f"Expected years {sorted(required_years)}, "
            f"found {sorted(df['year'].unique())}"
        )

    if df["city_id"].nunique() != EXPECTED_CITIES:
        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} cities."
        )

    metrics = {
        "utci": "utci_p95_percentile",
        "t2m": "t2m_p95_percentile",
        "night": "night_p95_percentile",
    }

    identity_columns = [
        c for c in [
            "city_name",
            "country",
            "un_m49_subregion",
        ]
        if c in df.columns
    ]

    identities = (
        df[["city_id"] + identity_columns]
        .drop_duplicates("city_id")
        .copy()
    )

    city_records = []

    for city_id, group in df.groupby("city_id", sort=True):

        group = group.set_index("year")

        if not required_years.issubset(group.index):
            raise RuntimeError(
                f"City {city_id} missing pilot year."
            )

        record = {
            "city_id": city_id,
        }

        for metric, column in metrics.items():

            p1991 = float(group.loc[1991, column])
            p2005 = float(group.loc[2005, column])
            p2020 = float(group.loc[2020, column])

            record[f"{metric}_pct_1991"] = p1991
            record[f"{metric}_pct_2005"] = p2005
            record[f"{metric}_pct_2020"] = p2020

            record[f"{metric}_change_1991_2005"] = (
                p2005 - p1991
            )

            record[f"{metric}_change_2005_2020"] = (
                p2020 - p2005
            )

            record[f"{metric}_change_1991_2020"] = (
                p2020 - p1991
            )

            record[f"{metric}_absolute_change_1991_2020"] = abs(
                p2020 - p1991
            )

            record[f"{metric}_pilot_range"] = (
                max(p1991, p2005, p2020)
                -
                min(p1991, p2005, p2020)
            )

        d1991 = float(
            group.loc[1991, "metric_percentile_range"]
        )

        d2005 = float(
            group.loc[2005, "metric_percentile_range"]
        )

        d2020 = float(
            group.loc[2020, "metric_percentile_range"]
        )

        record["disagreement_1991"] = d1991
        record["disagreement_2005"] = d2005
        record["disagreement_2020"] = d2020

        record["disagreement_change_1991_2020"] = (
            d2020 - d1991
        )

        record["disagreement_change_2005_2020"] = (
            d2020 - d2005
        )

        record["disagreement_pilot_range"] = (
            max(d1991, d2005, d2020)
            -
            min(d1991, d2005, d2020)
        )

        city_records.append(record)

    city = pd.DataFrame(city_records)

    city = city.merge(
        identities,
        how="left",
        on="city_id",
        validate="one_to_one",
    )

    if len(city) != EXPECTED_CITIES:
        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} city rows, "
            f"found {len(city)}."
        )

    # Descriptive temporal stability classes.
    #
    # These are pilot labels only.

    max_metric_change = city[
        [
            "utci_absolute_change_1991_2020",
            "t2m_absolute_change_1991_2020",
            "night_absolute_change_1991_2020",
        ]
    ].max(axis=1)

    city["max_metric_abs_change_1991_2020"] = (
        max_metric_change
    )

    city["temporal_stability_class"] = np.select(
        [
            max_metric_change < 10,
            max_metric_change < 25,
        ],
        [
            "stable",
            "moderately_mobile",
        ],
        default="highly_mobile",
    )

    city["disagreement_direction"] = np.select(
        [
            city["disagreement_change_1991_2020"] > 10,
            city["disagreement_change_1991_2020"] < -10,
        ],
        [
            "strongly_increasing",
            "strongly_decreasing",
        ],
        default="roughly_stable",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    city.to_parquet(
        CITY_OUTPUT,
        index=False,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    summary = pd.DataFrame(
        [
            {
                "cities": len(city),

                "median_abs_change_utci":
                    float(
                        city[
                            "utci_absolute_change_1991_2020"
                        ].median()
                    ),

                "median_abs_change_t2m":
                    float(
                        city[
                            "t2m_absolute_change_1991_2020"
                        ].median()
                    ),

                "median_abs_change_night":
                    float(
                        city[
                            "night_absolute_change_1991_2020"
                        ].median()
                    ),

                "median_disagreement_change":
                    float(
                        city[
                            "disagreement_change_1991_2020"
                        ].median()
                    ),

                "mean_disagreement_change":
                    float(
                        city[
                            "disagreement_change_1991_2020"
                        ].mean()
                    ),

                "increasing_disagreement_count":
                    int(
                        (
                            city[
                                "disagreement_change_1991_2020"
                            ] > 10
                        ).sum()
                    ),

                "decreasing_disagreement_count":
                    int(
                        (
                            city[
                                "disagreement_change_1991_2020"
                            ] < -10
                        ).sum()
                    ),

                "stable_count":
                    int(
                        (
                            city[
                                "temporal_stability_class"
                            ] == "stable"
                        ).sum()
                    ),

                "moderately_mobile_count":
                    int(
                        (
                            city[
                                "temporal_stability_class"
                            ]
                            == "moderately_mobile"
                        ).sum()
                    ),

                "highly_mobile_count":
                    int(
                        (
                            city[
                                "temporal_stability_class"
                            ]
                            == "highly_mobile"
                        ).sum()
                    ),
            }
        ]
    )

    summary.to_parquet(
        SUMMARY_OUTPUT,
        index=False,
    )

    banner(
        "TEMPORAL RANK STABILITY SUMMARY"
    )

    print(
        summary.to_string(index=False)
    )

    print(
        "\nTOP 25 INCREASES IN METRIC DISAGREEMENT"
    )

    print("-" * 80)

    display_columns = [
        "city_id",
    ]

    if "city_name" in city.columns:
        display_columns.append("city_name")

    if "country" in city.columns:
        display_columns.append("country")

    display_columns.extend(
        [
            "disagreement_1991",
            "disagreement_2005",
            "disagreement_2020",
            "disagreement_change_1991_2020",
            "utci_change_1991_2020",
            "t2m_change_1991_2020",
            "night_change_1991_2020",
        ]
    )

    print(
        city
        .sort_values(
            "disagreement_change_1991_2020",
            ascending=False,
        )[
            display_columns
        ]
        .head(25)
        .to_string(index=False)
    )

    print(
        "\nTOP 25 TEMPORALLY MOBILE CITIES"
    )

    print("-" * 80)

    print(
        city
        .sort_values(
            "max_metric_abs_change_1991_2020",
            ascending=False,
        )[
            display_columns
            +
            [
                "max_metric_abs_change_1991_2020",
                "temporal_stability_class",
            ]
        ]
        .head(25)
        .to_string(index=False)
    )

    print("\nCITY OUTPUT:")
    print(CITY_OUTPUT)

    print("\nSUMMARY OUTPUT:")
    print(SUMMARY_OUTPUT)

    banner(
        "STEP 29 — PASS"
    )


if __name__ == "__main__":
    main()