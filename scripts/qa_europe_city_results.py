from pathlib import Path

import pandas as pd


SUMMARY_FILE = Path(
    r"work\processed\europe\cities"
    r"\europe_city_utci_summary_2024_jja.parquet"
)

HOURLY_FILE = Path(
    r"work\processed\europe\cities"
    r"\europe_city_utci_hourly_2024_jja.parquet"
)


CHECK_CITIES = [
    "Milan",
    "Madrid",
    "Athens",
    "London",
    "Paris",
    "Berlin",
    "Rome",
    "Moscow",
    "Reykjavik",
]


def main():

    print("==============================================")
    print("EUROPE CITY UTCI RESULT QA")
    print("==============================================")

    summary = pd.read_parquet(
        SUMMARY_FILE
    )

    hourly = pd.read_parquet(
        HOURLY_FILE
    )

    print(
        "\nSUMMARY CITIES:",
        len(summary)
    )

    print(
        "HOURLY ROWS:",
        len(hourly)
    )

    print(
        "HOURLY CITIES:",
        hourly["city_id"].nunique()
    )

    print(
        "HOURLY TIMES:",
        hourly["time"].nunique()
    )


    # -----------------------------------------------------
    # TOP / BOTTOM RANKINGS
    # -----------------------------------------------------

    print(
        "\nTOP 20 BY P95 UTCI"
    )

    print(
        summary[
            [
                "rank_p95",
                "city_name",
                "country",
                "utci_mean_c",
                "utci_p95_c",
                "utci_max_c",
                "hours_ge_32",
                "hours_ge_38",
                "era5_cells_used",
            ]
        ]
        .sort_values("rank_p95")
        .head(20)
        .to_string(index=False)
    )


    print(
        "\nBOTTOM 20 BY P95 UTCI"
    )

    print(
        summary[
            [
                "rank_p95",
                "city_name",
                "country",
                "utci_mean_c",
                "utci_p95_c",
                "utci_max_c",
                "hours_ge_32",
                "hours_ge_38",
                "era5_cells_used",
            ]
        ]
        .sort_values(
            "rank_p95",
            ascending=False
        )
        .head(20)
        .to_string(index=False)
    )


    # -----------------------------------------------------
    # REPRESENTATIVE CITIES
    # -----------------------------------------------------

    print(
        "\nREPRESENTATIVE CITY CHECK"
    )

    selected = summary[
        summary["city_name"].isin(
            CHECK_CITIES
        )
    ].copy()

    print(
        selected[
            [
                "rank_p95",
                "city_name",
                "country",
                "population_2025",
                "utci_mean_c",
                "utci_median_c",
                "utci_p95_c",
                "utci_p99_c",
                "utci_max_c",
                "hours_ge_26",
                "hours_ge_32",
                "hours_ge_38",
                "era5_cells_used",
            ]
        ]
        .sort_values("rank_p95")
        .to_string(index=False)
    )


    # -----------------------------------------------------
    # THRESHOLD CONSISTENCY
    # -----------------------------------------------------

    invalid_thresholds = summary[
        (
            summary["hours_ge_38"]
            > summary["hours_ge_32"]
        )
        |
        (
            summary["hours_ge_32"]
            > summary["hours_ge_26"]
        )
    ]

    print(
        "\nINVALID THRESHOLD ORDER:",
        len(invalid_thresholds)
    )


    # -----------------------------------------------------
    # PERCENTILE CONSISTENCY
    # -----------------------------------------------------

    invalid_percentiles = summary[
        (
            summary["utci_median_c"]
            > summary["utci_p90_c"]
        )
        |
        (
            summary["utci_p90_c"]
            > summary["utci_p95_c"]
        )
        |
        (
            summary["utci_p95_c"]
            > summary["utci_p99_c"]
        )
        |
        (
            summary["utci_p99_c"]
            > summary["utci_max_c"]
        )
    ]

    print(
        "INVALID PERCENTILE ORDER:",
        len(invalid_percentiles)
    )


    # -----------------------------------------------------
    # COVERAGE
    # -----------------------------------------------------

    print(
        "PARTIAL DOMAIN CITIES:",
        int(
            summary["partial_domain"].sum()
        )
    )


    if len(invalid_thresholds) != 0:
        raise RuntimeError(
            "Threshold ordering failed."
        )

    if len(invalid_percentiles) != 0:
        raise RuntimeError(
            "Percentile ordering failed."
        )

    if summary["partial_domain"].any():
        raise RuntimeError(
            "Partial-domain cities detected."
        )


    print(
        "\nEUROPE CITY RESULT QA: PASS"
    )


if __name__ == "__main__":
    main()