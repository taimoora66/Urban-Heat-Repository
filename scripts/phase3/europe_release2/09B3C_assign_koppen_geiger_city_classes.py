"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09B3C — ASSIGN KÖPPEN-GEIGER CLASSES TO 1,100 FROZEN CITIES

Purpose
-------
Sample the validated historical 1991-2020 Köppen-Geiger 0.01° raster
at the frozen Phase-3 city coordinates and decode the supplied legend.

Scientific rules
----------------
- Use only the validated historical 1991-2020 raster.
- Use the existing frozen city coordinates exactly.
- Use direct raster sampling at the frozen coordinate.
- Preserve the numeric raster code.
- Decode class symbol and textual description from legend.txt.
- Keep Köppen-Geiger categorical; do not create an ordinal severity score.
- Do not manually override "surprising" classifications.
- Do not replace nodata with a nearby class.
- Nodata / unknown codes are flagged for later QA.

Inputs
------
work/phase3_europe_release2/
    analysis/two_regime_audit/two_regime_city_profiles.parquet

    covariates/koppen_geiger/
        historical_1991_2020_0p01/koppen_geiger_0p01.tif
        historical_1991_2020_0p01/legend.txt

    qa/
        step09B3B2_corrected_koppen_crs_validation_qa.json

Outputs
-------
covariates/koppen_geiger/
    city_koppen_geiger.parquet
    city_koppen_geiger.csv

    qa/
        koppen_geiger_class_frequency.csv
        koppen_geiger_family_frequency.csv
        koppen_geiger_subregion_frequency.csv
        koppen_geiger_sampling_flags.csv
        koppen_geiger_sampling_summary.json

qa/
    step09B3C_city_koppen_geiger_assignment_qa.json
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

PROFILE = (
    P3 / "analysis" / "two_regime_audit"
    / "two_regime_city_profiles.parquet"
)

RASTER = (
    P3 / "covariates" / "koppen_geiger"
    / "historical_1991_2020_0p01"
    / "koppen_geiger_0p01.tif"
)

LEGEND = (
    P3 / "covariates" / "koppen_geiger"
    / "historical_1991_2020_0p01"
    / "legend.txt"
)

QA09B3B2 = (
    P3 / "qa"
    / "step09B3B2_corrected_koppen_crs_validation_qa.json"
)

OUT_DIR = P3 / "covariates" / "koppen_geiger"
SCI_QA_DIR = OUT_DIR / "qa"
QA_DIR = P3 / "qa"

FINAL_PARQUET = OUT_DIR / "city_koppen_geiger.parquet"
FINAL_CSV = OUT_DIR / "city_koppen_geiger.csv"

CLASS_FREQ_OUT = SCI_QA_DIR / "koppen_geiger_class_frequency.csv"
FAMILY_FREQ_OUT = SCI_QA_DIR / "koppen_geiger_family_frequency.csv"
SUBREGION_FREQ_OUT = SCI_QA_DIR / "koppen_geiger_subregion_frequency.csv"
FLAGS_OUT = SCI_QA_DIR / "koppen_geiger_sampling_flags.csv"
SUMMARY_OUT = SCI_QA_DIR / "koppen_geiger_sampling_summary.json"

QA_OUT = (
    QA_DIR
    / "step09B3C_city_koppen_geiger_assignment_qa.json"
)

EXPECTED_CITIES = 1100
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19


# Prior deterministic raster samples from Step 09B3B2.
REFERENCE_SAMPLE_CODES = {
    "Milan": 14,
    "Madrid": 7,
    "Venice": 14,
}


def parse_legend(path: Path) -> pd.DataFrame:
    """
    Parse lines like:
        14: Cfa  Temperate, no dry season, hot summer  [200 255 80]
    """
    text = path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    rows = []

    pattern = re.compile(
        r"^\s*(\d+)\s*:\s*"
        r"([A-Za-z]+)\s+"
        r"(.+?)\s*"
        r"\[(\d+)\s+(\d+)\s+(\d+)\]\s*$"
    )

    for line in text.splitlines():

        m = pattern.match(line)

        if not m:
            continue

        code = int(m.group(1))
        symbol = m.group(2).strip()
        description = m.group(3).strip()

        rows.append({
            "koppen_code": code,
            "koppen_class": symbol,
            "koppen_description": description,
            "rgb_r": int(m.group(4)),
            "rgb_g": int(m.group(5)),
            "rgb_b": int(m.group(6)),
            "koppen_family": symbol[0] if symbol else None,
        })

    legend = pd.DataFrame(rows)

    if legend.empty:
        raise RuntimeError(
            "No Köppen-Geiger legend records could be parsed."
        )

    if legend["koppen_code"].duplicated().any():
        raise RuntimeError(
            "Legend contains duplicate numeric class codes."
        )

    if legend["koppen_class"].duplicated().any():
        raise RuntimeError(
            "Legend contains duplicate class symbols."
        )

    return legend.sort_values("koppen_code").reset_index(drop=True)


def sample_raster(cities: pd.DataFrame) -> tuple[pd.DataFrame, dict]:

    coords = list(
        zip(
            cities["scope_longitude"].astype(float),
            cities["scope_latitude"].astype(float),
        )
    )

    with rasterio.open(RASTER) as src:

        raw_samples = list(
            src.sample(
                coords,
                indexes=1,
                masked=False,
            )
        )

        nodata = src.nodata

        meta = {
            "width": int(src.width),
            "height": int(src.height),
            "bands": int(src.count),
            "dtype": str(src.dtypes[0]),
            "crs": str(src.crs),
            "nodata": (
                None
                if nodata is None
                else float(nodata)
            ),
            "bounds": [
                float(src.bounds.left),
                float(src.bounds.bottom),
                float(src.bounds.right),
                float(src.bounds.top),
            ],
            "resolution_degrees": [
                abs(float(src.transform.a)),
                abs(float(src.transform.e)),
            ],
        }

    codes = []

    for sample in raw_samples:

        value = sample[0]

        if value is None:
            codes.append(np.nan)
            continue

        value = float(value)

        if not np.isfinite(value):
            codes.append(np.nan)
            continue

        codes.append(int(value))

    sampled = cities.copy()
    sampled["koppen_code"] = codes

    sampled["koppen_is_nodata"] = (
        sampled["koppen_code"].isna()
    )

    if nodata is not None:
        sampled["koppen_is_nodata"] = (
            sampled["koppen_is_nodata"]
            | sampled["koppen_code"].eq(int(nodata))
        )

    return sampled, meta


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09B3C — ASSIGN KÖPPEN-GEIGER CITY CLASSES")
    print("=" * 100)

    for p, label in [
        (PROFILE, "frozen city profile"),
        (RASTER, "validated 1991-2020 Köppen raster"),
        (LEGEND, "Köppen legend"),
        (QA09B3B2, "09B3B2 QA"),
    ]:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{p}"
            )

    q3b2 = json.loads(
        QA09B3B2.read_text(
            encoding="utf-8"
        )
    )

    if q3b2.get("status") != "PASS":
        raise RuntimeError(
            "09B3B2 must PASS before 09B3C."
        )

    SCI_QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    cities = (
        pd.read_parquet(PROFILE)[
            [
                "city_id",
                "city_name",
                "country",
                "un_m49_subregion",
                "population_2025",
                "scope_latitude",
                "scope_longitude",
                "regime",
            ]
        ]
        .drop_duplicates("city_id")
        .sort_values("city_id")
        .reset_index(drop=True)
    )

    if len(cities) != EXPECTED_CITIES:
        raise RuntimeError(
            f"Expected {EXPECTED_CITIES} cities; "
            f"found {len(cities)}."
        )

    print("\nA. LEGEND PARSING")
    print("-" * 100)

    legend = parse_legend(
        LEGEND
    )

    print("Legend classes:", len(legend))

    print(
        legend[
            [
                "koppen_code",
                "koppen_class",
                "koppen_description",
                "koppen_family",
            ]
        ].to_string(
            index=False
        )
    )

    # --------------------------------------------------------------
    # Sample all frozen coordinates
    # --------------------------------------------------------------

    print("\nB. RASTER SAMPLING")
    print("-" * 100)

    sampled, raster_meta = sample_raster(
        cities
    )

    print("Cities sampled :", len(sampled))
    print(
        "Raw nodata     :",
        int(
            sampled[
                "koppen_is_nodata"
            ].sum()
        ),
    )

    decoded = sampled.merge(
        legend,
        on="koppen_code",
        how="left",
        validate="many_to_one",
    )

    decoded["koppen_unknown_code"] = (
        ~decoded["koppen_is_nodata"]
        & decoded["koppen_class"].isna()
    )

    decoded["koppen_valid_assignment"] = (
        ~decoded["koppen_is_nodata"]
        & ~decoded["koppen_unknown_code"]
        & decoded["koppen_class"].notna()
    )

    print(
        "Valid decoded  :",
        int(
            decoded[
                "koppen_valid_assignment"
            ].sum()
        ),
    )

    print(
        "Unknown codes  :",
        int(
            decoded[
                "koppen_unknown_code"
            ].sum()
        ),
    )

    # --------------------------------------------------------------
    # Deterministic reference samples
    # --------------------------------------------------------------

    print("\nC. REFERENCE SAMPLE REPRODUCTION")
    print("-" * 100)

    reference_checks = {}

    for city_name, expected_code in REFERENCE_SAMPLE_CODES.items():

        m = decoded[
            decoded["city_name"]
            .astype(str)
            .str.casefold()
            .eq(
                city_name.casefold()
            )
        ]

        if len(m) != 1:
            reference_checks[
                f"{city_name}_present_once"
            ] = False

            print(
                f"[FAIL] {city_name}: "
                f"found {len(m)} rows"
            )

            continue

        observed = int(
            m.iloc[0][
                "koppen_code"
            ]
        )

        ok = (
            observed
            == expected_code
        )

        reference_checks[
            f"{city_name}_code_{expected_code}"
        ] = ok

        print(
            f"[{'PASS' if ok else 'FAIL'}] "
            f"{city_name}: "
            f"expected={expected_code}, "
            f"observed={observed}, "
            f"class={m.iloc[0]['koppen_class']}"
        )

    # --------------------------------------------------------------
    # Flags
    # --------------------------------------------------------------

    print("\nD. SAMPLING FLAGS")
    print("-" * 100)

    flags = decoded[
        decoded[
            "koppen_is_nodata"
        ]
        | decoded[
            "koppen_unknown_code"
        ]
    ].copy()

    if len(flags):

        flags[
            [
                "city_id",
                "city_name",
                "country",
                "scope_latitude",
                "scope_longitude",
                "koppen_code",
                "koppen_is_nodata",
                "koppen_unknown_code",
            ]
        ].to_csv(
            FLAGS_OUT,
            index=False,
        )

        print(
            flags[
                [
                    "city_name",
                    "country",
                    "scope_latitude",
                    "scope_longitude",
                    "koppen_code",
                    "koppen_is_nodata",
                    "koppen_unknown_code",
                ]
            ].to_string(
                index=False
            )
        )

    else:

        pd.DataFrame(
            columns=[
                "city_id",
                "city_name",
                "country",
                "scope_latitude",
                "scope_longitude",
                "koppen_code",
                "koppen_is_nodata",
                "koppen_unknown_code",
            ]
        ).to_csv(
            FLAGS_OUT,
            index=False,
        )

        print("No nodata or unknown-code city samples.")

    # --------------------------------------------------------------
    # Frequencies
    # --------------------------------------------------------------

    print("\nE. CLASS FREQUENCY")
    print("-" * 100)

    class_freq = (
        decoded[
            decoded[
                "koppen_valid_assignment"
            ]
        ]
        .groupby(
            [
                "koppen_code",
                "koppen_class",
                "koppen_description",
                "koppen_family",
            ],
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            )
        )
        .reset_index()
    )

    class_freq[
        "share"
    ] = (
        class_freq[
            "cities"
        ]
        / EXPECTED_CITIES
    )

    class_freq = class_freq.sort_values(
        [
            "cities",
            "koppen_code",
        ],
        ascending=[
            False,
            True,
        ],
    )

    class_freq.to_csv(
        CLASS_FREQ_OUT,
        index=False,
    )

    print(
        class_freq.to_string(
            index=False
        )
    )

    print("\nF. CLIMATE-FAMILY FREQUENCY")
    print("-" * 100)

    family_freq = (
        decoded[
            decoded[
                "koppen_valid_assignment"
            ]
        ]
        .groupby(
            "koppen_family",
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            )
        )
        .reset_index()
    )

    family_freq[
        "share"
    ] = (
        family_freq[
            "cities"
        ]
        / EXPECTED_CITIES
    )

    family_freq = family_freq.sort_values(
        "cities",
        ascending=False,
    )

    family_freq.to_csv(
        FAMILY_FREQ_OUT,
        index=False,
    )

    print(
        family_freq.to_string(
            index=False
        )
    )

    # --------------------------------------------------------------
    # Subregion × class table
    # --------------------------------------------------------------

    print("\nG. SUBREGIONAL CLASS FREQUENCY")
    print("-" * 100)

    subregion_freq = (
        decoded[
            decoded[
                "koppen_valid_assignment"
            ]
        ]
        .groupby(
            [
                "un_m49_subregion",
                "koppen_class",
            ],
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            )
        )
        .reset_index()
    )

    subregion_total = (
        decoded.groupby(
            "un_m49_subregion",
            dropna=False,
        )["city_id"]
        .nunique()
        .rename(
            "subregion_total"
        )
        .reset_index()
    )

    subregion_freq = (
        subregion_freq.merge(
            subregion_total,
            on="un_m49_subregion",
            how="left",
            validate="many_to_one",
        )
    )

    subregion_freq[
        "within_subregion_share"
    ] = (
        subregion_freq[
            "cities"
        ]
        / subregion_freq[
            "subregion_total"
        ]
    )

    subregion_freq.to_csv(
        SUBREGION_FREQ_OUT,
        index=False,
    )

    print(
        subregion_freq.sort_values(
            [
                "un_m49_subregion",
                "cities",
            ],
            ascending=[
                True,
                False,
            ],
        ).to_string(
            index=False
        )
    )

    # --------------------------------------------------------------
    # NIGHT/DAY counts only — no scientific interpretation yet
    # --------------------------------------------------------------

    print("\nH. STRICT-PROFILE CLASS INVENTORY")
    print("-" * 100)

    strict_inventory = (
        decoded[
            decoded[
                "regime"
            ].isin(
                [
                    "STRICT_NIGHT_DOMINANT",
                    "STRICT_DAY_DOMINANT",
                ]
            )
        ]
        .groupby(
            [
                "regime",
                "koppen_class",
            ],
            dropna=False,
        )
        .agg(
            cities=(
                "city_id",
                "nunique",
            )
        )
        .reset_index()
    )

    print(
        strict_inventory.sort_values(
            [
                "regime",
                "cities",
            ],
            ascending=[
                True,
                False,
            ],
        ).to_string(
            index=False
        )
    )

    # --------------------------------------------------------------
    # Coordinate integrity
    # --------------------------------------------------------------

    coord_check = cities.merge(
        decoded[
            [
                "city_id",
                "scope_latitude",
                "scope_longitude",
            ]
        ],
        on="city_id",
        how="left",
        suffixes=(
            "_frozen",
            "_sampled",
        ),
        validate="one_to_one",
    )

    coordinates_same = bool(
        np.allclose(
            coord_check[
                "scope_latitude_frozen"
            ],
            coord_check[
                "scope_latitude_sampled"
            ],
            rtol=0,
            atol=1e-12,
        )
        and
        np.allclose(
            coord_check[
                "scope_longitude_frozen"
            ],
            coord_check[
                "scope_longitude_sampled"
            ],
            rtol=0,
            atol=1e-12,
        )
    )

    night_n = int(
        (
            decoded[
                "regime"
            ]
            == "STRICT_NIGHT_DOMINANT"
        ).sum()
    )

    day_n = int(
        (
            decoded[
                "regime"
            ]
            == "STRICT_DAY_DOMINANT"
        ).sum()
    )

    valid_count = int(
        decoded[
            "koppen_valid_assignment"
        ].sum()
    )

    nodata_count = int(
        decoded[
            "koppen_is_nodata"
        ].sum()
    )

    unknown_count = int(
        decoded[
            "koppen_unknown_code"
        ].sum()
    )

    # --------------------------------------------------------------
    # QA
    # --------------------------------------------------------------

    qa = {
        "09B3B2_pass":
            q3b2.get(
                "status"
            )
            == "PASS",

        "city_rows_1100":
            len(cities)
            == EXPECTED_CITIES,

        "city_ids_unique":
            cities[
                "city_id"
            ].is_unique,

        "legend_records_nonzero":
            len(legend)
            > 0,

        "legend_codes_unique":
            legend[
                "koppen_code"
            ].is_unique,

        "sampled_rows_1100":
            len(decoded)
            == EXPECTED_CITIES,

        "sampled_city_ids_unique":
            decoded[
                "city_id"
            ].is_unique,

        "coordinates_unchanged":
            coordinates_same,

        "all_reference_samples_reproduced":
            (
                len(
                    reference_checks
                )
                > 0
                and all(
                    bool(v)
                    for v in reference_checks.values()
                )
            ),

        "night_group_68":
            night_n
            == EXPECTED_NIGHT,

        "day_group_19":
            day_n
            == EXPECTED_DAY,

        "no_unknown_codes":
            unknown_count
            == 0,

        # Strict freeze criterion:
        # We only publish the authoritative file automatically if every
        # frozen point returns a direct valid land class.
        "no_nodata_city_samples":
            nodata_count
            == 0,

        "all_1100_valid_assignments":
            valid_count
            == EXPECTED_CITIES,

        "class_frequency_written":
            CLASS_FREQ_OUT.exists(),

        "family_frequency_written":
            FAMILY_FREQ_OUT.exists(),

        "subregion_frequency_written":
            SUBREGION_FREQ_OUT.exists(),

        "flags_output_written":
            FLAGS_OUT.exists(),

        "classes_kept_categorical":
            True,

        "no_ordinal_climate_score_created":
            True,

        "no_manual_class_override":
            True,

        "no_nearest_cell_substitution":
            True,

        "no_city_regeocoding":
            True,

        "no_model_fitted":
            True,

        "no_causal_claim":
            True,
    }

    qa = {
        k: bool(v)
        for k, v
        in qa.items()
    }

    failed = [
        k
        for k, v
        in qa.items()
        if not v
    ]

    print("\nI. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    # --------------------------------------------------------------
    # Always write diagnostic summary
    # --------------------------------------------------------------

    summary = {
        "release":
            "Europe Release 2",

        "step":
            "09B3C",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            (
                "PASS"
                if not failed
                else "REVIEW_REQUIRED"
            ),

        "source": {
            "dataset":
                "Köppen-Geiger high-resolution climate classification",

            "publication":
                "Beck et al. (2023)",

            "doi":
                "10.1038/s41597-023-02549-6",

            "distribution_label":
                "V3",

            "period":
                "1991-2020",

            "resolution":
                "0.01 degree",

            "sampling_method":
                "direct raster sample at frozen city coordinate",
        },

        "raster_metadata":
            raster_meta,

        "cities":
            int(
                len(decoded)
            ),

        "valid_assignments":
            valid_count,

        "nodata_samples":
            nodata_count,

        "unknown_codes":
            unknown_count,

        "distinct_classes_present":
            int(
                decoded.loc[
                    decoded[
                        "koppen_valid_assignment"
                    ],
                    "koppen_class",
                ].nunique()
            ),

        "distinct_families_present":
            int(
                decoded.loc[
                    decoded[
                        "koppen_valid_assignment"
                    ],
                    "koppen_family",
                ].nunique()
            ),

        "reference_checks":
            {
                k: bool(v)
                for k, v
                in reference_checks.items()
            },

        "guardrail": (
            "No nodata point or surprising climate class is manually replaced. "
            "Any such case must be reviewed in a separate boundary-sensitivity step."
        ),
    }

    SUMMARY_OUT.write_text(
        json.dumps(
            summary,
            indent=2,
        ),
        encoding="utf-8",
    )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09B3C",

                "status":
                    (
                        "PASS"
                        if not failed
                        else "REVIEW_REQUIRED"
                    ),

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "outputs": {
                    "class_frequency":
                        str(
                            CLASS_FREQ_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "family_frequency":
                        str(
                            FAMILY_FREQ_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "subregion_frequency":
                        str(
                            SUBREGION_FREQ_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "sampling_flags":
                        str(
                            FLAGS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "sampling_summary":
                        str(
                            SUMMARY_OUT.relative_to(
                                ROOT
                            )
                        ),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:
        print(
            "\nSTEP 09B3C REQUIRES REVIEW."
        )

        print(
            "The sampled results and flags were preserved, but the "
            "authoritative city_koppen_geiger files were NOT frozen."
        )

        print(
            "\nFailed checks:"
        )

        for x in failed:
            print(
                " -",
                x,
            )

        raise RuntimeError(
            "STEP 09B3C QA FAILED / REVIEW REQUIRED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    # --------------------------------------------------------------
    # Freeze authoritative city-level output only on clean PASS
    # --------------------------------------------------------------

    final_columns = [
        "city_id",
        "city_name",
        "country",
        "un_m49_subregion",
        "population_2025",
        "scope_latitude",
        "scope_longitude",
        "koppen_code",
        "koppen_class",
        "koppen_description",
        "koppen_family",
        "rgb_r",
        "rgb_g",
        "rgb_b",
        "koppen_valid_assignment",
    ]

    final = decoded[
        final_columns
    ].copy()

    final.to_parquet(
        FINAL_PARQUET,
        index=False,
    )

    final.to_csv(
        FINAL_CSV,
        index=False,
    )

    # Update QA outputs after final files are frozen.
    qa_record = json.loads(
        QA_OUT.read_text(
            encoding="utf-8"
        )
    )

    qa_record["outputs"][
        "final_parquet"
    ] = str(
        FINAL_PARQUET.relative_to(
            ROOT
        )
    )

    qa_record["outputs"][
        "final_csv"
    ] = str(
        FINAL_CSV.relative_to(
            ROOT
        )
    )

    QA_OUT.write_text(
        json.dumps(
            qa_record,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nFINAL OUTPUTS")
    print("-" * 100)

    print(FINAL_PARQUET)
    print(FINAL_CSV)
    print(SUMMARY_OUT)
    print(QA_OUT)

    print("\n" + "=" * 100)
    print("STEP 09B3C COMPLETE — 1,100 CITY CLIMATE CLASSES FROZEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
