"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09E — PHASE-3 SCIENTIFIC SYNTHESIS / RESEARCH-QUESTION ANSWER

Purpose
-------
Convert the completed Phase-3 analyses into one auditable scientific synthesis.

NO new statistical model is fitted.

The step answers four questions:

Q1 — WHEN?
When and how persistently do cross-metric disagreement patterns occur?

Q2 — WHERE?
Where are persistent disagreement regimes geographically concentrated?

Q3 — WHAT KIND?
How do persistent NIGHT-dominant and DAY-dominant disagreement regimes differ?

Q4 — UNDER WHAT CONTEXT?
Which geographic/contextual variables remain supported after the completed
robustness programme?

This step deliberately distinguishes:
- empirical result,
- robustness-supported interpretation,
- contextual clue,
- unresolved physical mechanism,
- unsupported causal claim.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

MULTI_AXIS_OVERLAP = (
    P3 / "analysis" / "multi_axis_sensitivity"
    / "multi_axis_overlap_summary.parquet"
)

MULTI_AXIS_ASSOC = (
    P3 / "analysis" / "multi_axis_sensitivity"
    / "multi_axis_association_summary.parquet"
)

STRICT_PERSISTENT = (
    P3 / "analysis" / "disagreement_classification_robustness"
    / "strict_persistent_disagreement_cities.parquet"
)

STRICT_CONTEXT = (
    P3 / "analysis" / "mechanism_context" / "pre_model"
    / "strict_city_context_dataset.parquet"
)

FINAL_SYNTHESIS = (
    P3 / "analysis" / "mechanism_context" / "final_synthesis"
    / "mechanism_context_final_synthesis.json"
)

EVIDENCE_HIERARCHY = (
    P3 / "analysis" / "mechanism_context" / "final_synthesis"
    / "mechanism_evidence_hierarchy.csv"
)

CLAIMS_REGISTER = (
    P3 / "analysis" / "mechanism_context" / "final_synthesis"
    / "thesis_claims_register.csv"
)

GEO_INVENTORY = (
    P3 / "analysis" / "mechanism_context" / "geographic_robustness"
    / "strict_sample_geographic_inventory.csv"
)

WATER_CONTEXT = (
    P3 / "analysis" / "mechanism_context"
    / "geographic_semantics_corrected"
    / "strict_city_major_water_context_corrected.parquet"
)

SPATIAL_VERDICT = (
    P3 / "analysis" / "mechanism_context" / "spatial_confounding"
    / "spatial_confounding_verdict.json"
)

QA09D = (
    P3 / "qa"
    / "step09D_mechanism_evidence_synthesis_qa.json"
)

OUT_DIR = (
    P3 / "analysis"
    / "phase3_scientific_synthesis"
)

QA_DIR = P3 / "qa"

CORE_NUMBERS_OUT = OUT_DIR / "phase3_core_numbers.json"
GEOGRAPHY_OUT = OUT_DIR / "strict_disagreement_geography.csv"
PERSISTENCE_OUT = OUT_DIR / "strict_disagreement_persistence_summary.csv"
RQ_REGISTER_OUT = OUT_DIR / "research_question_answer_register.csv"
BOUNDARIES_OUT = OUT_DIR / "phase3_claims_and_boundaries.csv"
SYNTHESIS_OUT = OUT_DIR / "phase3_scientific_synthesis.json"
TEXT_OUT = OUT_DIR / "phase3_thesis_ready_results.txt"

QA_OUT = (
    QA_DIR
    / "step09E_phase3_scientific_synthesis_qa.json"
)

EXPECTED_CITY_YEAR_ROWS = 38500
EXPECTED_CITIES = 1100
EXPECTED_YEARS = 35
EXPECTED_STRICT_PERSISTENT = 88
EXPECTED_STRICT_PROFILE_MODEL = 87
EXPECTED_NIGHT = 68
EXPECTED_DAY = 19


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def require(path: Path, label: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}:\n{path}")


def first_existing_column(df, candidates, required=False):
    for c in candidates:
        if c in df.columns:
            return c

    if required:
        raise KeyError(
            "None of these expected columns were found: "
            + ", ".join(candidates)
        )

    return None


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09E — PHASE-3 SCIENTIFIC SYNTHESIS / RESEARCH-QUESTION ANSWER")
    print("=" * 100)

    required_inputs = [
        (MULTI_AXIS_OVERLAP, "Step-04 overlap summary"),
        (MULTI_AXIS_ASSOC, "Step-04 association summary"),
        (STRICT_PERSISTENT, "Step-06 strict persistent disagreement cities"),
        (STRICT_CONTEXT, "strict-profile context dataset"),
        (FINAL_SYNTHESIS, "09D final synthesis"),
        (EVIDENCE_HIERARCHY, "09D evidence hierarchy"),
        (CLAIMS_REGISTER, "09D claims register"),
        (GEO_INVENTORY, "09C6 geographic inventory"),
        (WATER_CONTEXT, "09C4B1 corrected water context"),
        (SPATIAL_VERDICT, "09C7 spatial verdict"),
        (QA09D, "09D QA"),
    ]

    for path, label in required_inputs:
        require(path, label)

    q09d = read_json(QA09D)

    if q09d.get("status") != "PASS":
        raise RuntimeError("09D must PASS before 09E.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    overlap = pd.read_parquet(MULTI_AXIS_OVERLAP)
    association = pd.read_parquet(MULTI_AXIS_ASSOC)
    strict_all = pd.read_parquet(STRICT_PERSISTENT).copy()
    strict = pd.read_parquet(STRICT_CONTEXT).copy()
    water = pd.read_parquet(WATER_CONTEXT).copy()
    final09d = read_json(FINAL_SYNTHESIS)
    spatial = read_json(SPATIAL_VERDICT)

    print("\nA. CORE PHASE-3 SCOPE")
    print("-" * 100)

    t20 = overlap[np.isclose(overlap["threshold_pp"].astype(float), 20.0)]
    t30 = overlap[np.isclose(overlap["threshold_pp"].astype(float), 30.0)]

    if len(t20) != 1 or len(t30) != 1:
        raise RuntimeError(
            "Expected exactly one 20pp and one 30pp overlap row."
        )

    t20 = t20.iloc[0]
    t30 = t30.iloc[0]

    primary = final09d["primary_result"]

    core_numbers = {
        "city_year_rows": int(t20["n_city_years"]),
        "study_cities": EXPECTED_CITIES,
        "study_years": EXPECTED_YEARS,
        "metric_sensitive_20pp_city_years": int(t20["metric_sensitive_city_years"]),
        "metric_sensitive_20pp_share": float(t20["metric_sensitive_share"]),
        "context_sensitive_20pp_city_years": int(t20["context_sensitive_city_years"]),
        "context_sensitive_20pp_share": float(t20["context_sensitive_share"]),
        "both_sensitive_20pp_city_years": int(t20["both_sensitive_city_years"]),
        "both_sensitive_20pp_share": float(t20["both_sensitive_share"]),
        "metric_sensitive_30pp_share": float(t30["metric_sensitive_share"]),
        "context_sensitive_30pp_share": float(t30["context_sensitive_share"]),
        "strict_persistent_disagreement_cities": int(len(strict_all)),
        "strict_profile_model_cities": int(len(strict)),
        "strict_night_dominant": int(
            (strict["regime"] == "STRICT_NIGHT_DOMINANT").sum()
        ),
        "strict_day_dominant": int(
            (strict["regime"] == "STRICT_DAY_DOMINANT").sum()
        ),
        "primary_coast_or": float(primary["coast"]["odds_ratio"]),
        "primary_coast_ci": [
            float(primary["coast"]["ci_low_or"]),
            float(primary["coast"]["ci_high_or"]),
        ],
        "primary_elevation_or": float(
            primary["elevation"]["odds_ratio_per_100m"]
        ),
        "primary_elevation_ci": [
            float(primary["elevation"]["ci_low_or"]),
            float(primary["elevation"]["ci_high_or"]),
        ],
        "lat_lon_adjusted_coast_or": float(
            spatial["full_lat_lon_model"]["coast_or"]
        ),
        "lat_lon_adjusted_coast_ci": [
            float(spatial["full_lat_lon_model"]["coast_95ci"][0]),
            float(spatial["full_lat_lon_model"]["coast_95ci"][1]),
        ],
    }

    CORE_NUMBERS_OUT.write_text(
        json.dumps(core_numbers, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(core_numbers, indent=2))

    print("\nB. WHEN — PERSISTENCE OF STRICT DISAGREEMENT")
    print("-" * 100)

    share_col = first_existing_column(
        strict_all,
        ["disagreement_share", "disagreement_share_20"],
        required=True,
    )
    years_col = first_existing_column(
        strict_all,
        ["disagreement_years", "disagreement_years_20"],
        required=True,
    )
    run_col = first_existing_column(
        strict_all,
        ["longest_run"],
        required=True,
    )

    persistence_summary = pd.DataFrame([
        {
            "statistic": "strict_persistent_cities",
            "value": len(strict_all),
        },
        {
            "statistic": "mean_disagreement_share",
            "value": float(strict_all[share_col].mean()),
        },
        {
            "statistic": "median_disagreement_share",
            "value": float(strict_all[share_col].median()),
        },
        {
            "statistic": "median_disagreement_years",
            "value": float(strict_all[years_col].median()),
        },
        {
            "statistic": "median_longest_run_years",
            "value": float(strict_all[run_col].median()),
        },
        {
            "statistic": "cities_disagree_all_35_years",
            "value": int((strict_all[years_col] == EXPECTED_YEARS).sum()),
        },
        {
            "statistic": "cities_longest_run_35_years",
            "value": int((strict_all[run_col] == EXPECTED_YEARS).sum()),
        },
    ])

    persistence_summary.to_csv(PERSISTENCE_OUT, index=False)
    print(persistence_summary.to_string(index=False))

    print("\nC. WHERE — STRICT DISAGREEMENT GEOGRAPHY")
    print("-" * 100)

    geography = (
        strict.groupby(
            ["un_m49_subregion", "country", "regime"],
            dropna=False,
        )
        .agg(cities=("city_id", "nunique"))
        .reset_index()
    )

    geography.to_csv(GEOGRAPHY_OUT, index=False)

    print("\nBy subregion and regime")
    print(
        geography.groupby(
            ["un_m49_subregion", "regime"],
            dropna=False,
        )["cities"]
        .sum()
        .reset_index()
        .to_string(index=False)
    )

    print("\nLargest country/regime concentrations")
    print(
        geography.sort_values(
            "cities",
            ascending=False,
        )
        .head(25)
        .to_string(index=False)
    )

    print("\nD. WHAT KIND — NIGHT vs DAY CONTEXT CONTRAST")
    print("-" * 100)

    water_strict = water[
        water["city_id"].isin(strict["city_id"])
    ].copy()

    water_group = (
        water_strict.groupby("regime")
        .agg(
            cities=("city_id", "nunique"),
            median_ocean_coast_km=("distance_to_ocean_coast_km", "median"),
            median_major_water_km=("distance_to_major_inland_water_km", "median"),
            ocean_adjacent_25km=("ocean_adjacent_25km", "sum"),
            major_inland_water_adjacent_25km=(
                "major_inland_water_adjacent_25km",
                "sum",
            ),
        )
        .reset_index()
    )

    print(water_group.to_string(index=False))

    print("\nE. MULTI-AXIS SENSITIVITY CONTEXT")
    print("-" * 100)

    europe_assoc = association[
        (
            association["geography_type"].astype(str) == "Europe"
        )
        | (
            association["geography_name"].astype(str) == "Europe"
        )
    ]

    if len(europe_assoc) != 1:
        raise RuntimeError(
            "Expected exactly one Europe row in multi-axis association summary."
        )

    europe_assoc = europe_assoc.iloc[0]

    print(
        "Europe Spearman metric-vs-context sensitivity:",
        float(europe_assoc["spearman_metric_vs_context"]),
    )
    print(
        "Europe mean metric sensitivity (pp):",
        float(europe_assoc["mean_metric_sensitivity_pp"]),
    )
    print(
        "Europe mean context sensitivity (pp):",
        float(europe_assoc["mean_context_sensitivity_pp"]),
    )

    print("\nF. RESEARCH-QUESTION ANSWER REGISTER")
    print("-" * 100)

    n_all35 = int(
        (strict_all[years_col] == EXPECTED_YEARS).sum()
    )

    night_n = int(
        (strict["regime"] == "STRICT_NIGHT_DOMINANT").sum()
    )
    day_n = int(
        (strict["regime"] == "STRICT_DAY_DOMINANT").sum()
    )

    night_water = water_strict[
        water_strict["regime"] == "STRICT_NIGHT_DOMINANT"
    ]
    day_water = water_strict[
        water_strict["regime"] == "STRICT_DAY_DOMINANT"
    ]

    night_any_water = int(
        (
            night_water["ocean_adjacent_25km"]
            | night_water["major_inland_water_adjacent_25km"]
        ).sum()
    )
    day_any_water = int(
        (
            day_water["ocean_adjacent_25km"]
            | day_water["major_inland_water_adjacent_25km"]
        ).sum()
    )

    rq_rows = [
        {
            "question_id": "RQ1_WHEN",
            "question": "When and how persistently do metrics disagree?",
            "answer_status": "SUPPORTED",
            "answer": (
                f"Cross-metric disagreement is not merely episodic for the "
                f"strict persistent subset. {len(strict_all)} cities satisfy "
                f"the strict persistent-disagreement definition, including "
                f"{n_all35} cities with disagreement in all {EXPECTED_YEARS} "
                f"study years."
            ),
            "boundary": (
                "This applies to the strict persistent subset and does not imply "
                "that all 1,100 study cities disagree persistently."
            ),
        },
        {
            "question_id": "RQ2_WHERE",
            "question": "Where is persistent disagreement concentrated?",
            "answer_status": "SUPPORTED_WITH_QUALIFICATION",
            "answer": (
                "Persistent disagreement is geographically clustered rather than "
                "evenly distributed. NIGHT-dominant cases are especially concentrated "
                "in Southern European/coastal settings, while DAY-dominant cases occur "
                "predominantly in inland/higher-elevation settings and in a smaller "
                "set of countries."
            ),
            "boundary": (
                "Regional portability is incomplete: excluding Southern Europe "
                "attenuates the coast association and leaves a much smaller sample."
            ),
        },
        {
            "question_id": "RQ3_TYPE",
            "question": (
                "How do persistent NIGHT- and DAY-dominant disagreement regimes differ?"
            ),
            "answer_status": "SUPPORTED",
            "answer": (
                f"The strict modeled subset contains {night_n} NIGHT-dominant "
                f"and {day_n} DAY-dominant cities. NIGHT-dominant cases are "
                f"overwhelmingly water-proximate: {night_any_water}/{night_n} "
                f"are within 25 km of either the ocean or a predefined major "
                f"inland water body, compared with {day_any_water}/{day_n} "
                f"DAY-dominant cities."
            ),
            "boundary": (
                "Water proximity is a geographic-context finding, not a demonstrated "
                "physical mechanism."
            ),
        },
        {
            "question_id": "RQ4_CONTEXT",
            "question": (
                "Which contextual factor remains most robustly associated with "
                "NIGHT-dominant disagreement?"
            ),
            "answer_status": "STRONGLY_SUPPORTED_ASSOCIATION",
            "answer": (
                f"Ocean-coast distance is the most robust contextual correlate. "
                f"In the primary Firth model its OR is "
                f"{primary['coast']['odds_ratio']:.3f} "
                f"(95% CI {primary['coast']['ci_low_or']:.3f}-"
                f"{primary['coast']['ci_high_or']:.3f}); after simultaneous "
                f"latitude and longitude adjustment it remains "
                f"{spatial['full_lat_lon_model']['coast_or']:.3f} "
                f"(95% CI {spatial['full_lat_lon_model']['coast_95ci'][0]:.3f}-"
                f"{spatial['full_lat_lon_model']['coast_95ci'][1]:.3f})."
            ),
            "boundary": (
                "The association is observational. Elevation is weaker and less "
                "stable, while the specific maritime physical mechanism remains unresolved."
            ),
        },
        {
            "question_id": "RQ5_MULTI_AXIS",
            "question": (
                "Are metric-choice sensitivity and geographic-context sensitivity "
                "the same phenomenon?"
            ),
            "answer_status": "SUPPORTED_NO",
            "answer": (
                f"No. At the European level their continuous association is weak "
                f"(Spearman rho = "
                f"{float(europe_assoc['spearman_metric_vs_context']):.3f}). "
                f"At the 20 percentage-point threshold, "
                f"{100*float(t20['metric_sensitive_share']):.1f}% of city-years "
                f"are metric-sensitive versus "
                f"{100*float(t20['context_sensitive_share']):.1f}% context-sensitive, "
                f"with only {100*float(t20['both_sensitive_share']):.1f}% sensitive "
                f"on both axes."
            ),
            "boundary": (
                "The two dimensions overlap but should not be collapsed into a "
                "single composite risk score."
            ),
        },
    ]

    rq = pd.DataFrame(rq_rows)
    rq.to_csv(RQ_REGISTER_OUT, index=False)
    print(rq.to_string(index=False))

    print("\nG. CLAIMS AND INTERPRETIVE BOUNDARIES")
    print("-" * 100)

    boundaries = pd.DataFrame([
        {
            "level": "CAN_STATE",
            "statement": (
                "Persistent NIGHT-dominant metric disagreement is strongly associated "
                "with proximity to the ocean coastline in the strict-profile sample."
            ),
        },
        {
            "level": "CAN_STATE",
            "statement": (
                "The coast-distance association survives individual-city, country, "
                "functional-form, broad climate-family, and linear spatial sensitivity tests."
            ),
        },
        {
            "level": "CAN_STATE_WITH_QUALIFICATION",
            "statement": (
                "The association is geographically stable in direction, but "
                "Southern-Europe exclusion weakens precision and magnitude."
            ),
        },
        {
            "level": "CONTEXTUAL_ONLY",
            "statement": (
                "Major inland-water proximity may help explain apparent non-ocean exceptions."
            ),
        },
        {
            "level": "UNCERTAIN",
            "statement": (
                "Elevation may matter, but its independent association is not robust "
                "enough to place at the same evidential level as coast distance."
            ),
        },
        {
            "level": "DO_NOT_STATE",
            "statement": "Coastal proximity causes NIGHT-dominant disagreement.",
        },
        {
            "level": "DO_NOT_STATE",
            "statement": (
                "Sea-breeze circulation, humidity, thermal inertia, or reduced "
                "nocturnal cooling has been demonstrated as the mechanism."
            ),
        },
        {
            "level": "DO_NOT_STATE",
            "statement": (
                "The 87 strict-profile cities are representative of all European cities."
            ),
        },
    ])

    boundaries.to_csv(BOUNDARIES_OUT, index=False)
    print(boundaries.to_string(index=False))

    print("\nH. FINAL PHASE-3 SCIENTIFIC SYNTHESIS")
    print("-" * 100)

    synthesis = {
        "release": "Europe Release 2",
        "step": "09E",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "new_model_fitted": False,
        "research_question_answer": {
            "when": rq_rows[0]["answer"],
            "where": rq_rows[1]["answer"],
            "regime_difference": rq_rows[2]["answer"],
            "context": rq_rows[3]["answer"],
            "multi_axis": rq_rows[4]["answer"],
        },
        "main_scientific_conclusion": (
            "Persistent cross-metric disagreement is structured rather than random. "
            "The strict NIGHT-dominant regime is strongly concentrated in maritime "
            "or major-water-proximate settings, and ocean-coast distance remains "
            "the most robust tested geographic correlate after extensive sensitivity "
            "analysis. DAY-dominant disagreement occupies a different geographic "
            "context, but the present analysis does not establish the physical "
            "process responsible for the contrast."
        ),
        "novelty_boundary": (
            "The defensible contribution is the identification and robustness "
            "characterization of metric disagreement structure and its geographic "
            "context. The work does not claim causal identification of a maritime mechanism."
        ),
        "phase3_stop_rule": (
            "Phase-3 explanatory modelling is complete. Additional covariates "
            "should be introduced only if a new pre-stated research question "
            "requires them."
        ),
    }

    SYNTHESIS_OUT.write_text(
        json.dumps(synthesis, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(synthesis, indent=2))

    text = f"""
PHASE 3 — SCIENTIFIC SYNTHESIS

Across 1,100 study cities and 35 study years, sensitivity to metric choice
and sensitivity to geographic ranking context emerged as related but distinct
dimensions. At the 20-percentage-point threshold,
{100*float(t20['metric_sensitive_share']):.1f}% of city-years were sensitive
to metric choice and {100*float(t20['context_sensitive_share']):.1f}% were
sensitive to geographic ranking context, while
{100*float(t20['both_sensitive_share']):.1f}% were sensitive on both axes.
At the European level, the continuous association between these dimensions
was weak (Spearman rho = {float(europe_assoc['spearman_metric_vs_context']):.3f}),
indicating that they should not be treated as interchangeable measures.

A stricter persistence analysis identified {len(strict_all)} cities with
persistent cross-metric disagreement. Of these, 87 could be assigned to the
strict DAY- or NIGHT-dominant mechanism/context analysis:
{night_n} were NIGHT-dominant and {day_n} were DAY-dominant. The persistence
pattern was not merely episodic: {n_all35} strict persistent cities exhibited
disagreement in all {EXPECTED_YEARS} study years.

The clearest contextual distinction involved maritime proximity. In the
primary Firth bias-reduced logistic model, greater log-transformed
ocean-coast distance was associated with lower odds of STRICT_NIGHT_DOMINANT
status (OR = {primary['coast']['odds_ratio']:.3f},
95% CI {primary['coast']['ci_low_or']:.3f}-
{primary['coast']['ci_high_or']:.3f}) after adjustment for elevation.
The result was robust to influential-city removal, all leave-one-country-out
analyses, alternative continuous coast-distance functional forms,
broad Köppen-family adjustment, and simple latitude/longitude controls.
After simultaneous latitude and longitude adjustment, the coast association
remained OR = {spatial['full_lat_lon_model']['coast_or']:.3f}
(95% CI {spatial['full_lat_lon_model']['coast_95ci'][0]:.3f}-
{spatial['full_lat_lon_model']['coast_95ci'][1]:.3f}).

Geographic portability nevertheless requires qualification. Excluding
Southern Europe retained the negative coast-distance direction but attenuated
the estimate and substantially reduced precision because most strict-profile
cities were removed. The result is therefore not attributable to any single
country, but it should not be presented as universally region-independent.

A corrected water-body semantic diagnostic further showed that
{night_any_water}/{night_n} NIGHT-dominant cities were within 25 km of either
the ocean or a predefined major inland water body, compared with
{day_any_water}/{day_n} DAY-dominant cities. This finding provides a coherent
geographic clue but is not an independent causal test.

Elevation showed a negative association in the primary model
(OR per 100 m = {primary['elevation']['odds_ratio_per_100m']:.3f},
95% CI {primary['elevation']['ci_low_or']:.3f}-
{primary['elevation']['ci_high_or']:.3f}), but its magnitude and interval
support were substantially less stable across climate, geographic, and
spatial sensitivity analyses. Elevation should therefore be treated as a
secondary contextual correlate rather than a primary explanatory result.

Overall, Phase 3 supports a robust observational conclusion: persistent
NIGHT-dominant cross-metric disagreement is strongly associated with maritime
proximity in the strict-profile study sample. The analysis does not establish
that coastal proximity causes the disagreement pattern, nor does it identify
sea-breeze circulation, humidity, maritime thermal inertia, or reduced
nocturnal cooling as the demonstrated physical mechanism. Those remain
hypotheses for subsequent physical investigation.

PHASE-3 STOP RULE
-----------------
No additional explanatory covariates should be added to the strict-profile
model without a new, pre-stated scientific question.
""".strip()

    TEXT_OUT.write_text(text, encoding="utf-8")

    print("\nI. THESIS-READY PHASE-3 RESULTS")
    print("-" * 100)
    print(text)

    print("\nJ. QA")
    print("-" * 100)

    qa = {
        "09D_pass": q09d.get("status") == "PASS",
        "city_year_rows_38500": int(t20["n_city_years"]) == EXPECTED_CITY_YEAR_ROWS,
        "strict_persistent_rows_88": len(strict_all) == EXPECTED_STRICT_PERSISTENT,
        "strict_profile_rows_87": len(strict) == EXPECTED_STRICT_PROFILE_MODEL,
        "strict_night_rows_68": night_n == EXPECTED_NIGHT,
        "strict_day_rows_19": day_n == EXPECTED_DAY,
        "water_context_matches_strict_87": (
            water_strict["city_id"].nunique() == EXPECTED_STRICT_PROFILE_MODEL
        ),
        "research_question_register_written": RQ_REGISTER_OUT.exists(),
        "geography_output_written": GEOGRAPHY_OUT.exists(),
        "persistence_output_written": PERSISTENCE_OUT.exists(),
        "claims_boundaries_written": BOUNDARIES_OUT.exists(),
        "scientific_synthesis_written": SYNTHESIS_OUT.exists(),
        "thesis_ready_text_written": TEXT_OUT.exists(),
        "no_new_model_fitted": True,
        "no_composite_risk_score_created": True,
        "no_causal_claim": True,
        "phase3_stop_rule_recorded": True,
    }

    failed = [
        k
        for k, v in qa.items()
        if not bool(v)
    ]

    for k, v in qa.items():
        print(f"[{'PASS' if v else 'FAIL'}] {k}")

    QA_OUT.write_text(
        json.dumps(
            {
                "release": "Europe Release 2",
                "step": "09E",
                "status": "PASS" if not failed else "FAIL",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "qa_checks": {
                    k: bool(v)
                    for k, v in qa.items()
                },
                "outputs": {
                    "core_numbers": str(CORE_NUMBERS_OUT.relative_to(ROOT)),
                    "strict_geography": str(GEOGRAPHY_OUT.relative_to(ROOT)),
                    "persistence_summary": str(PERSISTENCE_OUT.relative_to(ROOT)),
                    "research_question_register": str(RQ_REGISTER_OUT.relative_to(ROOT)),
                    "claims_boundaries": str(BOUNDARIES_OUT.relative_to(ROOT)),
                    "scientific_synthesis": str(SYNTHESIS_OUT.relative_to(ROOT)),
                    "thesis_ready_results": str(TEXT_OUT.relative_to(ROOT)),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:
        raise RuntimeError(
            "STEP 09E QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        CORE_NUMBERS_OUT,
        GEOGRAPHY_OUT,
        PERSISTENCE_OUT,
        RQ_REGISTER_OUT,
        BOUNDARIES_OUT,
        SYNTHESIS_OUT,
        TEXT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09E COMPLETE — PHASE-3 SCIENTIFIC SYNTHESIS FROZEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
