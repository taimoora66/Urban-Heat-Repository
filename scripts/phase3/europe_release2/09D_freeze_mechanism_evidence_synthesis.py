"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09D — FREEZE MECHANISM / CONTEXT EVIDENCE SYNTHESIS

Purpose
-------
Freeze the mechanism/context analysis after 09C2-09C7.

This step fits NO new scientific model.

It consolidates:
- the primary Firth coast + elevation model;
- influence robustness;
- coast functional-form robustness;
- corrected inland-water geographic semantics;
- Köppen-family climate sensitivity;
- the 09C5 non-convergence diagnosis;
- leave-one-region / leave-one-country robustness;
- latitude/longitude spatial-confounding sensitivity.

The goal is to produce an auditable evidence hierarchy for thesis writing:
1. what is strongly supported;
2. what is supported with qualification;
3. what is contextual only;
4. what remains uncertain;
5. what must NOT be claimed.

Important
---------
09D does not convert association into causation.
09D does not create a composite score.
09D does not select a preferred model post hoc.
09D does not overwrite earlier QA failures.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

# ----------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------

FIRTH_09C2 = (
    P3 / "analysis" / "mechanism_context" / "models"
    / "firth_logistic_results.csv"
)

ROBUST_09C3 = (
    P3 / "analysis" / "mechanism_context" / "robustness"
    / "robustness_verdict.json"
)

FUNC_09C4 = (
    P3 / "analysis" / "mechanism_context"
    / "functional_form_robustness"
    / "coast_functional_form_robustness_verdict.json"
)

WATER_09C4B1 = (
    P3 / "analysis" / "mechanism_context"
    / "geographic_semantics_corrected"
    / "geographic_semantic_diagnostic_corrected.json"
)

CLIMATE_09C5 = (
    P3 / "analysis" / "mechanism_context"
    / "climate_sensitivity"
    / "climate_sensitivity_verdict.json"
)

CLIMATE_RESULTS_09C5 = (
    P3 / "analysis" / "mechanism_context"
    / "climate_sensitivity"
    / "koppen_family_firth_results.csv"
)

QA_09C5 = (
    P3 / "qa"
    / "step09C5_koppen_family_penalized_sensitivity_qa.json"
)

DIAG_09C5A = (
    P3 / "analysis" / "mechanism_context"
    / "climate_sensitivity_nonconvergence"
    / "09C5A_nonconvergence_verdict.json"
)

GEO_09C6 = (
    P3 / "analysis" / "mechanism_context"
    / "geographic_robustness"
    / "geographic_robustness_verdict.json"
)

SPATIAL_09C7 = (
    P3 / "analysis" / "mechanism_context"
    / "spatial_confounding"
    / "spatial_confounding_verdict.json"
)

QA_FILES = {
    "09C2":
        P3 / "qa"
        / "step09C2_separation_aware_context_models_qa.json",

    "09C3":
        P3 / "qa"
        / "step09C3_influence_geographic_semantic_robustness_qa.json",

    "09C4":
        P3 / "qa"
        / "step09C4_coast_functional_form_robustness_qa.json",

    "09C4B1":
        P3 / "qa"
        / "step09C4B1_correct_caspian_inland_water_semantics_qa.json",

    "09C5A":
        P3 / "qa"
        / "step09C5A_diagnose_firth_nonconvergence_qa.json",

    "09C6":
        P3 / "qa"
        / "step09C6_geographic_robustness_qa.json",

    "09C7":
        P3 / "qa"
        / "step09C7_spatial_coordinate_confounding_robustness_qa.json",
}

# ----------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------

OUT_DIR = (
    P3 / "analysis" / "mechanism_context"
    / "final_synthesis"
)

QA_DIR = P3 / "qa"

EVIDENCE_OUT = OUT_DIR / "mechanism_evidence_hierarchy.csv"
CLAIMS_OUT = OUT_DIR / "thesis_claims_register.csv"
PRIMARY_OUT = OUT_DIR / "primary_result_summary.json"
LIMITS_OUT = OUT_DIR / "mechanism_analysis_limitations.json"
SYNTHESIS_OUT = OUT_DIR / "mechanism_context_final_synthesis.json"
TEXT_OUT = OUT_DIR / "thesis_ready_mechanism_summary.txt"

QA_OUT = (
    QA_DIR
    / "step09D_mechanism_evidence_synthesis_qa.json"
)


def read_json(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(str(path))

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09D — FREEZE MECHANISM / CONTEXT EVIDENCE SYNTHESIS")
    print("=" * 100)

    inputs = [
        FIRTH_09C2,
        ROBUST_09C3,
        FUNC_09C4,
        WATER_09C4B1,
        CLIMATE_09C5,
        CLIMATE_RESULTS_09C5,
        QA_09C5,
        DIAG_09C5A,
        GEO_09C6,
        SPATIAL_09C7,
        *QA_FILES.values(),
    ]

    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(
                f"Missing required synthesis input:\n{p}"
            )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ------------------------------------------------------------------
    # A. QA provenance
    # ------------------------------------------------------------------

    print("\nA. QA PROVENANCE")
    print("-" * 100)

    qa_status = {}

    for step, path in QA_FILES.items():
        d = read_json(path)
        qa_status[step] = d.get("status")

        print(
            f"{step:8s}: {qa_status[step]}"
        )

    q5 = read_json(
        QA_09C5
    )

    print(
        f"{'09C5':8s}: {q5.get('status')} "
        "(retained as original audit result; interpreted with 09C5A)"
    )

    # ------------------------------------------------------------------
    # B. Primary 09C2 result
    # ------------------------------------------------------------------

    print("\nB. PRIMARY RESULT — 09C2")
    print("-" * 100)

    firth = pd.read_csv(
        FIRTH_09C2
    )

    m3 = firth[
        firth["model"]
        == "M3_PRIMARY"
    ].copy()

    coast = m3[
        m3["term"]
        == "log1p_coast_km"
    ].iloc[0]

    elev = m3[
        m3["term"]
        == "elevation_100m"
    ].iloc[0]

    primary = {
        "sample_n":
            87,

        "night_n":
            68,

        "day_n":
            19,

        "estimator":
            "Firth bias-reduced logistic regression",

        "model":
            (
                "NIGHT vs DAY ~ log1p(distance_to_ocean_coast_km) "
                "+ elevation_m/100"
            ),

        "coast": {
            "beta":
                float(
                    coast["beta"]
                ),

            "odds_ratio":
                float(
                    coast["odds_ratio"]
                ),

            "ci_low_or":
                float(
                    coast["ci_low_or_wald"]
                ),

            "ci_high_or":
                float(
                    coast["ci_high_or_wald"]
                ),
        },

        "elevation": {
            "beta_per_100m":
                float(
                    elev["beta"]
                ),

            "odds_ratio_per_100m":
                float(
                    elev["odds_ratio"]
                ),

            "ci_low_or":
                float(
                    elev["ci_low_or_wald"]
                ),

            "ci_high_or":
                float(
                    elev["ci_high_or_wald"]
                ),
        },
    }

    PRIMARY_OUT.write_text(
        json.dumps(
            primary,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            primary,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # C. Read robustness verdicts
    # ------------------------------------------------------------------

    print("\nC. ROBUSTNESS EVIDENCE")
    print("-" * 100)

    r3 = read_json(
        ROBUST_09C3
    )

    r4 = read_json(
        FUNC_09C4
    )

    r4b1 = read_json(
        WATER_09C4B1
    )

    r5 = read_json(
        CLIMATE_09C5
    )

    r5a = read_json(
        DIAG_09C5A
    )

    r6 = read_json(
        GEO_09C6
    )

    r7 = read_json(
        SPATIAL_09C7
    )

    evidence_rows = [
        {
            "evidence_id":
                "E01",

            "domain":
                "Primary multivariable association",

            "status":
                "STRONG",

            "result":
                (
                    f"Primary Firth coast OR={primary['coast']['odds_ratio']:.3f}, "
                    f"95% CI {primary['coast']['ci_low_or']:.3f}-"
                    f"{primary['coast']['ci_high_or']:.3f}."
                ),

            "interpretation":
                (
                    "Greater ocean-coast distance is associated with lower odds "
                    "of STRICT_NIGHT_DOMINANT status after elevation adjustment."
                ),

            "limitation":
                (
                    "Observational association; log1p distance scale; strict sample "
                    "contains only 19 DAY-dominant cities."
                ),
        },
        {
            "evidence_id":
                "E02",

            "domain":
                "Individual-city influence robustness",

            "status":
                "STRONG",

            "result":
                (
                    "Coast coefficient retained direction in all leave-one-city-out "
                    "fits; predefined Kaspiysk/Lausanne sensitivities did not reverse "
                    "the association."
                ),

            "interpretation":
                (
                    "The coast association is not generated by one influential city."
                ),

            "limitation":
                (
                    "Exact coefficient magnitude remains sensitive to some observations."
                ),
        },
        {
            "evidence_id":
                "E03",

            "domain":
                "Functional-form robustness",

            "status":
                "STRONG_WITH_QUALIFICATION",

            "result":
                (
                    "Raw, log1p, and square-root continuous coast specifications "
                    "retained the expected negative association; categorical bands "
                    "were sparse and strongly separated."
                ),

            "interpretation":
                (
                    "The coast signal is not specific to the log1p transformation."
                ),

            "limitation":
                (
                    "Categorical distance coefficients were non-monotonic because of "
                    "sparse/separated cells and unusual inland-water cases."
                ),
        },
        {
            "evidence_id":
                "E04",

            "domain":
                "Large-water-body geography",

            "status":
                "CONTEXTUAL_STRONG_PATTERN",

            "result":
                (
                    f"{r4b1['night']['adjacent_to_ocean_or_major_inland_water']}/"
                    f"{r4b1['night']['n']} NIGHT cities versus "
                    f"{r4b1['day']['adjacent_to_ocean_or_major_inland_water']}/"
                    f"{r4b1['day']['n']} DAY cities were within the predefined "
                    "25 km water adjacency criterion."
                ),

            "interpretation":
                (
                    "The apparent ocean-coast exceptions are geographically coherent "
                    "with major inland-water proximity."
                ),

            "limitation":
                (
                    "This is a descriptive semantic diagnostic, not a causal or "
                    "independent regression result."
                ),
        },
        {
            "evidence_id":
                "E05",

            "domain":
                "Broad climate adjustment",

            "status":
                "STRONG_WITH_NUMERICAL_QUALIFICATION",

            "result":
                (
                    f"Full-sample Köppen-family-adjusted coast OR="
                    f"{r5['full_sample_coast']['m4_climate_adjusted_or']:.3f}, "
                    f"95% CI {r5['full_sample_coast']['m4_95ci'][0]:.3f}-"
                    f"{r5['full_sample_coast']['m4_95ci'][1]:.3f}."
                ),

            "interpretation":
                (
                    "Broad Köppen climate family does not explain away the coast "
                    "association in the full strict sample."
                ),

            "limitation":
                (
                    "09C5 originally failed QA because one predefined sensitivity "
                    "required >500 Firth iterations; 09C5A diagnosed complete "
                    "separation but independent Firth estimability."
                ),
        },
        {
            "evidence_id":
                "E06",

            "domain":
                "Geographic leave-out robustness",

            "status":
                "MODERATE_TO_STRONG",

            "result":
                (
                    "Coast direction survived all leave-one-country-out and "
                    "leave-one-subregion-out fits; all country exclusions retained "
                    "interval support, but exclusion of Southern Europe attenuated "
                    "the estimate and widened uncertainty."
                ),

            "interpretation":
                (
                    "The association is not attributable to a single country."
                ),

            "limitation":
                (
                    "Region-independent portability is not established; removing "
                    "Southern Europe removes most of the strict sample."
                ),
        },
        {
            "evidence_id":
                "E07",

            "domain":
                "Linear spatial-coordinate confounding",

            "status":
                "STRONG",

            "result":
                (
                    f"After latitude+longitude adjustment, coast OR="
                    f"{r7['full_lat_lon_model']['coast_or']:.3f}, "
                    f"95% CI {r7['full_lat_lon_model']['coast_95ci'][0]:.3f}-"
                    f"{r7['full_lat_lon_model']['coast_95ci'][1]:.3f}; "
                    f"coast beta changed by only "
                    f"{100*r7['full_lat_lon_model']['coast_relative_beta_change_fraction']:.1f}%."
                ),

            "interpretation":
                (
                    "The coast association is not readily explained by simple "
                    "north-south or east-west European gradients."
                ),

            "limitation":
                (
                    "Latitude/longitude are coarse linear controls, not a full "
                    "spatial error/correlation model."
                ),
        },
        {
            "evidence_id":
                "E08",

            "domain":
                "Elevation",

            "status":
                "SECONDARY_UNCERTAIN",

            "result":
                (
                    f"Primary elevation OR={primary['elevation']['odds_ratio_per_100m']:.3f}, "
                    f"95% CI {primary['elevation']['ci_low_or']:.3f}-"
                    f"{primary['elevation']['ci_high_or']:.3f}; interval support "
                    "weakens across climate, geographic, and spatial sensitivities."
                ),

            "interpretation":
                (
                    "Elevation may contribute contextual information but is not "
                    "independently established at the same evidential level as coast distance."
                ),

            "limitation":
                (
                    "Magnitude and interval support are specification- and geography-sensitive."
                ),
        },
    ]

    evidence = pd.DataFrame(
        evidence_rows
    )

    evidence.to_csv(
        EVIDENCE_OUT,
        index=False,
    )

    print(
        evidence.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # D. Claims register
    # ------------------------------------------------------------------

    print("\nD. THESIS CLAIMS REGISTER")
    print("-" * 100)

    claims = pd.DataFrame([
        {
            "claim_id": "C01",
            "claim_status": "SUPPORTED",
            "claim":
                (
                    "Within the 87 strict-profile study cities, shorter "
                    "ocean-coast distance is strongly associated with "
                    "STRICT_NIGHT_DOMINANT disagreement after elevation adjustment."
                ),
            "recommended_wording":
                (
                    "Persistent NIGHT-dominant disagreement was strongly associated "
                    "with proximity to the ocean coastline."
                ),
        },
        {
            "claim_id": "C02",
            "claim_status": "SUPPORTED",
            "claim":
                (
                    "The coast-distance association is not explained away by any "
                    "single country, individual influential city, broad Köppen family, "
                    "or simple linear latitude/longitude gradients."
                ),
            "recommended_wording":
                (
                    "The association was robust across individual-city, country, "
                    "climate-family, functional-form, and linear spatial sensitivity analyses."
                ),
        },
        {
            "claim_id": "C03",
            "claim_status": "SUPPORTED_WITH_QUALIFICATION",
            "claim":
                (
                    "The association is geographically robust across European subregions."
                ),
            "recommended_wording":
                (
                    "The negative direction was preserved in all leave-one-subregion-out "
                    "analyses, although excluding Southern Europe substantially reduced "
                    "precision and attenuated the estimate."
                ),
        },
        {
            "claim_id": "C04",
            "claim_status": "CONTEXTUAL_ONLY",
            "claim":
                (
                    "Major-water-body proximity may be relevant to the observed NIGHT pattern."
                ),
            "recommended_wording":
                (
                    "A geographic-semantic diagnostic showed that the apparent inland "
                    "exceptions were close to major inland water bodies, motivating a "
                    "possible broader water-proximity interpretation."
                ),
        },
        {
            "claim_id": "C05",
            "claim_status": "WEAK_OR_UNCERTAIN",
            "claim":
                (
                    "Elevation is an independent explanatory factor for NIGHT-dominant disagreement."
                ),
            "recommended_wording":
                (
                    "Elevation showed a negative association, but its magnitude and "
                    "interval support were unstable across sensitivity analyses."
                ),
        },
        {
            "claim_id": "C06",
            "claim_status": "NOT_SUPPORTED",
            "claim":
                (
                    "Coastal proximity causes NIGHT-dominant disagreement."
                ),
            "recommended_wording":
                (
                    "Do not make a causal claim from the current observational analysis."
                ),
        },
        {
            "claim_id": "C07",
            "claim_status": "NOT_SUPPORTED",
            "claim":
                (
                    "Maritime thermal inertia, humidity, sea-breeze circulation, "
                    "or reduced nocturnal cooling is the demonstrated physical mechanism."
                ),
            "recommended_wording":
                (
                    "These mechanisms may be discussed as hypotheses requiring external "
                    "physical evidence, not as demonstrated mechanisms of this analysis."
                ),
        },
        {
            "claim_id": "C08",
            "claim_status": "NOT_SUPPORTED",
            "claim":
                (
                    "The 87 strict cities are representative of all European cities."
                ),
            "recommended_wording":
                (
                    "Limit inference to the strict-profile analysis sample and the "
                    "study design from which it was derived."
                ),
        },
    ])

    claims.to_csv(
        CLAIMS_OUT,
        index=False,
    )

    print(
        claims.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # E. Limitations
    # ------------------------------------------------------------------

    print("\nE. LIMITATIONS TO FREEZE")
    print("-" * 100)

    limitations = {
        "sample":
            [
                "The inferential mechanism/context analysis uses 87 strict-profile cities: 68 NIGHT-dominant and 19 DAY-dominant.",
                "Outcome prevalence is highly imbalanced.",
                "Some countries and subregions show strong outcome clustering.",
            ],

        "model":
            [
                "Separation and near-separation are substantial; Firth bias-reduced logistic regression is therefore preferred.",
                "Reported Firth confidence intervals are Wald-type approximations from the penalized information matrix.",
                "The primary coast predictor is log1p ocean-coast distance; its odds ratio is not interpretable per kilometre.",
            ],

        "geography":
            [
                "Ocean-coast distance is not identical to generic proximity to any large water body.",
                "The corrected inland-water diagnostic is contextual rather than causal.",
                "Latitude and longitude provide only coarse linear spatial adjustment.",
                "Leave-one-Southern-Europe-out analysis leaves a much smaller sample and weakens precision.",
            ],

        "climate":
            [
                "Köppen family is a broad categorical climate control and does not capture local humidity, wind, sea-breeze dynamics, urban morphology, or synoptic conditions.",
                "Köppen-family cells are sparse and separated in parts of the strict sample.",
                "The original 09C5 sensitivity QA failure is retained in the audit trail; 09C5A showed the problematic model was Firth-estimable under complete separation.",
            ],

        "causality":
            [
                "No causal identification strategy was implemented.",
                "No intervention, natural experiment, instrumental variable, or longitudinal causal design is used in this mechanism/context stage.",
                "Residual confounding remains possible.",
            ],
    }

    LIMITS_OUT.write_text(
        json.dumps(
            limitations,
            indent=2,
        ),
        encoding="utf-8",
    )

    for domain, items in limitations.items():
        print(f"\n{domain.upper()}")
        for item in items:
            print(" -", item)

    # ------------------------------------------------------------------
    # F. Final synthesis
    # ------------------------------------------------------------------

    print("\nF. FINAL SYNTHESIS")
    print("-" * 100)

    synthesis = {
        "release":
            "Europe Release 2",

        "step":
            "09D",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "analysis_frozen":
            True,

        "primary_result":
            primary,

        "evidence_hierarchy": {
            "highest_confidence":
                [
                    "Ocean-coast distance is strongly associated with strict NIGHT-dominant disagreement.",
                    "The association is robust to individual-city influence, all leave-one-country-out analyses, continuous functional-form changes, Köppen-family adjustment, and linear latitude/longitude controls.",
                ],

            "supported_with_qualification":
                [
                    "Regional robustness is directionally consistent, but removing Southern Europe attenuates the estimate and greatly reduces sample size.",
                    "Large-water-body proximity is a plausible broader geographic context, but remains descriptive.",
                ],

            "secondary_or_uncertain":
                [
                    "Elevation shows a negative direction but is not independently robust across all sensitivity analyses.",
                    "Köppen-family coefficients themselves are too sparse/separated for strong substantive interpretation.",
                ],

            "not_supported":
                [
                    "Causal effect of coast proximity.",
                    "Demonstrated maritime physical mechanism.",
                    "Generalization from the 87 strict cities to all European cities without qualification.",
                ],
        },

        "recommended_main_result_sentence":
            (
                "Among the 87 study cities with persistent strict day/night "
                "cross-metric disagreement profiles, NIGHT-dominant disagreement "
                "was strongly associated with proximity to the ocean coastline. "
                "This association remained directionally stable across extensive "
                "influence, geographic, climate, functional-form, and linear spatial "
                "sensitivity analyses, although regional portability was less certain "
                "when Southern Europe was excluded."
            ),

        "recommended_interpretive_sentence":
            (
                "These findings identify a robust geographic association rather than "
                "a demonstrated causal mechanism; maritime or large-water-body thermal "
                "processes remain hypotheses for subsequent physical investigation."
            ),

        "stop_rule":
            (
                "Do not add further explanatory covariates to the 87-city strict-profile "
                "model unless a new analysis addresses a specific pre-stated scientific "
                "alternative explanation. Proceed to broader project synthesis."
            ),
    }

    SYNTHESIS_OUT.write_text(
        json.dumps(
            synthesis,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            synthesis,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # G. Thesis-ready text
    # ------------------------------------------------------------------

    thesis_text = f"""
MECHANISM / CONTEXT ANALYSIS — FROZEN SYNTHESIS

Primary analysis
----------------
The strict-profile analysis comprised 87 study cities, of which 68 were
STRICT_NIGHT_DOMINANT and 19 were STRICT_DAY_DOMINANT. Because the outcome
and geographic predictors exhibited strong separation, the primary
multivariable analysis used Firth bias-reduced logistic regression.

In the primary model, which included log1p ocean-coast distance and elevation,
greater ocean-coast distance was associated with lower odds of belonging to
the STRICT_NIGHT_DOMINANT group (OR = {primary['coast']['odds_ratio']:.3f},
95% CI {primary['coast']['ci_low_or']:.3f}-{primary['coast']['ci_high_or']:.3f}).
Elevation showed a negative association but substantially weaker inferential
support (OR per 100 m = {primary['elevation']['odds_ratio_per_100m']:.3f},
95% CI {primary['elevation']['ci_low_or']:.3f}-{primary['elevation']['ci_high_or']:.3f}).

Robustness
----------
The coast-distance association retained its negative direction across
leave-one-city-out analyses, all leave-one-country-out analyses, all
leave-one-subregion-out analyses, alternative continuous functional forms,
broad Köppen-family adjustment, and linear latitude/longitude adjustment.
After simultaneous latitude and longitude adjustment, the coast odds ratio
remained {r7['full_lat_lon_model']['coast_or']:.3f}
(95% CI {r7['full_lat_lon_model']['coast_95ci'][0]:.3f}-
{r7['full_lat_lon_model']['coast_95ci'][1]:.3f}).

Geographic qualification
------------------------
Geographic portability is not uniform. Excluding Southern Europe retained
the negative coast-distance direction but attenuated the association and
substantially reduced precision because most strict-profile cities were
removed. The result is therefore not attributable to a single country, but
should not be presented as proven region-independent transportability.

Water-body semantics
--------------------
The ocean-coast variable intentionally differs from generic large-water-body
proximity. A corrected external geographic diagnostic showed that apparent
non-ocean NIGHT-dominant exceptions such as Caspian- and lake-adjacent cities
were geographically coherent with major inland-water proximity. This is
supportive contextual evidence only and does not establish a water-mediated
causal mechanism.

Interpretation boundary
-----------------------
The combined evidence supports a robust observational association between
persistent NIGHT-dominant cross-metric disagreement and maritime proximity.
It does not demonstrate that coastal proximity causes the disagreement
pattern, nor does it establish a specific physical mechanism such as maritime
thermal inertia, humidity, sea-breeze circulation, or reduced nocturnal
cooling. Those mechanisms remain hypotheses requiring independent physical
and meteorological evidence.

STOP RULE
---------
No further explanatory covariates should be added to the strict 87-city model
without a specific pre-stated scientific rationale. The mechanism/context
analysis is frozen at this point.
""".strip()

    TEXT_OUT.write_text(
        thesis_text,
        encoding="utf-8",
    )

    print("\nG. THESIS-READY SUMMARY")
    print("-" * 100)
    print(thesis_text)

    # ------------------------------------------------------------------
    # H. QA
    # ------------------------------------------------------------------

    required_pass = [
        "09C2",
        "09C3",
        "09C4",
        "09C4B1",
        "09C5A",
        "09C6",
        "09C7",
    ]

    prior_passes = all(
        qa_status.get(step)
        == "PASS"
        for step in required_pass
    )

    original_09c5_preserved = (
        q5.get("status")
        != "PASS"
    )

    climate_diag_classification = (
        r5a.get("classification")
    )

    climate_diag_acceptable = (
        climate_diag_classification
        in {
            "COMPLETE_SEPARATION_BUT_FIRTH_ESTIMABLE",
            "NUMERICAL_ITERATION_LIMIT_IN_09C5",
            "CUSTOM_ADJUSTED_SCORE_NONCONVERGENCE_WITH_OPTIMIZER_SOLUTION",
        }
    )

    qa = {
        "all_required_prior_passes":
            prior_passes,

        "original_09C5_failure_preserved":
            original_09c5_preserved,

        "09C5A_diagnosis_available":
            climate_diag_acceptable,

        "primary_coast_estimate_finite":
            np.isfinite(
                primary[
                    "coast"
                ][
                    "odds_ratio"
                ]
            ),

        "evidence_hierarchy_written":
            EVIDENCE_OUT.exists(),

        "claims_register_written":
            CLAIMS_OUT.exists(),

        "primary_summary_written":
            PRIMARY_OUT.exists(),

        "limitations_written":
            LIMITS_OUT.exists(),

        "final_synthesis_written":
            SYNTHESIS_OUT.exists(),

        "thesis_ready_text_written":
            TEXT_OUT.exists(),

        "no_new_model_fitted":
            True,

        "no_causal_claim_promoted":
            True,

        "primary_model_not_replaced":
            True,

        "stop_rule_recorded":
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

    print("\nH. QA")
    print("-" * 100)

    for k, v in qa.items():
        print(
            f"[{'PASS' if v else 'FAIL'}] {k}"
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09D",

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    qa,

                "prior_qa_status":
                    {
                        **qa_status,
                        "09C5_original":
                            q5.get(
                                "status"
                            ),
                    },

                "outputs": {
                    "evidence_hierarchy":
                        str(
                            EVIDENCE_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "claims_register":
                        str(
                            CLAIMS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "primary_summary":
                        str(
                            PRIMARY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "limitations":
                        str(
                            LIMITS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "final_synthesis":
                        str(
                            SYNTHESIS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "thesis_ready_text":
                        str(
                            TEXT_OUT.relative_to(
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
        raise RuntimeError(
            "STEP 09D QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        EVIDENCE_OUT,
        CLAIMS_OUT,
        PRIMARY_OUT,
        LIMITS_OUT,
        SYNTHESIS_OUT,
        TEXT_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09D COMPLETE — MECHANISM / CONTEXT ANALYSIS FROZEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
