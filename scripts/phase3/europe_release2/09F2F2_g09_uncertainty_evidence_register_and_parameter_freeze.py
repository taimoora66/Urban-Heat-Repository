"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2F2 — G09 UNCERTAINTY EVIDENCE REGISTER + PARAMETER FREEZE

Purpose
-------
Freeze the external evidence basis and the exact uncertainty-scenario
architecture BEFORE any perturbation/simulation.

Scientific framing
------------------
G09 is treated as:

    validation-informed reanalysis and spatial-representativeness
    uncertainty sensitivity

NOT as:

    direct estimation of the true observational error of every city/year.

Why scenario envelopes?
-----------------------
The available literature documents:
- non-zero ERA5 / ERA5-HEAT error;
- spatial heterogeneity;
- differences by variable/statistic;
- incomplete representation of uncertainty by ERA5 EDA.

But it does NOT supply a defensible Europe-wide joint probability distribution
for annual JJA P95 UTCI, P95 T2M, and nighttime P95 Tmean for all 1,100 cities.

Therefore amplitudes below are frozen as scenario envelopes, NOT standard
deviations or posterior uncertainty distributions.

Authoritative local variables
-----------------------------
UTCI  : utci_p95_c
T2M   : t2m_p95_c
NIGHT : night_tmean_p95_c

Scenario amplitudes (degrees C)
-------------------------------
These are deliberately broad sensitivity envelopes:

                  LOW   CENTRAL   STRESS
UTCI              1.0     2.5       5.0
T2M               0.5     1.0       2.0
NIGHT             0.5     1.0       1.5

Interpretation:
- LOW: modest structured perturbation
- CENTRAL: substantial but plausible sensitivity envelope
- STRESS: deliberately severe upper stress test

These values MUST NOT be described as empirical standard deviations of
annual JJA P95 error.

Uncertainty components
----------------------
For metric m, city i, year t:

    X*_{i,t,m}
      = X_{i,t,m}
      + B_{i,m}
      + R_{g(i),t,m}
      + E_{i,t,m}

where:

B = persistent city/grid representativeness component
R = shared regional / spatially coherent component
E = year-specific residual component

No numerical cross-metric correlations are frozen here because the literature
does not justify exact values for this annual-P95 problem. Those correlations
will be handled in 09F2F3 as explicit sensitivity structures rather than
claimed empirical covariance estimates.

Primary scenario families
-------------------------
S0 BASELINE
S1 COMMON_MODE
S2 PERSISTENT_SPATIAL
S3 SPATIOTEMPORAL
S4 COMBINED_STRESS

Primary outcomes for propagation
--------------------------------
1. annual percentile-rank displacement
2. annual disagreement classification retention
3. persistent-disagreement classification retention
4. strict persistent-set size / prevalence
5. Jaccard similarity to baseline strict-persistent set
6. city-specific probability/frequency of remaining persistent
   within a scenario ensemble

K=5 typology is SECONDARY only because G07 already established that exact
cluster membership is conditional on feature representation.

Outputs
-------
analysis/g09_uncertainty_evidence/
    uncertainty_evidence_register.csv
    uncertainty_parameter_freeze.csv
    uncertainty_scenario_architecture.json
    hostile_review_register.csv
    g09_f2_evidence_verdict.json
    g09_f2_thesis_wording.txt

qa/
    step09F2F2_g09_uncertainty_evidence_qa.json
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
P3 = ROOT / "work" / "phase3_europe_release2"

QA_F1A = (
    P3
    / "qa"
    / "step09F2F1A_correct_authoritative_g09_chain_qa.json"
)

OUT_DIR = (
    P3
    / "analysis"
    / "g09_uncertainty_evidence"
)

QA_DIR = (
    P3
    / "qa"
)

EVIDENCE_OUT = (
    OUT_DIR
    / "uncertainty_evidence_register.csv"
)

PARAMETERS_OUT = (
    OUT_DIR
    / "uncertainty_parameter_freeze.csv"
)

ARCHITECTURE_OUT = (
    OUT_DIR
    / "uncertainty_scenario_architecture.json"
)

HOSTILE_OUT = (
    OUT_DIR
    / "hostile_review_register.csv"
)

VERDICT_OUT = (
    OUT_DIR
    / "g09_f2_evidence_verdict.json"
)

WORDING_OUT = (
    OUT_DIR
    / "g09_f2_thesis_wording.txt"
)

QA_OUT = (
    QA_DIR
    / "step09F2F2_g09_uncertainty_evidence_qa.json"
)


def read_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2F2 — G09 UNCERTAINTY EVIDENCE REGISTER + PARAMETER FREEZE")
    print("=" * 100)

    if not QA_F1A.exists():
        raise FileNotFoundError(
            QA_F1A
        )

    qprev = read_json(
        QA_F1A
    )

    if qprev.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09F2F1A must PASS before 09F2F2."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # A. Evidence register
    # ========================================================

    evidence = pd.DataFrame([
        {
            "evidence_id": "E01",
            "source_type": "peer_reviewed",
            "citation_short": "Di Napoli et al. (2021), ERA5-HEAT",
            "source_title": "ERA5-HEAT: A global gridded historical dataset of human thermal comfort indices from climate reanalysis",
            "doi_or_url": "10.1002/gdj3.102",
            "domain": "global station validation",
            "variable": "UTCI",
            "validation_scale": "station/reanalysis comparison, sub-daily/hourly-derived UTCI",
            "reported_evidence": "Mean UTCI RMSE approximately 5.2 ± 2.5 °C across validation stations; MRT RMSE larger.",
            "directly_matches_annual_jja_p95": False,
            "transferability": "MODERATE_AS_STRESS_ENVELOPE_ONLY",
            "allowed_use": "Supports large upper UTCI sensitivity envelope and demonstrates non-trivial UTCI reanalysis error.",
            "prohibited_use": "Do not use 5.2 °C as the standard deviation of annual JJA P95 UTCI error.",
        },
        {
            "evidence_id": "E02",
            "source_type": "peer_reviewed",
            "citation_short": "ERA5 mean/extreme temperature evaluation over Europe (2022)",
            "source_title": "Reliability of the ERA5 in Replicating Mean and Extreme Temperatures across Europe",
            "doi_or_url": "Water 2022, 14, 543",
            "domain": "Europe",
            "variable": "T2M / temperature extremes",
            "validation_scale": "European mean and extreme temperature comparison",
            "reported_evidence": "ERA5 generally reproduces European mean/extreme temperatures well, with spatially heterogeneous error and larger issues in complex terrain including Alps/Mediterranean.",
            "directly_matches_annual_jja_p95": False,
            "transferability": "HIGH_FOR_SPATIAL_HETEROGENEITY_MODERATE_FOR_AMPLITUDE",
            "allowed_use": "Justifies regional/spatially heterogeneous uncertainty structure and order-of-magnitude temperature envelopes.",
            "prohibited_use": "Do not infer one Europe-wide constant P95 error variance.",
        },
        {
            "evidence_id": "E03",
            "source_type": "peer_reviewed",
            "citation_short": "Bussalleu et al. (2024)",
            "source_title": "Modelling Europe-wide fine resolution daily ambient temperature surfaces",
            "doi_or_url": "Science of the Total Environment, 2024",
            "domain": "Europe",
            "variable": "daily mean/min/max air temperature",
            "validation_scale": "station-model evaluation",
            "reported_evidence": "Average RMSE approximately 1.3 °C mean, 1.9 °C minimum, and 1.7 °C maximum temperature.",
            "directly_matches_annual_jja_p95": False,
            "transferability": "MODERATE",
            "allowed_use": "Supports 1–2 °C order-of-magnitude scenario envelopes for T2M and nighttime temperature.",
            "prohibited_use": "Do not reinterpret these values as direct ERA5 annual-P95 standard errors.",
        },
        {
            "evidence_id": "E04",
            "source_type": "official",
            "citation_short": "ECMWF ERA5 uncertainty / EDA documentation",
            "source_title": "ERA5 uncertainty estimates from the Ensemble of Data Assimilations",
            "doi_or_url": "ECMWF Confluence ERA5 uncertainty documentation",
            "domain": "global",
            "variable": "ERA5 system uncertainty",
            "validation_scale": "10-member lower-resolution EDA",
            "reported_evidence": "EDA spread provides relative random uncertainty information in space/time but is under-dispersive, lower resolution, and does not represent all systematic errors.",
            "directly_matches_annual_jja_p95": False,
            "transferability": "HIGH_FOR_STRUCTURE_LOW_FOR_ABSOLUTE_MAGNITUDE",
            "allowed_use": "Supports spatial/temporal heterogeneity and distinction between random and systematic uncertainty.",
            "prohibited_use": "Do not take EDA spread values at face value as total ERA5 error.",
        },
        {
            "evidence_id": "E05",
            "source_type": "peer_reviewed",
            "citation_short": "Environmental Research ERA5-HEAT evaluation (2021)",
            "source_title": "Evaluation of the ERA5 reanalysis-based Universal Thermal Climate Index on mortality data in Europe",
            "doi_or_url": "10.1016/j.envres.2021.111227",
            "domain": "21 European cities / 9 countries",
            "variable": "UTCI and air temperature",
            "validation_scale": "station-derived versus ERA5-based thermal exposure",
            "reported_evidence": "Strong agreement and broadly similar thermal-health relationships, while systematic discrepancies remain.",
            "directly_matches_annual_jja_p95": False,
            "transferability": "MODERATE",
            "allowed_use": "Supports usability of ERA5-HEAT for European exposure research while retaining uncertainty sensitivity.",
            "prohibited_use": "Do not interpret high correlation as absence of absolute or rank-changing error.",
        },
    ])

    evidence.to_csv(
        EVIDENCE_OUT,
        index=False,
    )

    print("\nA. EXTERNAL VALIDATION EVIDENCE REGISTER")
    print("-" * 100)
    print(
        evidence[
            [
                "evidence_id",
                "citation_short",
                "variable",
                "directly_matches_annual_jja_p95",
                "transferability",
                "allowed_use",
            ]
        ].to_string(
            index=False
        )
    )

    # ========================================================
    # B. Parameter freeze
    # ========================================================

    parameters = pd.DataFrame([
        {
            "metric": "UTCI",
            "project_column": "utci_p95_c",
            "low_envelope_degC": 1.0,
            "central_envelope_degC": 2.5,
            "stress_envelope_degC": 5.0,
            "evidence_basis": "E01 + E05",
            "interpretation": "Sensitivity amplitudes; 5 °C approximates station-scale ERA5-HEAT RMSE order of magnitude.",
            "is_standard_deviation": False,
        },
        {
            "metric": "T2M",
            "project_column": "t2m_p95_c",
            "low_envelope_degC": 0.5,
            "central_envelope_degC": 1.0,
            "stress_envelope_degC": 2.0,
            "evidence_basis": "E02 + E03",
            "interpretation": "Sensitivity amplitudes consistent with European near-surface/extreme-temperature validation order of magnitude.",
            "is_standard_deviation": False,
        },
        {
            "metric": "NIGHT",
            "project_column": "night_tmean_p95_c",
            "low_envelope_degC": 0.5,
            "central_envelope_degC": 1.0,
            "stress_envelope_degC": 1.5,
            "evidence_basis": "E02 + E03",
            "interpretation": "Sensitivity amplitudes; intentionally slightly tighter upper envelope than daytime T2M.",
            "is_standard_deviation": False,
        },
    ])

    parameters.to_csv(
        PARAMETERS_OUT,
        index=False,
    )

    print("\nB. FROZEN SENSITIVITY ENVELOPES")
    print("-" * 100)
    print(
        parameters.to_string(
            index=False
        )
    )

    # ========================================================
    # C. Scenario architecture
    # ========================================================

    architecture = {
        "release": "Europe Release 2",
        "step": "09F2F2",
        "created_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "scientific_name":
            "validation-informed reanalysis and spatial-representativeness uncertainty sensitivity",

        "prohibited_name":
            "true observational-error model",

        "base_equation":
            "X_star(i,t,m) = X(i,t,m) + B(i,m) + R(g(i),t,m) + E(i,t,m)",

        "components": {
            "B": {
                "name": "persistent_city_grid_component",
                "meaning": "Persistent city/grid representativeness or systematic local offset.",
            },

            "R": {
                "name": "regional_shared_component",
                "meaning": "Spatially coherent regional/reanalysis component.",
            },

            "E": {
                "name": "year_specific_residual_component",
                "meaning": "Residual temporal component varying by city/year/metric.",
            },
        },

        "scenario_families": {
            "S0_BASELINE": {
                "active_components": [],
                "purpose": "Reference; no perturbation.",
            },

            "S1_COMMON_MODE": {
                "active_components": ["common_metric_year_shift"],
                "purpose": "Sanity check: demonstrate invariance/sensitivity of annual relative rankings to shared shifts.",
            },

            "S2_PERSISTENT_SPATIAL": {
                "active_components": ["B"],
                "purpose": "Test persistent city/grid representativeness differences.",
            },

            "S3_SPATIOTEMPORAL": {
                "active_components": ["R", "E"],
                "purpose": "Test regional/shared plus year-specific residual uncertainty.",
            },

            "S4_COMBINED_STRESS": {
                "active_components": ["B", "R", "E"],
                "purpose": "Combined upper sensitivity scenario.",
            },
        },

        "amplitude_levels": [
            "LOW",
            "CENTRAL",
            "STRESS",
        ],

        "cross_metric_dependence": {
            "status": "NOT_EMPIRICALLY_IDENTIFIED",
            "rule": (
                "Do not claim exact correlations. 09F2F3 should compare explicit "
                "dependence structures, including positively correlated T2M/night "
                "and UTCI/T2M perturbations, as sensitivity cases."
            ),
        },

        "temporal_dependence": {
            "status": "SCENARIO_BASED",
            "rule": (
                "Persistent component B is constant across years within a draw; "
                "regional component may vary by year; residual E varies by year. "
                "Do not make all uncertainty iid across 35 years."
            ),
        },

        "primary_endpoints": [
            "annual_percentile_rank_displacement",
            "same_annual_disagreement_classification",
            "persistent_disagreement_retention",
            "strict_persistent_set_size",
            "strict_persistent_prevalence",
            "strict_set_jaccard_vs_baseline",
            "city_scenario_persistence_frequency",
        ],

        "secondary_endpoint": (
            "K=5 typology sensitivity only, with explicit G07 feature-specification caveat."
        ),

        "reporting_rule": (
            "Report full continuous sensitivity distributions and scenario-specific "
            "results; do not reduce G09 to a single pass/fail statistic."
        ),
    }

    ARCHITECTURE_OUT.write_text(
        json.dumps(
            architecture,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nC. FROZEN SCENARIO ARCHITECTURE")
    print("-" * 100)
    print(
        json.dumps(
            architecture,
            indent=2,
        )
    )

    # ========================================================
    # D. Hostile-review register
    # ========================================================

    hostile = pd.DataFrame([
        {
            "attack_id": "H01",
            "attack": "No true observations for all 1,100 cities.",
            "severity": "HIGH",
            "surviving_response": "Frame analysis as validation-informed sensitivity, not estimation of city-specific true error.",
            "claim_restriction": "Cannot claim quantified true observational uncertainty.",
        },
        {
            "attack_id": "H02",
            "attack": "Published RMSE values do not directly represent annual JJA P95 error.",
            "severity": "CRITICAL",
            "surviving_response": "Use amplitudes only as scenario envelopes and label transferability explicitly.",
            "claim_restriction": "Cannot call envelope values empirical standard deviations.",
        },
        {
            "attack_id": "H03",
            "attack": "Station-grid mismatch mixes reanalysis error with representativeness error.",
            "severity": "HIGH",
            "surviving_response": "Use combined term reanalysis/spatial-representativeness uncertainty.",
            "claim_restriction": "Avoid measurement-error terminology.",
        },
        {
            "attack_id": "H04",
            "attack": "UTCI, daytime T2M and nighttime Tmean errors are not independent.",
            "severity": "HIGH",
            "surviving_response": "Test explicit positive cross-metric dependence structures in propagation; do not assume independence only.",
            "claim_restriction": "No claim of empirically estimated covariance matrix.",
        },
        {
            "attack_id": "H05",
            "attack": "Spatial and temporal independence would be unrealistic.",
            "severity": "CRITICAL",
            "surviving_response": "Separate persistent, regional/shared, and year-specific components.",
            "claim_restriction": "No iid city-year perturbation as primary model.",
        },
        {
            "attack_id": "H06",
            "attack": "Common biases may not affect rankings at all.",
            "severity": "LOW",
            "surviving_response": "Retain common-mode scenario as a sanity/invariance check rather than primary evidence.",
            "claim_restriction": "Do not interpret common-mode insensitivity as proof of overall uncertainty robustness.",
        },
        {
            "attack_id": "H07",
            "attack": "K=5 clustering already showed feature-conditional membership sensitivity.",
            "severity": "MODERATE",
            "surviving_response": "Keep K=5 propagation secondary; prioritize rankings/disagreement/persistence.",
            "claim_restriction": "Do not make clustering the central G09 endpoint.",
        },
    ])

    hostile.to_csv(
        HOSTILE_OUT,
        index=False,
    )

    print("\nD. INDEPENDENT HOSTILE-REVIEW REGISTER")
    print("-" * 100)
    print(
        hostile.to_string(
            index=False
        )
    )

    # ========================================================
    # E. Evidence verdict
    # ========================================================

    direct_p95_validation = bool(
        evidence[
            "directly_matches_annual_jja_p95"
        ].any()
    )

    all_amplitudes_are_scenarios = bool(
        (
            parameters[
                "is_standard_deviation"
            ]
            == False
        ).all()
    )

    verdict = {
        "release":
            "Europe Release 2",

        "step":
            "09F2F2",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "g09_evidence_status":
            "VALIDATION_INFORMED_SCENARIO_PROPAGATION_JUSTIFIED",

        "direct_annual_jja_p95_error_distribution_available":
            direct_p95_validation,

        "full_probabilistic_error_model_justified":
            False,

        "scenario_propagation_justified":
            True,

        "frozen_metric_envelopes_degC": {
            row[
                "metric"
            ]: {
                "LOW":
                    float(
                        row[
                            "low_envelope_degC"
                        ]
                    ),

                "CENTRAL":
                    float(
                        row[
                            "central_envelope_degC"
                        ]
                    ),

                "STRESS":
                    float(
                        row[
                            "stress_envelope_degC"
                        ]
                    ),
            }
            for _, row
            in parameters.iterrows()
        },

        "primary_uncertainty_components": [
            "persistent_city_grid",
            "regional_shared",
            "year_specific_residual",
        ],

        "primary_outcomes": architecture[
            "primary_endpoints"
        ],

        "scientific_conclusion":
            (
                "The literature is sufficient to justify a structured, "
                "validation-informed scenario sensitivity analysis, but not a "
                "claimed probability distribution for the true annual JJA P95 "
                "error of every city-year."
            ),

        "next_step":
            "09F2F3 propagation engine",

        "g09_current_robustness_status":
            "NOT_YET_DEMONSTRATED",
    }

    VERDICT_OUT.write_text(
        json.dumps(
            verdict,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\nE. G09 F2 EVIDENCE VERDICT")
    print("-" * 100)
    print(
        json.dumps(
            verdict,
            indent=2,
        )
    )

    # ========================================================
    # F. Thesis wording
    # ========================================================

    wording = """
G09 — UNCERTAINTY DESIGN FROZEN

Available validation studies demonstrate non-negligible and spatially
heterogeneous ERA5/ERA5-HEAT discrepancies, but do not provide a direct
Europe-wide probability distribution for annual JJA P95 UTCI, daytime T2M and
nighttime Tmean errors at the 1,100-city scale.

Accordingly, uncertainty is evaluated using validation-informed sensitivity
envelopes rather than interpreted as a fully probabilistic measurement-error
model. Perturbations distinguish persistent city/grid representativeness,
regional/shared and year-specific residual components, after which annual
relative ranks and downstream disagreement/persistence classifications are
recomputed.

THESIS-SAFE CLAIM
-----------------
"We evaluated the sensitivity of relative heat classifications to
validation-informed, spatially and temporally structured reanalysis and
representativeness uncertainty."

DO NOT CLAIM
------------
"We quantified the true observational error of ERA5/ERA5-HEAT for each city."
""".strip()

    WORDING_OUT.write_text(
        wording,
        encoding="utf-8",
    )

    print("\nF. THESIS WORDING")
    print("-" * 100)
    print(
        wording
    )

    # ========================================================
    # G. QA
    # ========================================================

    qa = {
        "09F2F1A_pass":
            qprev.get(
                "status"
            )
            == "PASS",

        "five_external_evidence_entries":
            len(
                evidence
            )
            == 5,

        "three_metric_parameter_rows":
            len(
                parameters
            )
            == 3,

        "all_amplitudes_explicitly_not_sd":
            all_amplitudes_are_scenarios,

        "no_direct_p95_distribution_claimed":
            not direct_p95_validation,

        "five_scenario_families":
            len(
                architecture[
                    "scenario_families"
                ]
            )
            == 5,

        "persistent_regional_temporal_components_separated":
            set(
                architecture[
                    "components"
                ].keys()
            )
            == {
                "B",
                "R",
                "E",
            },

        "cross_metric_correlation_not_invented":
            architecture[
                "cross_metric_dependence"
            ][
                "status"
            ]
            == "NOT_EMPIRICALLY_IDENTIFIED",

        "evidence_register_written":
            EVIDENCE_OUT.exists(),

        "parameter_freeze_written":
            PARAMETERS_OUT.exists(),

        "architecture_written":
            ARCHITECTURE_OUT.exists(),

        "hostile_review_written":
            HOSTILE_OUT.exists(),

        "verdict_written":
            VERDICT_OUT.exists(),

        "wording_written":
            WORDING_OUT.exists(),

        "no_simulation_run":
            True,

        "no_noise_added":
            True,

        "no_probability_distribution_claimed":
            True,

        "g09_robustness_not_claimed":
            True,
    }

    failed = [
        key
        for key, value
        in qa.items()
        if not bool(
            value
        )
    ]

    print("\nG. QA")
    print("-" * 100)

    for key, value in qa.items():

        print(
            f"[{'PASS' if value else 'FAIL'}] {key}"
        )

    QA_OUT.write_text(
        json.dumps(
            {
                "release":
                    "Europe Release 2",

                "step":
                    "09F2F2",

                "status":
                    (
                        "PASS"
                        if not failed
                        else "FAIL"
                    ),

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        k:
                            bool(
                                v
                            )
                        for k, v
                        in qa.items()
                    },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if failed:

        raise RuntimeError(
            "STEP 09F2F2 QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        EVIDENCE_OUT,
        PARAMETERS_OUT,
        ARCHITECTURE_OUT,
        HOSTILE_OUT,
        VERDICT_OUT,
        WORDING_OUT,
        QA_OUT,
    ]:

        print(
            p
        )

    print("\n" + "=" * 100)
    print("STEP 09F2F2 COMPLETE — G09 EVIDENCE + PARAMETERS FROZEN")
    print("=" * 100)


if __name__ == "__main__":
    main()
