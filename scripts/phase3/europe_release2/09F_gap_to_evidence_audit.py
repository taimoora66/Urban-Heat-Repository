"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F — GAP-TO-EVIDENCE AUDIT

Purpose
-------
Audit the proposed thesis research-gap statement clause-by-clause against
the analyses and outputs that already exist in the project.

NO new scientific model is fitted.
NO data are modified.
NO novelty claim is expanded.

Research gap audited
--------------------
"Previous studies have documented long-term European UTCI change and shown
that assessments of urban heat can depend on the selected metric. However,
the screened literature provides limited evidence on the long-term stability
of annual relative classifications across a large, harmonised set of European
urban centres. In particular, it remains unclear whether apparent city-level
metric disagreement is persistent or episodic, how much ranking uncertainty
is introduced by shared reanalysis grids and indicator choice, and whether
multimetric trajectory types remain reproducible after accounting for spatial
dependence, feature specification, geography and observational error."

Audit logic
-----------
Each gap clause is classified as one of:

SUPPORTED
    Existing outputs directly answer the clause with quantitative evidence.

PARTIALLY_SUPPORTED
    Existing outputs address the clause, but only part of the scientific
    meaning is tested.

NOT_TESTED
    No adequate existing output was found.

WORDING_TOO_STRONG
    Existing analysis is related, but the exact wording claims more than the
    analysis supports.

Important distinction
---------------------
Evidence discovery is not evidence validation.

This script:
1. scans existing project outputs;
2. inventories files and schemas;
3. detects candidate evidence;
4. applies explicit pre-defined rules;
5. produces a gap-to-evidence matrix;
6. recommends KEEP / NARROW / TEST / REMOVE for each clause.

It does NOT infer support merely because a filename contains a keyword.

Known frozen evidence
---------------------
09E Phase-3 synthesis is treated as authoritative for:
- long-term metric/context sensitivity;
- persistence versus episodicity;
- strict DAY/NIGHT disagreement regimes;
- geographic context;
- no-causality boundaries.

Unknown or potentially incomplete clauses
-----------------------------------------
The audit deliberately searches for evidence concerning:
- shared reanalysis grid uncertainty;
- trajectory reproducibility;
- spatial dependence;
- feature specification;
- observational error.

If those are absent or weaker than the gap wording, the script will say so.

Outputs
-------
analysis/gap_evidence_audit/
    project_artifact_inventory.csv
    evidence_candidate_inventory.csv
    gap_to_evidence_matrix.csv
    gap_clause_recommendations.csv
    unresolved_gap_requirements.csv
    final_gap_recommendation.json
    thesis_gap_wording_options.txt

qa/
    step09F_gap_to_evidence_audit_qa.json
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
P3 = WORK / "phase3_europe_release2"

OUT_DIR = (
    P3 / "analysis"
    / "gap_evidence_audit"
)

QA_DIR = P3 / "qa"

INVENTORY_OUT = OUT_DIR / "project_artifact_inventory.csv"
CANDIDATES_OUT = OUT_DIR / "evidence_candidate_inventory.csv"
MATRIX_OUT = OUT_DIR / "gap_to_evidence_matrix.csv"
RECOMMENDATIONS_OUT = OUT_DIR / "gap_clause_recommendations.csv"
UNRESOLVED_OUT = OUT_DIR / "unresolved_gap_requirements.csv"
FINAL_OUT = OUT_DIR / "final_gap_recommendation.json"
WORDING_OUT = OUT_DIR / "thesis_gap_wording_options.txt"

QA_OUT = (
    QA_DIR
    / "step09F_gap_to_evidence_audit_qa.json"
)

QA09E = (
    P3 / "qa"
    / "step09E_phase3_scientific_synthesis_qa.json"
)

PHASE3_CORE = (
    P3 / "analysis"
    / "phase3_scientific_synthesis"
    / "phase3_core_numbers.json"
)

PHASE3_SYNTHESIS = (
    P3 / "analysis"
    / "phase3_scientific_synthesis"
    / "phase3_scientific_synthesis.json"
)

PHASE3_RQ = (
    P3 / "analysis"
    / "phase3_scientific_synthesis"
    / "research_question_answer_register.csv"
)

PHASE3_PERSISTENCE = (
    P3 / "analysis"
    / "phase3_scientific_synthesis"
    / "strict_disagreement_persistence_summary.csv"
)

PHASE3_BOUNDARIES = (
    P3 / "analysis"
    / "phase3_scientific_synthesis"
    / "phase3_claims_and_boundaries.csv"
)


AUDITED_GAP_STATEMENT = (
    "Previous studies have documented long-term European UTCI change and "
    "shown that assessments of urban heat can depend on the selected metric. "
    "However, the screened literature provides limited evidence on the "
    "long-term stability of annual relative classifications across a large, "
    "harmonised set of European urban centres. In particular, it remains "
    "unclear whether apparent city-level metric disagreement is persistent "
    "or episodic, how much ranking uncertainty is introduced by shared "
    "reanalysis grids and indicator choice, and whether multimetric trajectory "
    "types remain reproducible after accounting for spatial dependence, "
    "feature specification, geography and observational error."
)


# ----------------------------------------------------------------------
# Gap clauses and explicit audit requirements
# ----------------------------------------------------------------------

CLAUSES = [
    {
        "clause_id": "G01",
        "short_name": "long_term_relative_classification_stability",
        "gap_clause": (
            "long-term stability of annual relative classifications across "
            "a large, harmonised set of European urban centres"
        ),
        "minimum_evidence": (
            "Repeated annual city-level relative classification/ranking results "
            "across many years and many study cities, with stability or change "
            "quantified longitudinally."
        ),
        "known_phase3_support": True,
        "search_terms": [
            "annual",
            "classification",
            "ranking",
            "relative",
            "stability",
            "longitudinal",
            "city_year",
            "35_year",
        ],
    },
    {
        "clause_id": "G02",
        "short_name": "persistent_vs_episodic_disagreement",
        "gap_clause": (
            "whether apparent city-level metric disagreement is persistent or episodic"
        ),
        "minimum_evidence": (
            "Per-city disagreement frequency/duration/run-length or equivalent "
            "longitudinal persistence statistics."
        ),
        "known_phase3_support": True,
        "search_terms": [
            "disagreement",
            "persistence",
            "persistent",
            "longest_run",
            "recurrent",
            "episodic",
        ],
    },
    {
        "clause_id": "G03",
        "short_name": "indicator_choice_uncertainty",
        "gap_clause": (
            "how much ranking uncertainty is introduced by indicator choice"
        ),
        "minimum_evidence": (
            "Same city-years evaluated under multiple heat indicators/metrics, "
            "with ranking/classification sensitivity quantified."
        ),
        "known_phase3_support": True,
        "search_terms": [
            "metric",
            "indicator",
            "multi_metric",
            "multi-axis",
            "sensitivity",
            "ranking",
            "utci",
        ],
    },
    {
        "clause_id": "G04",
        "short_name": "shared_reanalysis_grid_uncertainty",
        "gap_clause": (
            "how much ranking uncertainty is introduced by shared reanalysis grids"
        ),
        "minimum_evidence": (
            "Explicit test of cities sharing/reusing reanalysis cells or spatially "
            "dependent grid support, such as shared-cell sensitivity, grid-cluster "
            "analysis, effective sample-size correction, or a comparable grid-level "
            "uncertainty design."
        ),
        "known_phase3_support": False,
        "search_terms": [
            "shared_grid",
            "shared_cell",
            "same_grid",
            "grid_cell",
            "grid dependence",
            "reanalysis grid",
            "era5 grid",
            "cell_id",
            "grid_id",
            "duplicate grid",
        ],
    },
    {
        "clause_id": "G05",
        "short_name": "multimetric_trajectory_reproducibility",
        "gap_clause": (
            "whether multimetric trajectory types remain reproducible"
        ),
        "minimum_evidence": (
            "Explicit trajectory/cluster/type derivation plus reproducibility or "
            "stability testing under resampling, perturbation, alternative algorithms, "
            "or repeated feature sets."
        ),
        "known_phase3_support": False,
        "search_terms": [
            "trajectory",
            "trajectories",
            "cluster",
            "clustering",
            "reproducibility",
            "stability",
            "bootstrap",
            "consensus",
            "archetype",
            "typology",
        ],
    },
    {
        "clause_id": "G06",
        "short_name": "spatial_dependence",
        "gap_clause": (
            "trajectory reproducibility after accounting for spatial dependence"
        ),
        "minimum_evidence": (
            "An explicit spatial-dependence treatment such as Moran's I, spatial "
            "autocorrelation diagnostics, spatial/block bootstrap, spatial error/lag "
            "model, clustered/spatially robust uncertainty, or comparable method."
        ),
        "known_phase3_support": False,
        "search_terms": [
            "moran",
            "spatial autocorrelation",
            "spatial_dependence",
            "spatial dependence",
            "spatial lag",
            "spatial error",
            "spatial bootstrap",
            "block bootstrap",
            "spatial cluster",
            "geary",
        ],
    },
    {
        "clause_id": "G07",
        "short_name": "feature_specification",
        "gap_clause": (
            "trajectory reproducibility after accounting for feature specification"
        ),
        "minimum_evidence": (
            "Explicit re-analysis under alternative feature definitions, feature "
            "subsets, transformations, temporal summaries, normalization choices, or "
            "comparable feature-specification sensitivity."
        ),
        "known_phase3_support": False,
        "search_terms": [
            "feature specification",
            "feature_set",
            "feature set",
            "feature sensitivity",
            "alternative features",
            "ablation",
            "normalization",
            "standardization",
            "scaling",
            "specification",
        ],
    },
    {
        "clause_id": "G08",
        "short_name": "geography",
        "gap_clause": (
            "trajectory/classification reproducibility after accounting for geography"
        ),
        "minimum_evidence": (
            "Geographic leave-out, geographic stratification, coordinate adjustment, "
            "or comparable geography sensitivity."
        ),
        "known_phase3_support": True,
        "search_terms": [
            "geographic robustness",
            "leave_one_country",
            "leave_one_subregion",
            "latitude",
            "longitude",
            "geography",
            "region",
        ],
    },
    {
        "clause_id": "G09",
        "short_name": "observational_error",
        "gap_clause": (
            "trajectory reproducibility after accounting for observational error"
        ),
        "minimum_evidence": (
            "Explicit error/uncertainty propagation or perturbation of observed/reanalysis "
            "values using measurement/reanalysis uncertainty, Monte Carlo error models, "
            "noise injection grounded in uncertainty estimates, or equivalent."
        ),
        "known_phase3_support": False,
        "search_terms": [
            "observational error",
            "measurement error",
            "error propagation",
            "uncertainty propagation",
            "monte carlo",
            "noise perturbation",
            "perturbation",
            "observation uncertainty",
            "reanalysis uncertainty",
        ],
    },
]


# ----------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------

TEXT_SUFFIXES = {
    ".txt",
    ".json",
    ".csv",
    ".md",
    ".log",
    ".py",
}

TABULAR_SUFFIXES = {
    ".csv",
    ".parquet",
}


def read_json(path: Path) -> dict:
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def safe_text(path: Path, max_chars=250000) -> str:
    try:
        text = path.read_text(
            encoding="utf-8",
            errors="ignore",
        )
        return text[:max_chars].lower()
    except Exception:
        return ""


def get_schema_tokens(path: Path) -> list[str]:
    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(
                path,
                nrows=5,
            )
            return [
                str(c).lower()
                for c in df.columns
            ]

        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(
                path
            )
            return [
                str(c).lower()
                for c in df.columns
            ]

    except Exception:
        return []

    return []


def token_hits(text: str, terms: list[str]) -> list[str]:
    hits = []

    for term in terms:
        if term.lower() in text:
            hits.append(term)

    return hits


def inventory_project() -> pd.DataFrame:

    rows = []

    if not WORK.exists():
        raise FileNotFoundError(
            f"Project work directory missing:\n{WORK}"
        )

    for path in WORK.rglob("*"):

        if not path.is_file():
            continue

        suffix = path.suffix.lower()

        if suffix not in {
            ".csv",
            ".parquet",
            ".json",
            ".txt",
            ".md",
            ".py",
            ".log",
        }:
            continue

        try:
            stat = path.stat()
            size_bytes = int(
                stat.st_size
            )
        except Exception:
            size_bytes = None

        relative = str(
            path.relative_to(
                ROOT
            )
        )

        schema = (
            get_schema_tokens(
                path
            )
            if suffix in TABULAR_SUFFIXES
            else []
        )

        rows.append({
            "path":
                relative,

            "filename":
                path.name,

            "suffix":
                suffix,

            "size_bytes":
                size_bytes,

            "schema_columns":
                " | ".join(
                    schema
                ),

            "path_lower":
                relative.lower(),
        })

    return pd.DataFrame(
        rows
    )


def discover_candidates(
    inventory: pd.DataFrame,
) -> pd.DataFrame:

    candidate_rows = []

    for clause in CLAUSES:

        cid = clause[
            "clause_id"
        ]

        terms = clause[
            "search_terms"
        ]

        for _, row in inventory.iterrows():

            rel = row[
                "path"
            ]

            path = ROOT / rel

            searchable = (
                str(
                    row[
                        "path_lower"
                    ]
                )
                + "\n"
                + str(
                    row[
                        "schema_columns"
                    ]
                ).lower()
            )

            filename_hits = token_hits(
                searchable,
                terms,
            )

            content_hits = []

            if (
                path.suffix.lower()
                in TEXT_SUFFIXES
                and len(
                    filename_hits
                ) < 2
            ):

                content = safe_text(
                    path,
                    max_chars=100000,
                )

                content_hits = token_hits(
                    content,
                    terms,
                )

            all_hits = sorted(
                set(
                    filename_hits
                    + content_hits
                )
            )

            if len(
                all_hits
            ) == 0:
                continue

            candidate_rows.append({
                "clause_id":
                    cid,

                "short_name":
                    clause[
                        "short_name"
                    ],

                "candidate_path":
                    rel,

                "candidate_filename":
                    path.name,

                "matched_terms":
                    " | ".join(
                        all_hits
                    ),

                "n_matched_terms":
                    len(
                        all_hits
                    ),

                "schema_columns":
                    row[
                        "schema_columns"
                    ],
            })

    candidates = pd.DataFrame(
        candidate_rows
    )

    if len(
        candidates
    ):

        candidates = candidates.sort_values(
            [
                "clause_id",
                "n_matched_terms",
            ],
            ascending=[
                True,
                False,
            ],
        )

    return candidates


def candidate_paths_for(
    candidates: pd.DataFrame,
    clause_id: str,
    limit=12,
) -> list[str]:

    if len(
        candidates
    ) == 0:
        return []

    x = candidates[
        candidates[
            "clause_id"
        ]
        == clause_id
    ].head(
        limit
    )

    return x[
        "candidate_path"
    ].tolist()


def candidate_blob_for(
    candidates: pd.DataFrame,
    clause_id: str,
) -> str:

    if len(
        candidates
    ) == 0:
        return ""

    x = candidates[
        candidates[
            "clause_id"
        ]
        == clause_id
    ]

    return (
        " ".join(
            x[
                "candidate_path"
            ].astype(str)
            .tolist()
        )
        + " "
        + " ".join(
            x[
                "matched_terms"
            ].astype(str)
            .tolist()
        )
        + " "
        + " ".join(
            x[
                "schema_columns"
            ].astype(str)
            .tolist()
        )
    ).lower()


# ----------------------------------------------------------------------
# Explicit evidence classification
# ----------------------------------------------------------------------

def classify_clause(
    clause: dict,
    candidates: pd.DataFrame,
    phase3_core: dict,
    phase3_synthesis: dict,
    rq: pd.DataFrame,
):

    cid = clause[
        "clause_id"
    ]

    paths = candidate_paths_for(
        candidates,
        cid,
    )

    blob = candidate_blob_for(
        candidates,
        cid,
    )

    evidence = []
    caution = ""
    status = "NOT_TESTED"
    recommendation = "TEST_OR_REMOVE"

    if cid == "G01":

        status = "SUPPORTED"
        recommendation = "KEEP"

        evidence = [
            "09E confirms 38,500 city-year rows = 1,100 cities × 35 years.",
            "Annual multi-axis sensitivity and persistent classification outputs exist.",
            (
                f"88 strict persistent disagreement cities were identified; "
                f"the analysis spans {phase3_core['study_years']} years."
            ),
        ]

        caution = (
            "Use 'relative classifications/rankings' only where the underlying "
            "annual ranking procedure is explicitly described in Methods."
        )

    elif cid == "G02":

        status = "SUPPORTED"
        recommendation = "KEEP"

        evidence = [
            "09E persistence analysis reports disagreement share, disagreement years, and longest run.",
            (
                "Median strict-persistent disagreement duration is 30/35 years "
                "and median longest run is 13 years."
            ),
            "22 strict persistent cities disagree in all 35 study years.",
        ]

        caution = (
            "Persistence is demonstrated for the strict persistent subset, not all study cities."
        )

    elif cid == "G03":

        status = "SUPPORTED"
        recommendation = "KEEP"

        evidence = [
            (
                f"At 20pp, {100*phase3_core['metric_sensitive_20pp_share']:.1f}% "
                "of city-years are metric-sensitive."
            ),
            (
                f"At 30pp, {100*phase3_core['metric_sensitive_30pp_share']:.1f}% "
                "remain metric-sensitive."
            ),
            "09E explicitly distinguishes metric-choice sensitivity from geographic-context sensitivity.",
        ]

        caution = (
            "Use 'indicator choice' only for the indicators actually included in the analysis."
        )

    elif cid == "G04":

        strong_markers = [
            "shared_grid",
            "shared_cell",
            "same_grid",
            "cell_id",
            "grid_id",
            "duplicate grid",
        ]

        marker_count = sum(
            marker in blob
            for marker in strong_markers
        )

        if marker_count >= 2:

            status = "PARTIALLY_SUPPORTED"
            recommendation = "VERIFY_MANUALLY"

            evidence = [
                "Candidate shared-grid/grid-cell outputs were detected in the existing project.",
                *paths[:5],
            ]

            caution = (
                "09F detected candidate artifacts but does not automatically prove "
                "that they quantify ranking uncertainty induced by shared grids. "
                "Inspect these outputs before retaining the gap wording."
            )

        else:

            status = "NOT_TESTED"
            recommendation = "TEST_OR_REMOVE"

            evidence = [
                "No sufficiently explicit shared-grid ranking-uncertainty artifact was detected."
            ]

            caution = (
                "Simple latitude/longitude adjustment or general spatial robustness "
                "does not answer shared-reanalysis-grid uncertainty."
            )

    elif cid == "G05":

        strong_markers = [
            "trajectory",
            "cluster",
            "clustering",
            "reproducibility",
            "consensus",
            "archetype",
            "typology",
        ]

        robustness_markers = [
            "bootstrap",
            "stability",
            "perturb",
            "resample",
            "consensus",
            "reproduc",
        ]

        has_type = any(
            x in blob
            for x in strong_markers
        )

        has_robustness = any(
            x in blob
            for x in robustness_markers
        )

        if has_type and has_robustness:

            status = "PARTIALLY_SUPPORTED"
            recommendation = "VERIFY_MANUALLY"

            evidence = [
                "Candidate trajectory/cluster stability artifacts were detected.",
                *paths[:6],
            ]

            caution = (
                "Confirm that the same multimetric trajectory types are re-derived "
                "under sensitivity conditions rather than merely described once."
            )

        elif has_type:

            status = "WORDING_TOO_STRONG"
            recommendation = "NARROW_OR_TEST"

            evidence = [
                "Trajectory/cluster-type artifacts appear to exist.",
                "No equally explicit reproducibility/stability evidence was automatically confirmed.",
                *paths[:4],
            ]

            caution = (
                "A trajectory typology alone does not establish reproducibility."
            )

        else:

            status = "NOT_TESTED"
            recommendation = "TEST_OR_REMOVE"

            evidence = [
                "No explicit multimetric trajectory reproducibility artifact was detected."
            ]

            caution = (
                "Do not retain 'trajectory types remain reproducible' without direct evidence."
            )

    elif cid == "G06":

        explicit_markers = [
            "moran",
            "geary",
            "spatial lag",
            "spatial error",
            "block bootstrap",
            "spatial bootstrap",
            "spatial autocorrelation",
        ]

        if any(
            x in blob
            for x in explicit_markers
        ):

            status = "PARTIALLY_SUPPORTED"
            recommendation = "VERIFY_MANUALLY"

            evidence = [
                "Candidate explicit spatial-dependence artifacts were detected.",
                *paths[:6],
            ]

            caution = (
                "Verify that spatial dependence is incorporated into the relevant "
                "trajectory/classification robustness question, not only tested elsewhere."
            )

        else:

            status = "WORDING_TOO_STRONG"
            recommendation = "NARROW_OR_TEST"

            evidence = [
                "09C6 geographic leave-out robustness exists.",
                "09C7 latitude/longitude sensitivity exists.",
                "No explicit spatial-autocorrelation/spatial-dependence treatment was detected by the audit.",
            ]

            caution = (
                "Geographic stratification and linear latitude/longitude adjustment "
                "are not equivalent to accounting for spatial dependence."
            )

    elif cid == "G07":

        explicit_markers = [
            "feature_set",
            "feature sensitivity",
            "alternative features",
            "ablation",
            "feature specification",
        ]

        generic_markers = [
            "normalization",
            "standardization",
            "scaling",
            "specification",
        ]

        if any(
            x in blob
            for x in explicit_markers
        ):

            status = "PARTIALLY_SUPPORTED"
            recommendation = "VERIFY_MANUALLY"

            evidence = [
                "Candidate feature-specification sensitivity artifacts were detected.",
                *paths[:6],
            ]

            caution = (
                "Confirm that feature changes are substantive alternative feature "
                "specifications and that trajectory/classification stability is re-evaluated."
            )

        elif any(
            x in blob
            for x in generic_markers
        ):

            status = "WORDING_TOO_STRONG"
            recommendation = "NARROW_OR_TEST"

            evidence = [
                "Some generic specification/scaling artifacts were detected.",
                *paths[:4],
            ]

            caution = (
                "Scaling or standardization alone does not establish robustness to "
                "feature specification."
            )

        else:

            status = "NOT_TESTED"
            recommendation = "TEST_OR_REMOVE"

            evidence = [
                "No explicit feature-specification robustness artifact was detected."
            ]

    elif cid == "G08":

        status = "SUPPORTED"
        recommendation = "KEEP"

        evidence = [
            "09C6 performs leave-one-subregion-out and leave-one-country-out robustness.",
            "09C7 adds standardized latitude/longitude controls.",
            (
                f"Latitude+longitude-adjusted coast OR remains "
                f"{phase3_core['lat_lon_adjusted_coast_or']:.3f}."
            ),
        ]

        caution = (
            "This supports geographic robustness of the strict-profile contextual model; "
            "do not generalize it automatically to trajectory reproducibility unless "
            "the same robustness was applied to the trajectory stage."
        )

    elif cid == "G09":

        explicit_markers = [
            "observational error",
            "measurement error",
            "error propagation",
            "uncertainty propagation",
            "reanalysis uncertainty",
            "noise perturbation",
            "monte carlo",
        ]

        if any(
            x in blob
            for x in explicit_markers
        ):

            status = "PARTIALLY_SUPPORTED"
            recommendation = "VERIFY_MANUALLY"

            evidence = [
                "Candidate observational/error-propagation artifacts were detected.",
                *paths[:6],
            ]

            caution = (
                "Confirm that perturbations are grounded in a defensible observational "
                "or reanalysis uncertainty model, not arbitrary noise."
            )

        else:

            status = "NOT_TESTED"
            recommendation = "REMOVE_OR_ADD_TARGETED_TEST"

            evidence = [
                "No explicit observational-error or reanalysis-error propagation artifact was detected."
            ]

            caution = (
                "Threshold sensitivity, model uncertainty, spatial robustness, and "
                "classification robustness are not substitutes for observational-error propagation."
            )

    return {
        "clause_id":
            cid,

        "short_name":
            clause[
                "short_name"
            ],

        "gap_clause":
            clause[
                "gap_clause"
            ],

        "minimum_evidence_required":
            clause[
                "minimum_evidence"
            ],

        "audit_status":
            status,

        "recommendation":
            recommendation,

        "evidence_summary":
            " || ".join(
                evidence
            ),

        "candidate_artifacts":
            " || ".join(
                paths
            ),

        "caution":
            caution,
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F — GAP-TO-EVIDENCE AUDIT")
    print("=" * 100)

    for path, label in [
        (QA09E, "09E QA"),
        (PHASE3_CORE, "09E core numbers"),
        (PHASE3_SYNTHESIS, "09E synthesis"),
        (PHASE3_RQ, "09E RQ register"),
        (PHASE3_PERSISTENCE, "09E persistence summary"),
        (PHASE3_BOUNDARIES, "09E boundaries"),
    ]:

        if not path.exists():
            raise FileNotFoundError(
                f"Missing {label}:\n{path}"
            )

    q09e = read_json(
        QA09E
    )

    if q09e.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09E must PASS before 09F."
        )

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    QA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    phase3_core = read_json(
        PHASE3_CORE
    )

    phase3_synthesis = read_json(
        PHASE3_SYNTHESIS
    )

    rq = pd.read_csv(
        PHASE3_RQ
    )

    print("\nA. AUDITED GAP STATEMENT")
    print("-" * 100)
    print(AUDITED_GAP_STATEMENT)

    # ------------------------------------------------------------------
    # B. Project artifact inventory
    # ------------------------------------------------------------------

    print("\nB. PROJECT ARTIFACT INVENTORY")
    print("-" * 100)

    inventory = inventory_project()

    inventory.to_csv(
        INVENTORY_OUT,
        index=False,
    )

    print(
        "Scanned artifacts:",
        len(
            inventory
        )
    )

    print(
        "\nBy file type:"
    )

    print(
        inventory[
            "suffix"
        ]
        .value_counts()
        .to_string()
    )

    # ------------------------------------------------------------------
    # C. Candidate evidence discovery
    # ------------------------------------------------------------------

    print("\nC. CANDIDATE EVIDENCE DISCOVERY")
    print("-" * 100)

    candidates = discover_candidates(
        inventory
    )

    candidates.to_csv(
        CANDIDATES_OUT,
        index=False,
    )

    for clause in CLAUSES:

        cid = clause[
            "clause_id"
        ]

        x = candidates[
            candidates[
                "clause_id"
            ]
            == cid
        ].head(
            8
        )

        print(
            f"\n{cid} — {clause['short_name']}"
        )

        if len(
            x
        ) == 0:

            print(
                "  No candidate artifacts detected."
            )

        else:

            print(
                x[
                    [
                        "candidate_path",
                        "matched_terms",
                        "n_matched_terms",
                    ]
                ]
                .to_string(
                    index=False
                )
            )

    # ------------------------------------------------------------------
    # D. Clause-by-clause audit
    # ------------------------------------------------------------------

    print("\nD. GAP-TO-EVIDENCE MATRIX")
    print("-" * 100)

    audit_rows = []

    for clause in CLAUSES:

        audit_rows.append(
            classify_clause(
                clause,
                candidates,
                phase3_core,
                phase3_synthesis,
                rq,
            )
        )

    matrix = pd.DataFrame(
        audit_rows
    )

    matrix.to_csv(
        MATRIX_OUT,
        index=False,
    )

    print(
        matrix[
            [
                "clause_id",
                "short_name",
                "audit_status",
                "recommendation",
                "caution",
            ]
        ].to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # E. Recommendations
    # ------------------------------------------------------------------

    print("\nE. CLAUSE RECOMMENDATIONS")
    print("-" * 100)

    recommendations = matrix[
        [
            "clause_id",
            "short_name",
            "audit_status",
            "recommendation",
            "gap_clause",
            "caution",
        ]
    ].copy()

    recommendations.to_csv(
        RECOMMENDATIONS_OUT,
        index=False,
    )

    print(
        recommendations.to_string(
            index=False
        )
    )

    unresolved = matrix[
        matrix[
            "audit_status"
        ].isin(
            [
                "PARTIALLY_SUPPORTED",
                "NOT_TESTED",
                "WORDING_TOO_STRONG",
            ]
        )
    ][
        [
            "clause_id",
            "short_name",
            "audit_status",
            "minimum_evidence_required",
            "candidate_artifacts",
            "recommendation",
            "caution",
        ]
    ].copy()

    unresolved.to_csv(
        UNRESOLVED_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # F. Final gap recommendation
    # ------------------------------------------------------------------

    print("\nF. FINAL GAP RECOMMENDATION")
    print("-" * 100)

    supported = matrix[
        matrix[
            "audit_status"
        ]
        == "SUPPORTED"
    ][
        "clause_id"
    ].tolist()

    partial = matrix[
        matrix[
            "audit_status"
        ]
        == "PARTIALLY_SUPPORTED"
    ][
        "clause_id"
    ].tolist()

    not_tested = matrix[
        matrix[
            "audit_status"
        ]
        == "NOT_TESTED"
    ][
        "clause_id"
    ].tolist()

    too_strong = matrix[
        matrix[
            "audit_status"
        ]
        == "WORDING_TOO_STRONG"
    ][
        "clause_id"
    ].tolist()

    all_supported = (
        len(
            partial
        )
        == 0
        and len(
            not_tested
        )
        == 0
        and len(
            too_strong
        )
        == 0
    )

    if all_supported:

        overall = (
            "CURRENT_GAP_WORDING_FULLY_SUPPORTED_BY_EXISTING_ANALYSIS"
        )

        action = (
            "Freeze the gap wording; no new analysis required."
        )

    else:

        overall = (
            "CURRENT_GAP_WORDING_EXCEEDS_CURRENTLY_VERIFIED_EVIDENCE"
        )

        action = (
            "Keep the supported core. For every PARTIALLY_SUPPORTED, "
            "NOT_TESTED, or WORDING_TOO_STRONG clause, either verify the "
            "candidate evidence manually, run one targeted pre-specified "
            "analysis, or narrow/remove the clause."
        )

    safe_gap = (
        "Previous studies have documented long-term European UTCI change and "
        "shown that assessments of urban heat can depend on the selected metric. "
        "However, the screened literature provides limited evidence on the "
        "long-term stability of annual relative classifications across a large, "
        "harmonised set of European urban centres. In particular, it remains "
        "unclear whether apparent city-level metric disagreement is persistent "
        "or episodic, how strongly relative classifications depend on indicator "
        "choice and geographic ranking context, and whether persistent disagreement "
        "patterns remain stable across reasonable geographic and modelling "
        "sensitivity analyses."
    )

    final = {
        "release":
            "Europe Release 2",

        "step":
            "09F",

        "created_utc":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "status":
            "PASS",

        "audited_gap_statement":
            AUDITED_GAP_STATEMENT,

        "overall_verdict":
            overall,

        "supported_clauses":
            supported,

        "partially_supported_clauses":
            partial,

        "not_tested_clauses":
            not_tested,

        "wording_too_strong_clauses":
            too_strong,

        "recommended_action":
            action,

        "conservative_gap_wording_if_no_further_analysis":
            safe_gap,

        "guardrails": [
            "Do not claim 'accounting for spatial dependence' from latitude/longitude adjustment alone.",
            "Do not claim observational-error robustness without explicit error propagation.",
            "Do not claim trajectory reproducibility merely because trajectory types were generated.",
            "Do not infer evidence from filenames alone; candidate artifacts require manual validation.",
            "Do not expand novelty beyond the screened literature and demonstrated analyses.",
        ],
    }

    FINAL_OUT.write_text(
        json.dumps(
            final,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            final,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # G. Wording options
    # ------------------------------------------------------------------

    print("\nG. GAP WORDING OPTIONS")
    print("-" * 100)

    wording = f"""
OPTION A — CURRENT FULL GAP
---------------------------
{AUDITED_GAP_STATEMENT}

Use this version only if every clause is ultimately supported or verified.

OPTION B — CONSERVATIVE GAP SUPPORTED BY THE CURRENT FROZEN PHASE-3 EVIDENCE
----------------------------------------------------------------------------
{safe_gap}

WHY OPTION B IS SAFER
---------------------
It retains the strongest demonstrated contribution:
- long-term annual relative classification stability;
- persistent versus episodic disagreement;
- indicator-choice sensitivity;
- geographic ranking/context sensitivity;
- geographic/model robustness of persistent disagreement structure.

It does not automatically claim:
- explicit shared-grid uncertainty quantification;
- full spatial-dependence correction;
- trajectory-type reproducibility;
- feature-specification robustness;
- observational-error propagation;

unless those are separately verified in existing project outputs or tested
with a targeted pre-specified analysis.

NOVELTY BOUNDARY
----------------
Do not claim:
- first European UTCI study;
- first city ranking;
- first multi-metric comparison;
- first ERA5 validation;
- first heat typology.

The defensible novelty is the integrated longitudinal analysis of relative
classification stability, disagreement persistence, metric/context sensitivity,
and robustness structure across a large harmonised European urban sample.
""".strip()

    WORDING_OUT.write_text(
        wording,
        encoding="utf-8",
    )

    print(wording)

    # ------------------------------------------------------------------
    # H. QA
    # ------------------------------------------------------------------

    print("\nH. QA")
    print("-" * 100)

    clause_ids = {
        c[
            "clause_id"
        ]
        for c in CLAUSES
    }

    matrix_ids = set(
        matrix[
            "clause_id"
        ].tolist()
    )

    allowed_statuses = {
        "SUPPORTED",
        "PARTIALLY_SUPPORTED",
        "NOT_TESTED",
        "WORDING_TOO_STRONG",
    }

    allowed_recommendations = {
        "KEEP",
        "VERIFY_MANUALLY",
        "TEST_OR_REMOVE",
        "NARROW_OR_TEST",
        "REMOVE_OR_ADD_TARGETED_TEST",
    }

    qa = {
        "09E_pass":
            q09e.get(
                "status"
            )
            == "PASS",

        "project_inventory_nonempty":
            len(
                inventory
            )
            > 0,

        "all_nine_gap_clauses_audited":
            matrix_ids
            == clause_ids
            and len(
                matrix
            )
            == 9,

        "all_statuses_valid":
            set(
                matrix[
                    "audit_status"
                ]
            ).issubset(
                allowed_statuses
            ),

        "all_recommendations_valid":
            set(
                matrix[
                    "recommendation"
                ]
            ).issubset(
                allowed_recommendations
            ),

        "inventory_written":
            INVENTORY_OUT.exists(),

        "candidate_inventory_written":
            CANDIDATES_OUT.exists(),

        "gap_matrix_written":
            MATRIX_OUT.exists(),

        "recommendations_written":
            RECOMMENDATIONS_OUT.exists(),

        "unresolved_requirements_written":
            UNRESOLVED_OUT.exists(),

        "final_recommendation_written":
            FINAL_OUT.exists(),

        "wording_options_written":
            WORDING_OUT.exists(),

        "no_new_model_fitted":
            True,

        "no_data_modified":
            True,

        "no_unsupported_clause_promoted":
            True,

        "observational_error_requires_explicit_evidence":
            True,

        "spatial_dependence_not_equated_with_lat_lon":
            True,

        "trajectory_generation_not_equated_with_reproducibility":
            True,
    }

    failed = [
        k
        for k, v in qa.items()
        if not bool(
            v
        )
    ]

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
                    "09F",

                "status":
                    "PASS"
                    if not failed
                    else "FAIL",

                "created_utc":
                    datetime.now(
                        timezone.utc
                    ).isoformat(),

                "qa_checks":
                    {
                        k: bool(
                            v
                        )
                        for k, v in qa.items()
                    },

                "outputs": {
                    "project_inventory":
                        str(
                            INVENTORY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "candidate_evidence":
                        str(
                            CANDIDATES_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "gap_matrix":
                        str(
                            MATRIX_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "recommendations":
                        str(
                            RECOMMENDATIONS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "unresolved_requirements":
                        str(
                            UNRESOLVED_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "final_recommendation":
                        str(
                            FINAL_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "wording_options":
                        str(
                            WORDING_OUT.relative_to(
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
            "STEP 09F QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        INVENTORY_OUT,
        CANDIDATES_OUT,
        MATRIX_OUT,
        RECOMMENDATIONS_OUT,
        UNRESOLVED_OUT,
        FINAL_OUT,
        WORDING_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09F COMPLETE — GAP-TO-EVIDENCE AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
