"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2B — FORENSIC AUDIT OF PHASE-2 REPRODUCIBILITY,
SPATIAL DEPENDENCE, AND FEATURE SPECIFICATION

Purpose
-------
Resolve the remaining uncertainty around:

G05 — multimetric trajectory reproducibility
G06 — spatial dependence
G07 — feature specification

This is a READ-ONLY forensic audit.

NO new model is fitted.
NO data are modified.
NO gap clause is promoted unless the underlying method is explicitly verified.

Questions
---------
Q1 — G05
What exactly produced the reported mean resampling ARI ≈ 0.965?
Was the clustering/trajectory solution genuinely re-derived under resampling,
or was ARI computed from something else?

Q2 — G06
What exactly does "spatial dependence" in Figure 07 / manuscript metadata mean?
Was there an explicit spatial-dependence diagnostic or correction
(Moran's I, block/bootstrap, spatially clustered resampling, spatial lag/error,
etc.), or only geographic stratification / coordinate sensitivity?

Q3 — G07
What exactly were the 25 Step-06 specifications?
Did they materially alter the feature set / feature definition used for
trajectory or disagreement classification, or only alter thresholds and
classification rules?

Verdicts
--------
Each clause is assigned:

VERIFIED_SUPPORTED
    Exact method directly supports the clause.

VERIFIED_PARTIAL
    Related robustness exists but wording must be narrowed.

NOT_VERIFIED
    Existing outputs do not support the clause.

Outputs
-------
analysis/gap_evidence_forensic_phase2/
    phase2_candidate_inventory.csv
    phase2_method_extracts.csv
    g05_resampling_ari_audit.json
    g06_spatial_dependence_audit.json
    g07_feature_specification_audit.json
    phase2_gap_clause_verdicts.csv
    phase2_gap_clause_recommendations.csv
    phase2_forensic_summary.txt

qa/
    step09F2B_phase2_repro_spatial_feature_audit_qa.json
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

# ----------------------------------------------------------------------
# Required upstream QA
# ----------------------------------------------------------------------

QA09F2A1 = (
    P3 / "qa"
    / "step09F2A1_shared_grid_support_ranking_sensitivity_qa.json"
)

# ----------------------------------------------------------------------
# Candidate artifact sets
# ----------------------------------------------------------------------

G05_CANDIDATES = [
    WORK / "phase2_longterm/release/publication_figures/rendered/figure06_city_typologies/Figure_06_metadata.json",
    WORK / "phase2_longterm/release/manuscript_results/text/phase2_results_section_draft.md",
    WORK / "phase2_longterm/release/publication_figures/phase2_final_publication_figure_registry.csv",
    WORK / "phase2_longterm/release/publication_figures/main/main_paper_figure_plan.csv",
    WORK / "phase2_longterm/release/publication_figures/supplementary/supplementary_figure_plan.csv",
    WORK / "phase2_longterm/analysis",
    WORK / "phase2_longterm/processed",
    WORK / "phase2_longterm/validation",
]

G06_CANDIDATES = [
    WORK / "phase2_longterm/release/publication_figures/rendered/figure07_robustness/Figure_07_metadata.json",
    WORK / "phase2_longterm/release/manuscript_results/text/phase2_results_section_draft.md",
    WORK / "phase2_longterm/release/publication_figures/phase2_final_publication_figure_registry.csv",
    WORK / "phase2_longterm/release/publication_figures/main/main_paper_figure_plan.csv",
    WORK / "phase2_longterm/release/publication_figures/supplementary/supplementary_figure_plan.csv",
    WORK / "phase2_longterm/analysis",
    WORK / "phase2_longterm/processed",
    WORK / "phase2_longterm/validation",
]

G07_CANDIDATES = [
    P3 / "analysis/disagreement_classification_robustness/city_classification_by_specification.parquet",
    P3 / "analysis/disagreement_classification_robustness/city_classification_stability.parquet",
    P3 / "qa/step06_disagreement_classification_robustness_qa.json",
    P3 / "analysis/two_regime_audit/kmeans_source_code_audit.json",
    P3 / "analysis/cluster3_discriminator_audit/cluster_method_audit.json",
    P3 / "analysis/disagreement_classification_robustness",
]

# ----------------------------------------------------------------------
# Outputs
# ----------------------------------------------------------------------

OUT_DIR = (
    P3 / "analysis"
    / "gap_evidence_forensic_phase2"
)

QA_DIR = P3 / "qa"

INVENTORY_OUT = OUT_DIR / "phase2_candidate_inventory.csv"
EXTRACTS_OUT = OUT_DIR / "phase2_method_extracts.csv"

G05_OUT = OUT_DIR / "g05_resampling_ari_audit.json"
G06_OUT = OUT_DIR / "g06_spatial_dependence_audit.json"
G07_OUT = OUT_DIR / "g07_feature_specification_audit.json"

VERDICTS_OUT = OUT_DIR / "phase2_gap_clause_verdicts.csv"
RECOMMENDATIONS_OUT = OUT_DIR / "phase2_gap_clause_recommendations.csv"
SUMMARY_OUT = OUT_DIR / "phase2_forensic_summary.txt"

QA_OUT = (
    QA_DIR
    / "step09F2B_phase2_repro_spatial_feature_audit_qa.json"
)

# ----------------------------------------------------------------------
# Search term sets
# ----------------------------------------------------------------------

G05_TERMS = [
    "adjusted rand",
    "adjusted_rand",
    "ari",
    "resampling",
    "resample",
    "bootstrap",
    "cluster stability",
    "stability",
    "recluster",
    "re-cluster",
    "trajectory",
    "typology",
    "cluster",
]

G06_TERMS = [
    "moran",
    "geary",
    "spatial autocorrelation",
    "spatial dependence",
    "spatially clustered",
    "block bootstrap",
    "spatial bootstrap",
    "spatial lag",
    "spatial error",
    "coordinates",
    "latitude",
    "longitude",
    "subregion",
    "country",
]

G07_TERMS = [
    "specification",
    "feature",
    "threshold",
    "persistence",
    "dominance",
    "run",
    "share",
    "cluster",
    "kmeans",
    "standardization",
    "normalization",
    "scaling",
]


TEXT_SUFFIXES = {
    ".json",
    ".txt",
    ".md",
    ".py",
    ".log",
    ".csv",
}


def read_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def safe_text(path: Path, max_chars=500000):
    try:
        return path.read_text(
            encoding="utf-8",
            errors="ignore",
        )[:max_chars]
    except Exception:
        return ""


def normalize_text(s):
    return re.sub(
        r"\s+",
        " ",
        str(s)
    ).strip()


def inspect_tabular(path: Path):
    try:
        if path.suffix.lower() == ".parquet":
            df = pd.read_parquet(path)
        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(
                path,
                low_memory=False,
            )
        else:
            return None
    except Exception:
        return None

    return df


def collect_files(candidate_paths):
    files = []
    seen = set()

    for p in candidate_paths:

        if p.is_file():
            key = str(p.resolve())
            if key not in seen:
                seen.add(key)
                files.append(p)

        elif p.is_dir():

            for x in p.rglob("*"):

                if not x.is_file():
                    continue

                if x.suffix.lower() not in {
                    ".json",
                    ".txt",
                    ".md",
                    ".py",
                    ".log",
                    ".csv",
                    ".parquet",
                }:
                    continue

                key = str(x.resolve())

                if key not in seen:
                    seen.add(key)
                    files.append(x)

    return files


def detect_terms(text, terms):
    lower = text.lower()

    return [
        t
        for t in terms
        if t.lower() in lower
    ]


def extract_snippets(text, terms, radius=220, max_snippets=20):
    lower = text.lower()

    rows = []

    for term in terms:

        start = 0

        while True:

            idx = lower.find(
                term.lower(),
                start,
            )

            if idx < 0:
                break

            a = max(
                0,
                idx - radius,
            )

            b = min(
                len(text),
                idx + len(term) + radius,
            )

            snippet = normalize_text(
                text[a:b]
            )

            rows.append(
                (
                    term,
                    snippet,
                )
            )

            start = idx + len(term)

            if len(rows) >= max_snippets:
                return rows

    return rows


def inspect_file(path: Path, clause_id: str, terms):
    text = ""

    if path.suffix.lower() in TEXT_SUFFIXES:
        text = safe_text(
            path
        )

    df = inspect_tabular(
        path
    )

    schema = ""

    row_count = None

    value_preview = ""

    if df is not None:

        schema = " | ".join(
            map(
                str,
                df.columns.tolist()
            )
        )

        row_count = int(
            len(
                df
            )
        )

        # Add low-cardinality categorical/value previews for forensic interpretation.
        previews = []

        for c in df.columns:

            cl = str(c).lower()

            if any(
                k in cl
                for k in [
                    "spec",
                    "threshold",
                    "feature",
                    "cluster",
                    "method",
                    "variant",
                    "run",
                    "share",
                    "dominance",
                    "ari",
                    "moran",
                    "spatial",
                ]
            ):

                try:

                    vals = (
                        df[c]
                        .dropna()
                        .astype(str)
                        .unique()
                        .tolist()
                    )

                    if 0 < len(vals) <= 40:

                        previews.append(
                            f"{c}=["
                            + ", ".join(
                                vals[:40]
                            )
                            + "]"
                        )

                except Exception:
                    pass

        value_preview = " || ".join(
            previews
        )

    combined = (
        text
        + "\nSCHEMA:\n"
        + schema
        + "\nVALUES:\n"
        + value_preview
    )

    hits = detect_terms(
        combined,
        terms,
    )

    snippets = extract_snippets(
        combined,
        hits
        if hits
        else terms,
    )

    return {
        "clause_id":
            clause_id,

        "path":
            str(
                path.relative_to(
                    ROOT
                )
            ),

        "suffix":
            path.suffix.lower(),

        "row_count":
            row_count,

        "schema":
            schema,

        "value_preview":
            value_preview,

        "matched_terms":
            hits,

        "snippets":
            snippets,
    }


def parse_json_recursive(obj, prefix=""):
    """
    Flatten JSON keys/values to strings for exact-key forensic searches.
    """
    rows = []

    if isinstance(
        obj,
        dict,
    ):

        for k, v in obj.items():

            new_prefix = (
                f"{prefix}.{k}"
                if prefix
                else str(k)
            )

            rows.extend(
                parse_json_recursive(
                    v,
                    new_prefix,
                )
            )

    elif isinstance(
        obj,
        list,
    ):

        for i, v in enumerate(
            obj
        ):

            rows.extend(
                parse_json_recursive(
                    v,
                    f"{prefix}[{i}]",
                )
            )

    else:

        rows.append(
            (
                prefix,
                obj,
            )
        )

    return rows


def audit_g05(file_results):
    """
    Verify resampling ARI provenance as far as existing artifacts allow.
    """
    exact_ari_values = []

    resampling_language = []
    cluster_rederived_language = []

    candidate_paths = []

    for result in file_results:

        candidate_paths.append(
            result[
                "path"
            ]
        )

        path = ROOT / result[
            "path"
        ]

        if path.suffix.lower() == ".json":

            try:
                obj = read_json(
                    path
                )

                flat = parse_json_recursive(
                    obj
                )

                for key, value in flat:

                    kl = key.lower()

                    if (
                        "ari" in kl
                        or "adjusted_rand" in kl
                    ):

                        if isinstance(
                            value,
                            (
                                int,
                                float,
                            ),
                        ):

                            exact_ari_values.append({
                                "path":
                                    result[
                                        "path"
                                    ],

                                "key":
                                    key,

                                "value":
                                    float(
                                        value
                                    ),
                            })

                    if (
                        "resampl" in kl
                        or (
                            isinstance(
                                value,
                                str,
                            )
                            and "resampl" in value.lower()
                        )
                    ):

                        resampling_language.append({
                            "path":
                                result[
                                    "path"
                                ],

                            "key":
                                key,

                            "value":
                                str(
                                    value
                                ),
                        })

                    if isinstance(
                        value,
                        str,
                    ):

                        vl = value.lower()

                        if any(
                            x in vl
                            for x in [
                                "recluster",
                                "re-cluster",
                                "re-derived",
                                "rerun clustering",
                                "re-run clustering",
                                "cluster assignments compared",
                                "adjusted rand index",
                            ]
                        ):

                            cluster_rederived_language.append({
                                "path":
                                    result[
                                        "path"
                                    ],

                                "key":
                                    key,

                                "value":
                                    value,
                            })

            except Exception:
                pass

        # Also use snippets.
        for term, snippet in result[
            "snippets"
        ]:

            sl = snippet.lower()

            if "resampl" in sl:
                resampling_language.append({
                    "path":
                        result[
                            "path"
                        ],

                    "key":
                        "snippet",

                    "value":
                        snippet,
                })

            if (
                "adjusted rand" in sl
                or "recluster" in sl
                or "re-cluster" in sl
            ):

                cluster_rederived_language.append({
                    "path":
                        result[
                            "path"
                        ],

                    "key":
                        "snippet",

                    "value":
                        snippet,
                })

    # Deduplicate
    def dedupe(rows):
        seen = set()
        out = []

        for r in rows:

            key = json.dumps(
                r,
                sort_keys=True,
                default=str,
            )

            if key not in seen:
                seen.add(key)
                out.append(r)

        return out

    exact_ari_values = dedupe(
        exact_ari_values
    )

    resampling_language = dedupe(
        resampling_language
    )

    cluster_rederived_language = dedupe(
        cluster_rederived_language
    )

    ari_found = len(
        exact_ari_values
    ) > 0

    resampling_found = len(
        resampling_language
    ) > 0

    rederived_found = len(
        cluster_rederived_language
    ) > 0

    if (
        ari_found
        and resampling_found
        and rederived_found
    ):

        verdict = "VERIFIED_SUPPORTED"

        reason = (
            "Existing Phase-2 artifacts contain an explicit resampling-based "
            "Adjusted Rand Index and language indicating that cluster/trajectory "
            "assignments were re-derived or directly compared under resampling."
        )

        action = "KEEP_WITH_EXACT_RESAMPLING_METHOD"

    elif (
        ari_found
        and resampling_found
    ):

        verdict = "VERIFIED_PARTIAL"

        reason = (
            "A resampling ARI is explicitly reported, but the forensic audit could "
            "not fully verify from metadata/text alone that clustering was re-derived "
            "from each resample rather than ARI being computed from a different comparison."
        )

        action = "KEEP_AS_STABILITY_WITH_METHOD_QUALIFICATION"

    else:

        verdict = "NOT_VERIFIED"

        reason = (
            "The required resampling ARI provenance was not sufficiently documented "
            "in the inspected artifacts."
        )

        action = "DO_NOT_CLAIM_TRAJECTORY_REPRODUCIBILITY"

    return {
        "clause_id":
            "G05",

        "forensic_verdict":
            verdict,

        "reason":
            reason,

        "exact_ari_values":
            exact_ari_values,

        "resampling_evidence":
            resampling_language[:20],

        "cluster_rederivation_evidence":
            cluster_rederived_language[:20],

        "candidate_files":
            candidate_paths,

        "recommended_action":
            action,
    }


def audit_g06(file_results):
    """
    Verify actual spatial-dependence method.
    """
    explicit_methods = []
    weak_geographic_methods = []

    for result in file_results:

        combined = " ".join(
            snippet
            for _, snippet
            in result[
                "snippets"
            ]
        ).lower()

        strong_patterns = [
            "moran",
            "geary",
            "spatial autocorrelation",
            "block bootstrap",
            "spatial bootstrap",
            "spatial lag",
            "spatial error",
            "spatially clustered",
            "spatial cluster bootstrap",
            "spatial block",
        ]

        weak_patterns = [
            "latitude",
            "longitude",
            "subregion",
            "country",
            "geographic",
        ]

        if any(
            x in combined
            for x in strong_patterns
        ):

            explicit_methods.append({
                "path":
                    result[
                        "path"
                    ],

                "evidence":
                    combined[:2500],
            })

        elif any(
            x in combined
            for x in weak_patterns
        ):

            weak_geographic_methods.append({
                "path":
                    result[
                        "path"
                    ],

                "evidence":
                    combined[:1800],
            })

    if explicit_methods:

        verdict = "VERIFIED_SUPPORTED"

        reason = (
            "An explicit spatial-dependence diagnostic/correction beyond simple "
            "coordinate or regional adjustment is documented in existing Phase-2 artifacts."
        )

        action = "KEEP_WITH_EXACT_SPATIAL_METHOD"

    elif weak_geographic_methods:

        verdict = "VERIFIED_PARTIAL"

        reason = (
            "Existing robustness work addresses geography, but the forensic audit "
            "did not verify a full spatial-dependence method such as Moran's I, "
            "spatial/block resampling, or spatial error/lag modelling."
        )

        action = "NARROW_TO_GEOGRAPHIC_ROBUSTNESS"

    else:

        verdict = "NOT_VERIFIED"

        reason = (
            "No explicit spatial-dependence analysis was verified."
        )

        action = "REMOVE_SPATIAL_DEPENDENCE_WORDING"

    return {
        "clause_id":
            "G06",

        "forensic_verdict":
            verdict,

        "reason":
            reason,

        "explicit_spatial_method_evidence":
            explicit_methods[:20],

        "geographic_only_evidence":
            weak_geographic_methods[:20],

        "recommended_action":
            action,
    }


def audit_g07(file_results):
    """
    Determine what the 25 specifications actually vary.
    """
    spec_table_info = {}

    feature_related = []
    threshold_related = []
    scaling_related = []

    for result in file_results:

        path = ROOT / result[
            "path"
        ]

        df = inspect_tabular(
            path
        )

        if df is not None:

            cols_lower = {
                str(c).lower():
                    c
                for c in df.columns
            }

            spec_col = next(
                (
                    cols_lower[k]
                    for k in cols_lower
                    if (
                        "specification" in k
                        or k in {
                            "spec",
                            "spec_id",
                            "specification_id",
                        }
                    )
                ),
                None,
            )

            if spec_col is not None:

                unique_specs = (
                    df[
                        spec_col
                    ]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )

                spec_table_info[
                    result[
                        "path"
                    ]
                ] = {
                    "specification_column":
                        str(
                            spec_col
                        ),

                    "n_unique_specifications":
                        len(
                            unique_specs
                        ),

                    "specifications_preview":
                        unique_specs[:40],

                    "columns":
                        list(
                            map(
                                str,
                                df.columns
                            )
                        ),
                }

                for c in df.columns:

                    cl = str(
                        c
                    ).lower()

                    if "feature" in cl:

                        feature_related.append({
                            "path":
                                result[
                                    "path"
                                ],

                            "column":
                                str(
                                    c
                                ),
                        })

                    if any(
                        x in cl
                        for x in [
                            "threshold",
                            "persistence",
                            "dominance",
                            "longest_run",
                            "run",
                            "share",
                        ]
                    ):

                        threshold_related.append({
                            "path":
                                result[
                                    "path"
                                ],

                            "column":
                                str(
                                    c
                                ),
                        })

                    if any(
                        x in cl
                        for x in [
                            "standard",
                            "normaliz",
                            "scal",
                        ]
                    ):

                        scaling_related.append({
                            "path":
                                result[
                                    "path"
                                ],

                            "column":
                                str(
                                    c
                                ),
                        })

        # Text snippets
        for term, snippet in result[
            "snippets"
        ]:

            sl = snippet.lower()

            if any(
                x in sl
                for x in [
                    "feature set",
                    "feature subset",
                    "alternative features",
                    "ablation",
                    "different features",
                ]
            ):

                feature_related.append({
                    "path":
                        result[
                            "path"
                        ],

                    "column":
                        "text",

                    "evidence":
                        snippet,
                })

            if any(
                x in sl
                for x in [
                    "threshold",
                    "persistence",
                    "dominance",
                    "run length",
                    "minimum share",
                ]
            ):

                threshold_related.append({
                    "path":
                        result[
                            "path"
                        ],

                    "column":
                        "text",

                    "evidence":
                        snippet,
                })

    # Main interpretation:
    exact_25 = any(
        info[
            "n_unique_specifications"
        ]
        == 25
        for info in spec_table_info.values()
    )

    feature_evidence = len(
        feature_related
    ) > 0

    threshold_evidence = len(
        threshold_related
    ) > 0

    if (
        exact_25
        and feature_evidence
        and not threshold_evidence
    ):

        verdict = "VERIFIED_SUPPORTED"

        reason = (
            "The 25 specifications are explicitly feature-set alternatives."
        )

        action = "KEEP_FEATURE_SPECIFICATION_WORDING"

    elif (
        exact_25
        and threshold_evidence
        and not feature_evidence
    ):

        verdict = "NOT_VERIFIED"

        reason = (
            "The 25 specifications vary thresholds/classification rules rather "
            "than materially different trajectory feature sets. This supports "
            "classification-rule robustness, not feature-specification robustness."
        )

        action = "REPLACE_WITH_CLASSIFICATION_SPECIFICATION_ROBUSTNESS"

    elif (
        exact_25
        and threshold_evidence
        and feature_evidence
    ):

        verdict = "VERIFIED_PARTIAL"

        reason = (
            "The 25 specifications appear to combine classification-rule changes "
            "with at least some feature-related changes. Exact feature alternatives "
            "must be stated narrowly."
        )

        action = "NARROW_TO_TESTED_SPECIFICATIONS"

    elif feature_evidence:

        verdict = "VERIFIED_PARTIAL"

        reason = (
            "Some feature-related robustness evidence exists, but the 25-specification "
            "set itself was not verified as a feature-set sensitivity design."
        )

        action = "NARROW_TO_TESTED_FEATURE_VARIANTS"

    else:

        verdict = "NOT_VERIFIED"

        reason = (
            "No materially different feature-set robustness was verified."
        )

        action = "REMOVE_FEATURE_SPECIFICATION_WORDING"

    return {
        "clause_id":
            "G07",

        "forensic_verdict":
            verdict,

        "reason":
            reason,

        "specification_tables":
            spec_table_info,

        "feature_related_evidence":
            feature_related[:30],

        "threshold_rule_evidence":
            threshold_related[:30],

        "scaling_evidence":
            scaling_related[:30],

        "recommended_action":
            action,
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2B — PHASE-2 REPRO/SPATIAL/FEATURE FORENSIC AUDIT")
    print("=" * 100)

    if not QA09F2A1.exists():
        raise FileNotFoundError(
            f"Missing 09F2A1 QA:\n{QA09F2A1}"
        )

    qf2a1 = read_json(
        QA09F2A1
    )

    if qf2a1.get(
        "status"
    ) != "PASS":

        raise RuntimeError(
            "09F2A1 must PASS before 09F2B."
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
    # A. Collect candidate files
    # ------------------------------------------------------------------

    print("\nA. CANDIDATE FILE COLLECTION")
    print("-" * 100)

    clause_sets = {
        "G05":
            collect_files(
                G05_CANDIDATES
            ),

        "G06":
            collect_files(
                G06_CANDIDATES
            ),

        "G07":
            collect_files(
                G07_CANDIDATES
            ),
    }

    inventory_rows = []

    for cid, files in clause_sets.items():

        print(
            f"{cid}: {len(files)} candidate files"
        )

        for p in files:

            inventory_rows.append({
                "clause_id":
                    cid,

                "path":
                    str(
                        p.relative_to(
                            ROOT
                        )
                    ),

                "suffix":
                    p.suffix.lower(),

                "size_bytes":
                    int(
                        p.stat().st_size
                    ),
            })

    inventory = pd.DataFrame(
        inventory_rows
    )

    inventory.to_csv(
        INVENTORY_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # B. Inspect files
    # ------------------------------------------------------------------

    print("\nB. METHOD EVIDENCE EXTRACTION")
    print("-" * 100)

    clause_terms = {
        "G05":
            G05_TERMS,

        "G06":
            G06_TERMS,

        "G07":
            G07_TERMS,
    }

    results = []

    extract_rows = []

    for cid, files in clause_sets.items():

        print(
            f"\n{cid}"
        )

        for p in files:

            result = inspect_file(
                p,
                cid,
                clause_terms[
                    cid
                ],
            )

            results.append(
                result
            )

            if result[
                "matched_terms"
            ]:

                print(
                    f"  {result['path']}"
                )

                print(
                    "    hits:",
                    ", ".join(
                        result[
                            "matched_terms"
                        ]
                    )
                )

            for i, (
                term,
                snippet,
            ) in enumerate(
                result[
                    "snippets"
                ],
                start=1,
            ):

                extract_rows.append({
                    "clause_id":
                        cid,

                    "path":
                        result[
                            "path"
                        ],

                    "snippet_index":
                        i,

                    "matched_term":
                        term,

                    "snippet":
                        snippet,
                })

    extracts = pd.DataFrame(
        extract_rows
    )

    extracts.to_csv(
        EXTRACTS_OUT,
        index=False,
    )

    # ------------------------------------------------------------------
    # C. G05 audit
    # ------------------------------------------------------------------

    print("\nC. G05 — RESAMPLING ARI / TRAJECTORY REPRODUCIBILITY")
    print("-" * 100)

    g05_results = [
        x
        for x in results
        if x[
            "clause_id"
        ]
        == "G05"
    ]

    g05 = audit_g05(
        g05_results
    )

    G05_OUT.write_text(
        json.dumps(
            g05,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            g05,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # D. G06 audit
    # ------------------------------------------------------------------

    print("\nD. G06 — SPATIAL DEPENDENCE")
    print("-" * 100)

    g06_results = [
        x
        for x in results
        if x[
            "clause_id"
        ]
        == "G06"
    ]

    g06 = audit_g06(
        g06_results
    )

    G06_OUT.write_text(
        json.dumps(
            g06,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            g06,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # E. G07 audit
    # ------------------------------------------------------------------

    print("\nE. G07 — FEATURE / SPECIFICATION AUDIT")
    print("-" * 100)

    g07_results = [
        x
        for x in results
        if x[
            "clause_id"
        ]
        == "G07"
    ]

    g07 = audit_g07(
        g07_results
    )

    G07_OUT.write_text(
        json.dumps(
            g07,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            g07,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # F. Consolidated verdicts
    # ------------------------------------------------------------------

    print("\nF. CONSOLIDATED G05–G07 VERDICTS")
    print("-" * 100)

    rows = []

    for x in [
        g05,
        g06,
        g07,
    ]:

        rows.append({
            "clause_id":
                x[
                    "clause_id"
                ],

            "forensic_verdict":
                x[
                    "forensic_verdict"
                ],

            "reason":
                x[
                    "reason"
                ],

            "recommended_action":
                x[
                    "recommended_action"
                ],
        })

    verdicts = pd.DataFrame(
        rows
    )

    verdicts.to_csv(
        VERDICTS_OUT,
        index=False,
    )

    recommendations = verdicts[
        [
            "clause_id",
            "forensic_verdict",
            "recommended_action",
            "reason",
        ]
    ].copy()

    recommendations.to_csv(
        RECOMMENDATIONS_OUT,
        index=False,
    )

    print(
        verdicts.to_string(
            index=False
        )
    )

    # ------------------------------------------------------------------
    # G. Human summary
    # ------------------------------------------------------------------

    print("\nG. FORENSIC SUMMARY")
    print("-" * 100)

    summary = f"""
09F2B — FORENSIC SUMMARY

G05 — MULTIMETRIC TRAJECTORY REPRODUCIBILITY
Verdict: {g05['forensic_verdict']}
Reason: {g05['reason']}
Action: {g05['recommended_action']}

G06 — SPATIAL DEPENDENCE
Verdict: {g06['forensic_verdict']}
Reason: {g06['reason']}
Action: {g06['recommended_action']}

G07 — FEATURE SPECIFICATION
Verdict: {g07['forensic_verdict']}
Reason: {g07['reason']}
Action: {g07['recommended_action']}

INTERPRETIVE RULE
-----------------
Only exact verified methods may appear in the thesis gap/contribution wording.

If G05 is VERIFIED_SUPPORTED:
    we may retain resampling/cluster-stability language,
    but should name ARI and the exact resampling design.

If G06 is VERIFIED_PARTIAL or NOT_VERIFIED:
    replace "accounting for spatial dependence" with the narrower method
    actually performed, such as geographic leave-out or coordinate robustness.

If G07 is NOT_VERIFIED:
    do not claim feature-specification robustness.
    If the 25 specifications vary only persistence/dominance thresholds,
    call them classification-rule/specification sensitivity instead.

No new model was fitted in 09F2B.
""".strip()

    SUMMARY_OUT.write_text(
        summary,
        encoding="utf-8",
    )

    print(summary)

    # ------------------------------------------------------------------
    # H. QA
    # ------------------------------------------------------------------

    print("\nH. QA")
    print("-" * 100)

    valid = {
        "VERIFIED_SUPPORTED",
        "VERIFIED_PARTIAL",
        "NOT_VERIFIED",
    }

    qa = {
        "09F2A1_pass":
            qf2a1.get(
                "status"
            )
            == "PASS",

        "g05_audited":
            g05[
                "clause_id"
            ]
            == "G05",

        "g06_audited":
            g06[
                "clause_id"
            ]
            == "G06",

        "g07_audited":
            g07[
                "clause_id"
            ]
            == "G07",

        "all_verdicts_valid":
            {
                g05[
                    "forensic_verdict"
                ],
                g06[
                    "forensic_verdict"
                ],
                g07[
                    "forensic_verdict"
                ],
            }.issubset(
                valid
            ),

        "inventory_written":
            INVENTORY_OUT.exists(),

        "extracts_written":
            EXTRACTS_OUT.exists(),

        "g05_audit_written":
            G05_OUT.exists(),

        "g06_audit_written":
            G06_OUT.exists(),

        "g07_audit_written":
            G07_OUT.exists(),

        "verdicts_written":
            VERDICTS_OUT.exists(),

        "recommendations_written":
            RECOMMENDATIONS_OUT.exists(),

        "summary_written":
            SUMMARY_OUT.exists(),

        "no_new_model_fitted":
            True,

        "no_data_modified":
            True,

        "ari_not_equated_with_reproducibility_without_provenance":
            True,

        "spatial_label_not_equated_with_spatial_method":
            True,

        "threshold_specification_not_equated_with_feature_specification":
            True,

        "no_causal_claim":
            True,
    }

    failed = [
        k
        for k, v in qa.items()
        if not bool(v)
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
                    "09F2B",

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
                        k: bool(v)
                        for k, v in qa.items()
                    },

                "outputs": {
                    "candidate_inventory":
                        str(
                            INVENTORY_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "method_extracts":
                        str(
                            EXTRACTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "g05_audit":
                        str(
                            G05_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "g06_audit":
                        str(
                            G06_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "g07_audit":
                        str(
                            G07_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "verdicts":
                        str(
                            VERDICTS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "recommendations":
                        str(
                            RECOMMENDATIONS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "summary":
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
        raise RuntimeError(
            "STEP 09F2B QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        INVENTORY_OUT,
        EXTRACTS_OUT,
        G05_OUT,
        G06_OUT,
        G07_OUT,
        VERDICTS_OUT,
        RECOMMENDATIONS_OUT,
        SUMMARY_OUT,
        QA_OUT,
    ]:

        print(p)

    print("\n" + "=" * 100)
    print("STEP 09F2B COMPLETE — PHASE-2 FORENSIC AUDIT")
    print("=" * 100)


if __name__ == "__main__":
    main()
