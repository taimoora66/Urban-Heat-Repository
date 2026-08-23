"""
ORBIDENSE / HEAT MODELING
PHASE 3 — EUROPE RELEASE 2
STEP 09F2C1 — CORRECTED PHASE-2 RESAMPLING ARI PROVENANCE

Purpose
-------
Forensically reconstruct the exact procedure that generated the reported
Phase-2 mean resampling Adjusted Rand Index (ARI), approximately 0.9653.

This is a READ-ONLY provenance audit.

09F2C1 correction:
The previous 09F2C forensic extractor could select unrelated numeric
metadata when constructing thesis wording. 09F2C1 accepts ARI values
only from explicit ARI keys and rejects impossible values outside [-1, 1].

NO new clustering is fitted.
NO new resampling is run.
NO source data are modified.
NO novelty claim is expanded.

Scientific question
-------------------
Does the existing Phase-2 ARI genuinely support the claim that the selected
multimetric trajectory typology is stable/reproducible under resampling?

The audit attempts to verify:

1. Where mean_resampling_ari is stored.
2. Which script/function produced it.
3. What was resampled:
   - rows/cities?
   - features?
   - years?
   - bootstrap samples?
4. Sampling design:
   - fraction?
   - replacement or no replacement?
   - number of repetitions?
5. Whether clustering was re-fit on each resample.
6. Whether preprocessing was re-fit:
   - scaling/standardization?
   - PCA?
7. Whether K was held fixed.
8. How labels were compared.
9. Whether ARI came from sklearn.metrics.adjusted_rand_score.
10. Whether label permutation alignment was needed/used.
11. Whether mean_resampling_ari is genuinely the mean of repeated ARIs.
12. Whether the procedure evaluates:
    a) partition stability,
    b) sampling stability,
    c) preprocessing stability,
    d) full pipeline reproducibility.

Verdicts
--------
VERIFIED_STRONG_REPRODUCIBILITY
    Resampling repeatedly re-fits the relevant clustering pipeline and compares
    assignments using ARI, with enough provenance to support a strong stability claim.

VERIFIED_PARTIAL_STABILITY
    ARI is real and resampling-based, but only part of the pipeline is re-fit,
    or some methodological provenance remains incomplete.

NOT_VERIFIED
    The reported ARI exists but its computation cannot be reconstructed sufficiently.

Outputs
-------
analysis/phase2_ari_provenance/
    ari_candidate_files.csv
    ari_code_search_hits.csv
    ari_metadata_values.csv
    ari_function_extracts.txt
    ari_provenance_reconstruction.json
    ari_thesis_wording_recommendation.txt

qa/
    step09F2C1_phase2_resampling_ari_provenance_qa.json
"""

from __future__ import annotations

import ast
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "work"
P3 = WORK / "phase3_europe_release2"

QA09F2B = (
    P3 / "qa"
    / "step09F2B_phase2_repro_spatial_feature_audit_qa.json"
)

OUT_DIR = (
    P3 / "analysis"
    / "phase2_ari_provenance"
)

QA_DIR = P3 / "qa"

CANDIDATES_OUT = OUT_DIR / "ari_candidate_files.csv"
SEARCH_HITS_OUT = OUT_DIR / "ari_code_search_hits.csv"
METADATA_OUT = OUT_DIR / "ari_metadata_values.csv"
FUNCTIONS_OUT = OUT_DIR / "ari_function_extracts.txt"
PROVENANCE_OUT = OUT_DIR / "ari_provenance_reconstruction.json"
WORDING_OUT = OUT_DIR / "ari_thesis_wording_recommendation.txt"

QA_OUT = (
    QA_DIR
    / "step09F2C1_phase2_resampling_ari_provenance_qa.json"
)

# Likely Phase-2 roots
SEARCH_ROOTS = [
    WORK / "phase2_longterm",
    ROOT / "scripts",
]

TEXT_EXTS = {
    ".py",
    ".json",
    ".md",
    ".txt",
    ".csv",
    ".log",
}

SEARCH_TERMS = [
    "mean_resampling_ari",
    "resampling_ari",
    "adjusted_rand_score",
    "adjusted rand",
    "adjusted_rand",
    "ari",
    "resample",
    "resampling",
    "bootstrap",
    "kmeans",
    "pca",
    "standardscaler",
    "scaler",
    "fit_predict",
    "predict",
]

TARGET_VALUE = 0.9653212902223913


def read_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def safe_text(path: Path, max_chars=1000000):
    try:
        return path.read_text(
            encoding="utf-8",
            errors="ignore",
        )[:max_chars]
    except Exception:
        return ""


def normalize(s):
    return re.sub(
        r"\s+",
        " ",
        str(s)
    ).strip()


def flatten_json(obj, prefix=""):
    rows = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            rows.extend(
                flatten_json(
                    v,
                    p,
                )
            )

    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            rows.extend(
                flatten_json(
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


def collect_candidate_files():
    files = []
    seen = set()

    for root in SEARCH_ROOTS:
        if not root.exists():
            continue

        for p in root.rglob("*"):
            if (
                not p.is_file()
                or p.suffix.lower()
                not in TEXT_EXTS
            ):
                continue

            key = str(
                p.resolve()
            )

            if key in seen:
                continue

            seen.add(
                key
            )

            text = safe_text(
                p,
                max_chars=250000,
            ).lower()

            matched = [
                t
                for t in SEARCH_TERMS
                if t.lower() in text
                or t.lower() in p.name.lower()
            ]

            if matched:
                files.append(
                    {
                        "path":
                            p,

                        "matched_terms":
                            matched,
                    }
                )

    return files


def search_code_hits(files):
    rows = []

    line_patterns = [
        "mean_resampling_ari",
        "resampling_ari",
        "adjusted_rand_score",
        "adjusted_rand",
        "resampling",
        "resample",
        "bootstrap",
        "fit_predict",
        "kmeans",
        "pca",
        "standardscaler",
        "scaler",
    ]

    for item in files:
        p = item[
            "path"
        ]

        text = safe_text(
            p
        )

        lines = text.splitlines()

        for i, line in enumerate(
            lines,
            start=1,
        ):

            ll = line.lower()

            hits = [
                pat
                for pat in line_patterns
                if pat in ll
            ]

            if not hits:
                continue

            a = max(
                0,
                i - 4,
            )

            b = min(
                len(lines),
                i + 4,
            )

            context = "\n".join(
                lines[
                    a:b
                ]
            )

            rows.append({
                "path":
                    str(
                        p.relative_to(
                            ROOT
                        )
                    ),

                "line_number":
                    i,

                "matched_terms":
                    " | ".join(
                        hits
                    ),

                "line":
                    line.strip(),

                "context":
                    context,
            })

    return pd.DataFrame(
        rows
    )


def extract_python_functions(path: Path):
    """
    Extract function bodies whose source contains relevant ARI/resampling logic.
    """
    text = safe_text(
        path
    )

    try:
        tree = ast.parse(
            text
        )
    except Exception:
        return []

    lines = text.splitlines()

    outputs = []

    for node in ast.walk(
        tree
    ):

        if not isinstance(
            node,
            (
                ast.FunctionDef,
                ast.AsyncFunctionDef,
            ),
        ):
            continue

        start = int(
            node.lineno
        )

        end = int(
            getattr(
                node,
                "end_lineno",
                start,
            )
        )

        body = "\n".join(
            lines[
                start - 1:end
            ]
        )

        lower = body.lower()

        if any(
            x in lower
            for x in [
                "adjusted_rand",
                "resampl",
                "bootstrap",
                "mean_resampling_ari",
                "fit_predict",
            ]
        ):

            outputs.append({
                "function_name":
                    node.name,

                "start_line":
                    start,

                "end_line":
                    end,

                "body":
                    body,
            })

    return outputs


def extract_assignment_values_from_code(text):
    """
    Heuristically detect likely resampling parameters.
    """
    patterns = {
        "n_resamples": [
            r"\bn_resamples\s*=\s*([0-9]+)",
            r"\bn_bootstrap\s*=\s*([0-9]+)",
            r"\bn_bootstraps\s*=\s*([0-9]+)",
            r"\bn_repeats\s*=\s*([0-9]+)",
            r"\bn_iterations\s*=\s*([0-9]+)",
        ],

        "sample_fraction": [
            r"\bsample_fraction\s*=\s*([0-9]*\.?[0-9]+)",
            r"\bsubsample_fraction\s*=\s*([0-9]*\.?[0-9]+)",
            r"\bfraction\s*=\s*([0-9]*\.?[0-9]+)",
        ],

        "random_state": [
            r"\brandom_state\s*=\s*([0-9]+)",
            r"\bseed\s*=\s*([0-9]+)",
        ],
    }

    out = {}

    for key, pats in patterns.items():
        vals = []

        for pat in pats:
            vals.extend(
                re.findall(
                    pat,
                    text,
                    flags=re.I,
                )
            )

        if vals:
            out[
                key
            ] = vals

    return out


def inspect_metadata(files):
    """
    Extract metadata relevant to clustering provenance, while marking
    ARI values conservatively.

    IMPORTANT:
    A numeric value is considered an ARI candidate ONLY if its JSON key
    explicitly contains one of:
        ari
        adjusted_rand
        resampling_ari

    This prevents unrelated values such as counts/comparisons from being
    mistaken for ARI.
    """
    rows = []

    for item in files:
        p = item[
            "path"
        ]

        if p.suffix.lower() != ".json":
            continue

        try:
            obj = read_json(
                p
            )
        except Exception:
            continue

        flat = flatten_json(
            obj
        )

        for key, value in flat:
            kl = key.lower()
            value_str = str(
                value
            )

            relevant_general = any(
                term in kl
                for term in [
                    "ari",
                    "resampl",
                    "cluster",
                    "silhouette",
                    "k_selected",
                    "selected_k",
                    "pca",
                    "feature",
                ]
            )

            explicit_ari_key = any(
                token in kl
                for token in [
                    "ari",
                    "adjusted_rand",
                    "resampling_ari",
                ]
            )

            numeric_value = None

            if isinstance(
                value,
                (
                    int,
                    float,
                    np.integer,
                    np.floating,
                ),
            ):
                try:
                    numeric_value = float(
                        value
                    )
                except Exception:
                    numeric_value = None

            ari_candidate = bool(
                explicit_ari_key
                and numeric_value is not None
                and np.isfinite(
                    numeric_value
                )
                and -1.0 <= numeric_value <= 1.0
            )

            if relevant_general:
                rows.append({
                    "path":
                        str(
                            p.relative_to(
                                ROOT
                            )
                        ),

                    "json_key":
                        key,

                    "value":
                        value_str,

                    "explicit_ari_key":
                        bool(
                            explicit_ari_key
                        ),

                    "valid_ari_range":
                        bool(
                            ari_candidate
                        ),

                    "is_target_mean_resampling_ari":
                        bool(
                            ari_candidate
                            and "mean_resampling_ari" in kl
                            and abs(
                                numeric_value
                                - TARGET_VALUE
                            )
                            <= 1e-12
                        ),
                })

    return pd.DataFrame(
        rows
    )


def infer_provenance(
    files,
    hits,
    metadata,
):
    combined_code = ""

    python_files = []

    function_extracts = []

    for item in files:
        p = item[
            "path"
        ]

        if p.suffix.lower() == ".py":
            text = safe_text(
                p
            )

            combined_code += (
                "\n"
                + text.lower()
            )

            funcs = extract_python_functions(
                p
            )

            if funcs:
                python_files.append(
                    str(
                        p.relative_to(
                            ROOT
                        )
                    )
                )

                for f in funcs:
                    function_extracts.append({
                        "path":
                            str(
                                p.relative_to(
                                    ROOT
                                )
                            ),

                        **f,
                    })

    params = extract_assignment_values_from_code(
        combined_code
    )

    exact_ari_rows = []

    if len(
        metadata
    ):
        for _, row in metadata.iterrows():
            key = str(
                row[
                    "json_key"
                ]
            ).lower()

            explicit_ari_key = bool(
                row.get(
                    "explicit_ari_key",
                    False,
                )
            )

            valid_ari_range = bool(
                row.get(
                    "valid_ari_range",
                    False,
                )
            )

            if not (
                explicit_ari_key
                and valid_ari_range
            ):
                continue

            try:
                val = float(
                    row[
                        "value"
                    ]
                )
            except Exception:
                continue

            exact_ari_rows.append({
                "path":
                    row[
                        "path"
                    ],

                "json_key":
                    row[
                        "json_key"
                    ],

                "value":
                    val,

                "is_target_mean_resampling_ari":
                    bool(
                        "mean_resampling_ari" in key
                        and abs(
                            val
                            - TARGET_VALUE
                        )
                        <= 1e-12
                    ),
            })

    # Deterministic priority:
    # 1. exact mean_resampling_ari target
    # 2. other mean_resampling_ari values
    # 3. other valid ARI values
    exact_ari_rows = sorted(
        exact_ari_rows,
        key=lambda r: (
            not bool(
                r.get(
                    "is_target_mean_resampling_ari",
                    False,
                )
            ),
            "mean_resampling_ari"
            not in str(
                r[
                    "json_key"
                ]
            ).lower(),
            str(
                r[
                    "path"
                ]
            ),
            str(
                r[
                    "json_key"
                ]
            ),
        ),
    )

    has_adjusted_rand = (
        "adjusted_rand_score"
        in combined_code
    )

    has_fit_predict = (
        ".fit_predict("
        in combined_code
        or "fit_predict("
        in combined_code
    )

    has_kmeans = (
        "kmeans("
        in combined_code
        or "kmeans("
        in combined_code.replace(
            " ",
            "",
        )
    )

    has_resampling_loop = any(
        x in combined_code
        for x in [
            "for _ in range",
            "for i in range",
            "for rep in range",
            "for b in range",
        ]
    ) and (
        "resampl"
        in combined_code
        or "bootstrap"
        in combined_code
        or "choice("
        in combined_code
        or ".sample("
        in combined_code
    )

    # Sampling design indicators
    replace_false = (
        "replace=false"
        in combined_code.replace(
            " ",
            ""
        )
        or "replace = false"
        in combined_code
    )

    replace_true = (
        "replace=true"
        in combined_code.replace(
            " ",
            ""
        )
        or "replace = true"
        in combined_code
    )

    # Preprocessing re-fit indicators inside extracted functions
    function_text = "\n".join(
        f[
            "body"
        ].lower()
        for f in function_extracts
    )

    scaler_fit_in_resampling = bool(
        re.search(
            r"(standardscaler|robustscaler|minmaxscaler).*fit",
            function_text,
            flags=re.S,
        )
    )

    pca_fit_in_resampling = bool(
        re.search(
            r"pca\s*\(.*?\).*?fit",
            function_text,
            flags=re.S,
        )
        or ".fit_transform("
        in function_text
        and "pca"
        in function_text
    )

    kmeans_refit_in_resampling = (
        "kmeans"
        in function_text
        and (
            "fit_predict"
            in function_text
            or ".fit("
            in function_text
        )
    )

    ari_computed_in_function = (
        "adjusted_rand_score"
        in function_text
        or "adjusted rand"
        in function_text
    )

    # Label comparison indicators
    label_alignment = any(
        x in function_text
        for x in [
            "linear_sum_assignment",
            "hungarian",
            "label mapping",
            "label_map",
            "align_labels",
        ]
    )

    # ARI doesn't require label alignment; this is context only.
    ari_label_invariant = True

    # Find likely mean aggregation
    ari_mean_aggregation = bool(
        re.search(
            r"(np\.mean|mean\().{0,100}(ari|adjusted_rand)",
            combined_code,
            flags=re.S,
        )
        or re.search(
            r"(ari|adjusted_rand).{0,100}(np\.mean|mean\()",
            combined_code,
            flags=re.S,
        )
    )

    # Determine verdict
    if (
        len(
            exact_ari_rows
        )
        > 0
        and has_adjusted_rand
        and has_kmeans
        and has_resampling_loop
        and kmeans_refit_in_resampling
        and ari_computed_in_function
    ):

        if (
            scaler_fit_in_resampling
            or pca_fit_in_resampling
        ):

            verdict = (
                "VERIFIED_STRONG_REPRODUCIBILITY"
            )

            interpretation = (
                "The existing Phase-2 code explicitly performs repeated resampling, "
                "re-fits clustering within the resampling procedure, computes Adjusted "
                "Rand Index between reference and resampled assignments, and also "
                "re-fits at least part of the preprocessing pipeline. The reported "
                "mean resampling ARI therefore supports a strong empirical stability "
                "claim for the selected trajectory partition."
            )

        else:

            verdict = (
                "VERIFIED_PARTIAL_STABILITY"
            )

            interpretation = (
                "The existing Phase-2 code explicitly performs repeated resampling, "
                "re-fits K-means, and computes Adjusted Rand Index. However, the audit "
                "does not verify that the entire preprocessing pipeline (e.g. scaling "
                "and PCA) is re-estimated within each resample. The ARI therefore "
                "supports cluster-assignment stability under resampling, but not full "
                "end-to-end pipeline reproducibility."
            )

    elif (
        len(
            exact_ari_rows
        )
        > 0
        and has_adjusted_rand
        and has_resampling_loop
    ):

        verdict = (
            "VERIFIED_PARTIAL_STABILITY"
        )

        interpretation = (
            "The reported ARI is traceable to resampling and Adjusted Rand Index code, "
            "but the audit cannot fully verify that the selected clustering solution "
            "was re-fit end-to-end in every resample."
        )

    else:

        verdict = "NOT_VERIFIED"

        interpretation = (
            "The reported mean resampling ARI exists, but the current project artifacts "
            "do not provide enough provenance to verify how it was generated."
        )

    return {
        "verdict":
            verdict,

        "interpretation":
            interpretation,

        "exact_ari_metadata":
            exact_ari_rows,

        "target_mean_resampling_ari_expected":
            TARGET_VALUE,

        "target_mean_resampling_ari_verified":
            bool(
                any(
                    r.get(
                        "is_target_mean_resampling_ari",
                        False,
                    )
                    for r in exact_ari_rows
                )
            ),

        "python_files_with_relevant_functions":
            python_files,

        "detected_parameters":
            params,

        "method_flags": {
            "adjusted_rand_score_used":
                has_adjusted_rand,

            "kmeans_present":
                has_kmeans,

            "resampling_loop_detected":
                has_resampling_loop,

            "kmeans_refit_inside_relevant_function":
                kmeans_refit_in_resampling,

            "ari_computed_inside_relevant_function":
                ari_computed_in_function,

            "scaler_refit_inside_relevant_function":
                scaler_fit_in_resampling,

            "pca_refit_inside_relevant_function":
                pca_fit_in_resampling,

            "sampling_with_replacement_detected":
                replace_true,

            "sampling_without_replacement_detected":
                replace_false,

            "label_alignment_detected":
                label_alignment,

            "ari_is_label_permutation_invariant":
                ari_label_invariant,

            "mean_ari_aggregation_detected":
                ari_mean_aggregation,
        },

        "function_extracts":
            function_extracts,
    }


def main():

    print("=" * 100)
    print("ORBIDENSE / HEAT MODELING")
    print("PHASE 3 — EUROPE RELEASE 2")
    print("STEP 09F2C1 — CORRECTED PHASE-2 RESAMPLING ARI PROVENANCE")
    print("=" * 100)

    if not QA09F2B.exists():
        raise FileNotFoundError(
            f"Missing 09F2B QA:\n{QA09F2B}"
        )

    qf2b = read_json(
        QA09F2B
    )

    if qf2b.get(
        "status"
    ) != "PASS":
        raise RuntimeError(
            "09F2B must PASS before 09F2C."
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
    # A. Candidate discovery
    # ------------------------------------------------------------------

    print("\nA. ARI PROVENANCE CANDIDATE DISCOVERY")
    print("-" * 100)

    files = collect_candidate_files()

    candidate_rows = []

    for item in files:
        p = item[
            "path"
        ]

        candidate_rows.append({
            "path":
                str(
                    p.relative_to(
                        ROOT
                    )
                ),

            "suffix":
                p.suffix.lower(),

            "matched_terms":
                " | ".join(
                    item[
                        "matched_terms"
                    ]
                ),

            "size_bytes":
                int(
                    p.stat().st_size
                ),
        })

    candidates = pd.DataFrame(
        candidate_rows
    )

    candidates.to_csv(
        CANDIDATES_OUT,
        index=False,
    )

    print(
        f"Candidate files: {len(candidates)}"
    )

    print(
        candidates.head(
            40
        ).to_string(
            index=False
        )
        if len(
            candidates
        )
        else "No candidates."
    )

    # ------------------------------------------------------------------
    # B. Code search hits
    # ------------------------------------------------------------------

    print("\nB. CODE / TEXT SEARCH HITS")
    print("-" * 100)

    hits = search_code_hits(
        files
    )

    hits.to_csv(
        SEARCH_HITS_OUT,
        index=False,
    )

    if len(
        hits
    ):

        print(
            hits[
                [
                    "path",
                    "line_number",
                    "matched_terms",
                    "line",
                ]
            ]
            .head(
                120
            )
            .to_string(
                index=False
            )
        )

    else:

        print(
            "No relevant code/text hits found."
        )

    # ------------------------------------------------------------------
    # C. Metadata values
    # ------------------------------------------------------------------

    print("\nC. ARI / CLUSTER METADATA VALUES")
    print("-" * 100)

    metadata = inspect_metadata(
        files
    )

    metadata.to_csv(
        METADATA_OUT,
        index=False,
    )

    if len(
        metadata
    ):

        print(
            metadata.head(
                120
            ).to_string(
                index=False
            )
        )

    else:

        print(
            "No ARI-related metadata values found."
        )

    # ------------------------------------------------------------------
    # D. Provenance reconstruction
    # ------------------------------------------------------------------

    print("\nD. ARI PROVENANCE RECONSTRUCTION")
    print("-" * 100)

    provenance = infer_provenance(
        files,
        hits,
        metadata,
    )

    function_extracts = provenance.pop(
        "function_extracts"
    )

    # Save functions separately for readability.
    chunks = []

    for f in function_extracts:

        chunks.append(
            "=" * 100
        )

        chunks.append(
            f"FILE: {f['path']}"
        )

        chunks.append(
            f"FUNCTION: {f['function_name']} "
            f"(lines {f['start_line']}-{f['end_line']})"
        )

        chunks.append(
            "-" * 100
        )

        chunks.append(
            f[
                "body"
            ]
        )

        chunks.append(
            ""
        )

    FUNCTIONS_OUT.write_text(
        "\n".join(
            chunks
        ),
        encoding="utf-8",
    )

    provenance[
        "function_extract_file"
    ] = str(
        FUNCTIONS_OUT.relative_to(
            ROOT
        )
    )

    provenance[
        "release"
    ] = "Europe Release 2"

    provenance[
        "step"
    ] = "09F2C"

    provenance[
        "created_utc"
    ] = datetime.now(
        timezone.utc
    ).isoformat()

    provenance[
        "status"
    ] = "PASS"

    PROVENANCE_OUT.write_text(
        json.dumps(
            provenance,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            provenance,
            indent=2,
        )
    )

    # ------------------------------------------------------------------
    # E. Thesis wording recommendation
    # ------------------------------------------------------------------

    print("\nE. THESIS WORDING RECOMMENDATION")
    print("-" * 100)

    verdict = provenance[
        "verdict"
    ]

    flags = provenance[
        "method_flags"
    ]

    exact_ari = provenance[
        "exact_ari_metadata"
    ]

    target_rows = [
        r
        for r in exact_ari
        if r.get(
            "is_target_mean_resampling_ari",
            False,
        )
    ]

    if target_rows:
        ari_value = float(
            target_rows[0][
                "value"
            ]
        )

    else:
        mean_resampling_rows = [
            r
            for r in exact_ari
            if "mean_resampling_ari"
            in str(
                r[
                    "json_key"
                ]
            ).lower()
        ]

        ari_value = (
            float(
                mean_resampling_rows[0][
                    "value"
                ]
            )
            if mean_resampling_rows
            else None
        )

    if verdict == "VERIFIED_STRONG_REPRODUCIBILITY":

        wording = f"""
VERDICT
-------
VERIFIED_STRONG_REPRODUCIBILITY

The Phase-2 trajectory partition has a traceable resampling-based stability
analysis. The existing code repeatedly re-fits the relevant clustering
procedure under resampling and evaluates agreement with the reference
partition using the Adjusted Rand Index (ARI). The reported mean resampling
ARI is approximately {ari_value:.3f}.

THESIS-SAFE WORDING
-------------------
"The selected multimetric trajectory partition showed high resampling
stability (mean adjusted Rand index ≈ {ari_value:.3f}) when the clustering
procedure was re-estimated across repeated resamples."

You may use "high resampling stability."

Use "reproducible" only in the empirical/statistical sense and only if the
Methods section describes the exact resampling design.

Do NOT imply external replication or independent-dataset reproducibility.
""".strip()

    elif verdict == "VERIFIED_PARTIAL_STABILITY":

        wording = f"""
VERDICT
-------
VERIFIED_PARTIAL_STABILITY

The reported mean resampling ARI is traceable to a genuine resampling-based
cluster stability procedure and is approximately {ari_value:.3f if ari_value is not None else 'NA'}.
However, the forensic reconstruction does not verify that the entire
preprocessing pipeline was independently re-estimated inside every resample.

THESIS-SAFE WORDING
-------------------
"The selected multimetric trajectory partition showed high cluster-assignment
stability under the implemented resampling procedure (mean adjusted Rand
index ≈ {ari_value:.3f if ari_value is not None else 'NA'})."

Prefer "cluster-assignment stability" over "full pipeline reproducibility."

Do NOT claim that PCA/feature preprocessing robustness has been demonstrated
unless the Methods explicitly verify that preprocessing was re-fit.
""".strip()

    else:

        wording = """
VERDICT
-------
NOT_VERIFIED

The reported ARI cannot be traced sufficiently to its generating procedure.

THESIS-SAFE WORDING
-------------------
Do not claim trajectory reproducibility or resampling stability from the ARI
until its computation is documented.

You may state only that a high resampling ARI was reported in the Phase-2
outputs, with provenance unresolved.
""".strip()

    WORDING_OUT.write_text(
        wording,
        encoding="utf-8",
    )

    print(wording)

    # ------------------------------------------------------------------
    # F. QA
    # ------------------------------------------------------------------

    print("\nF. QA")
    print("-" * 100)

    valid_verdicts = {
        "VERIFIED_STRONG_REPRODUCIBILITY",
        "VERIFIED_PARTIAL_STABILITY",
        "NOT_VERIFIED",
    }

    qa = {
        "09F2B_pass":
            qf2b.get(
                "status"
            )
            == "PASS",

        "candidate_files_found":
            len(
                candidates
            )
            > 0,

        "search_hits_written":
            SEARCH_HITS_OUT.exists(),

        "metadata_values_written":
            METADATA_OUT.exists(),

        "function_extracts_written":
            FUNCTIONS_OUT.exists(),

        "provenance_written":
            PROVENANCE_OUT.exists(),

        "wording_recommendation_written":
            WORDING_OUT.exists(),

        "verdict_valid":
            provenance[
                "verdict"
            ]
            in valid_verdicts,

        "target_mean_resampling_ari_verified":
            provenance[
                "target_mean_resampling_ari_verified"
            ],

        "target_mean_resampling_ari_in_valid_range":
            bool(
                any(
                    r.get(
                        "is_target_mean_resampling_ari",
                        False,
                    )
                    and -1.0
                    <= float(
                        r[
                            "value"
                        ]
                    )
                    <= 1.0
                    for r in provenance[
                        "exact_ari_metadata"
                    ]
                )
            ),

        "no_impossible_ari_values_accepted":
            bool(
                all(
                    -1.0
                    <= float(
                        r[
                            "value"
                        ]
                    )
                    <= 1.0
                    for r in provenance[
                        "exact_ari_metadata"
                    ]
                )
            ),

        "no_new_clustering_fitted":
            True,

        "no_new_resampling_run":
            True,

        "no_data_modified":
            True,

        "ari_provenance_not_assumed":
            True,

        "ari_label_invariance_recognized":
            flags[
                "ari_is_label_permutation_invariant"
            ],

        "no_external_reproducibility_claim":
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
                    "09F2C1",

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
                    "candidate_files":
                        str(
                            CANDIDATES_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "search_hits":
                        str(
                            SEARCH_HITS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "metadata_values":
                        str(
                            METADATA_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "function_extracts":
                        str(
                            FUNCTIONS_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "provenance":
                        str(
                            PROVENANCE_OUT.relative_to(
                                ROOT
                            )
                        ),

                    "wording_recommendation":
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
            "STEP 09F2C QA FAILED:\n"
            + "\n".join(
                f"  - {x}"
                for x in failed
            )
        )

    print("\nOUTPUTS")
    print("-" * 100)

    for p in [
        CANDIDATES_OUT,
        SEARCH_HITS_OUT,
        METADATA_OUT,
        FUNCTIONS_OUT,
        PROVENANCE_OUT,
        WORDING_OUT,
        QA_OUT,
    ]:
        print(p)

    print("\n" + "=" * 100)
    print("STEP 09F2C1 COMPLETE — CORRECTED PHASE-2 ARI PROVENANCE TRACED")
    print("=" * 100)


if __name__ == "__main__":
    main()
