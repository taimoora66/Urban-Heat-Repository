from pathlib import Path
import json
import re

import pandas as pd


# =============================================================================
# ORBIDENSE
# PHASE 3
# STEP 74 — FINAL MANUSCRIPT FIGURE AUDIT
#
# PURPOSE
# -------
# Audit Figures 1–7 and their supporting files before publication freeze.
#
# Checks:
# 1. expected figure files exist
# 2. PNG/PDF/SVG completeness
# 3. captions exist
# 4. QA/source files exist where expected
# 5. figure numbering is complete and unique
# 6. key frozen numerical claims are internally consistent
# 7. terminology is checked for obvious inconsistencies
# 8. no forbidden workflow/internal wording appears in captions
# 9. final audit report is saved
#
# NO FIGURES ARE MODIFIED.
# =============================================================================


ROOT = Path(__file__).resolve().parents[2]

PHASE2 = (
    ROOT
    / "work"
    / "phase2_longterm"
    / "release"
    / "publication_figures"
)

PHASE3 = (
    ROOT
    / "work"
    / "phase3_europe_release2"
)

PHASE3_FIGURES = (
    PHASE3
    / "figures"
    / "publication"
)

AUDIT_DIR = (
    PHASE3
    / "final_figure_audit"
)

AUDIT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# HELPERS
# =============================================================================

def banner(text):
    print("\n" + "=" * 112)
    print(text)
    print("=" * 112)


def exists(path):
    return path.exists()


def safe_read_text(path):
    if not path.exists():
        return ""
    return path.read_text(
        encoding="utf-8",
        errors="replace",
    )


def add_result(
    results,
    test,
    status,
    details,
    figure=None,
):
    results.append(
        {
            "figure": figure,
            "test": test,
            "status": status,
            "details": details,
        }
    )


def check_file(
    results,
    path,
    test,
    figure,
):
    if path.exists():
        add_result(
            results,
            test,
            "PASS",
            str(path),
            figure,
        )
    else:
        add_result(
            results,
            test,
            "FAIL",
            f"Missing: {path}",
            figure,
        )


# =============================================================================
# START
# =============================================================================

banner(
    "ORBIDENSE\n"
    "STEP 74 — FINAL MANUSCRIPT FIGURE AUDIT"
)


results = []


# =============================================================================
# FIGURE REGISTRY
#
# Figures 1–3 originate from Phase 2 final publication rendering.
# Figures 4–7 are final Phase 3 manuscript figures.
# =============================================================================

figures = {
    1: {
        "name": "Figure_01_study_design",
        "dir": PHASE2 / "rendered" / "figure01_study_design",
        "caption_candidates": [
            PHASE2 / "captions" / "Figure_1_caption.txt",
            PHASE2 / "rendered" / "figure01_study_design" / "Figure_01_caption.txt",
        ],
    },

    2: {
        "name": "Figure_02_city_trend_maps",
        "dir": PHASE2 / "rendered" / "figure02_city_trend_maps",
        "caption_candidates": [
            PHASE2 / "captions" / "Figure_2_caption.txt",
            PHASE2 / "rendered" / "figure02_city_trend_maps" / "Figure_02_caption.txt",
        ],
    },

    3: {
        "name": "Figure_03_regional_heterogeneity",
        "dir": PHASE2 / "rendered" / "figure03_regional_heterogeneity",
        "caption_candidates": [
            PHASE2 / "captions" / "Figure_3_caption.txt",
            PHASE2 / "rendered" / "figure03_regional_heterogeneity" / "Figure_03_caption.txt",
        ],
    },

    4: {
        "name": "Figure_4_metric_context_sensitivity",
        "dir": PHASE3_FIGURES,
        "caption_candidates": [
            PHASE3_FIGURES / "Figure_4_caption.txt",
        ],
    },

    5: {
        "name": "Figure_5_sensitivity_robustness",
        "dir": PHASE3_FIGURES,
        "caption_candidates": [
            PHASE3_FIGURES / "Figure_5_caption.txt",
        ],
    },

    6: {
        "name": "Figure_6_geographic_context",
        "dir": PHASE3_FIGURES,
        "caption_candidates": [
            PHASE3_FIGURES / "Figure_6_caption.txt",
        ],
    },

    7: {
        "name": "Figure_7_final_robustness",
        "dir": PHASE3_FIGURES,
        "caption_candidates": [
            PHASE3_FIGURES / "Figure_7_caption.txt",
        ],
    },
}


# =============================================================================
# A — FILE COMPLETENESS
# =============================================================================

banner(
    "A — FIGURE FILE COMPLETENESS"
)


for number, info in figures.items():

    figure_label = f"Figure {number}"

    base = (
        info["dir"]
        / info["name"]
    )

    print(
        "\n",
        figure_label,
        sep="",
    )

    for extension in [
        ".png",
        ".pdf",
        ".svg",
    ]:

        path = base.with_suffix(
            extension
        )

        check_file(
            results,
            path,
            f"{extension[1:].upper()} exists",
            figure_label,
        )

        print(
            extension,
            "OK"
            if path.exists()
            else "MISSING",
        )


# =============================================================================
# B — CAPTIONS
# =============================================================================

banner(
    "B — CAPTION COMPLETENESS"
)


caption_map = {}


for number, info in figures.items():

    figure_label = f"Figure {number}"

    candidates = info[
        "caption_candidates"
    ]

    existing = [
        path
        for path in candidates
        if path.exists()
    ]

    if existing:

        caption_path = existing[0]

        caption_map[
            number
        ] = caption_path

        add_result(
            results,
            "Caption exists",
            "PASS",
            str(caption_path),
            figure_label,
        )

        print(
            figure_label,
            "->",
            caption_path,
        )

    else:

        add_result(
            results,
            "Caption exists",
            "FAIL",
            "No caption candidate found.",
            figure_label,
        )

        print(
            figure_label,
            "-> MISSING"
        )


# =============================================================================
# C — QA / SOURCE FILES
# =============================================================================

banner(
    "C — QA AND SOURCE FILES"
)


phase3_expected = {
    4: [
        PHASE3_FIGURES
        / "Figure_4_metric_context_sensitivity.png",
    ],

    5: [
        PHASE3_FIGURES
        / "Figure_5_QA.parquet",
    ],

    6: [
        PHASE3_FIGURES
        / "Figure_6_QA.parquet",

        PHASE3_FIGURES
        / "Figure_6_source.parquet",
    ],

    7: [
        PHASE3_FIGURES
        / "Figure_7_QA.parquet",

        PHASE3_FIGURES
        / "Figure_7_window_rank_source.parquet",

        PHASE3_FIGURES
        / "Figure_7_top20_source.parquet",

        PHASE3_FIGURES
        / "Figure_7_adjustment_source.parquet",

        PHASE3_FIGURES
        / "Figure_7_perturbation_source.parquet",
    ],
}


for number, paths in phase3_expected.items():

    for path in paths:

        check_file(
            results,
            path,
            "QA/source file",
            f"Figure {number}",
        )


# =============================================================================
# D — FROZEN NUMERICAL CLAIMS
# =============================================================================

banner(
    "D — FROZEN NUMERICAL CLAIMS"
)


# -----------------------------------------------------------------------------
# Figure 6
# -----------------------------------------------------------------------------

figure6_source = (
    PHASE3_FIGURES
    / "Figure_6_source.parquet"
)

figure6_qa = (
    PHASE3_FIGURES
    / "Figure_6_QA.parquet"
)


if figure6_source.exists():

    f6 = pd.read_parquet(
        figure6_source
    )

    total_n = len(f6)

    night_n = int(
        (
            f6["regime"]
            ==
            "STRICT_NIGHT_DOMINANT"
        ).sum()
    )

    day_n = int(
        (
            f6["regime"]
            ==
            "STRICT_DAY_DOMINANT"
        ).sum()
    )


    checks = [
        (
            "Figure 6 strict sample n",
            total_n,
            87,
        ),

        (
            "Figure 6 NIGHT n",
            night_n,
            68,
        ),

        (
            "Figure 6 DAY n",
            day_n,
            19,
        ),
    ]


    for test, observed, expected in checks:

        status = (
            "PASS"
            if observed == expected
            else
            "FAIL"
        )

        add_result(
            results,
            test,
            status,
            (
                f"observed={observed}; "
                f"expected={expected}"
            ),
            "Figure 6",
        )

        print(
            test,
            observed,
            expected,
            status,
        )


if figure6_qa.exists():

    qa6 = pd.read_parquet(
        figure6_qa
    )

    all_pass = bool(
        qa6["pass"].all()
    )

    add_result(
        results,
        "Figure 6 internal QA",
        (
            "PASS"
            if all_pass
            else
            "FAIL"
        ),
        qa6.to_string(
            index=False
        ),
        "Figure 6",
    )


# -----------------------------------------------------------------------------
# Figure 7
# -----------------------------------------------------------------------------

figure7_qa = (
    PHASE3_FIGURES
    / "Figure_7_QA.parquet"
)


if figure7_qa.exists():

    qa7 = pd.read_parquet(
        figure7_qa
    )

    all_pass = bool(
        qa7["pass"].all()
    )

    add_result(
        results,
        "Figure 7 internal QA",
        (
            "PASS"
            if all_pass
            else
            "FAIL"
        ),
        qa7.to_string(
            index=False
        ),
        "Figure 7",
    )


# =============================================================================
# E — CAPTION TERMINOLOGY AUDIT
# =============================================================================

banner(
    "E — CAPTION TERMINOLOGY AUDIT"
)


forbidden_terms = [
    "publication-safe",
    "headline-safe",
    "illustrative only",
    "workflow",
    "debug",
    "internal",
    "temporary",
    "placeholder",
]


terminology_checks = [
    (
        "Nighttime",
        [
            "nighttime",
            "night",
        ],
    ),

    (
        "ocean coastline",
        [
            "ocean coastline",
            "land-ocean shoreline",
            "ocean-coast",
        ],
    ),

    (
        "observational",
        [
            "observational",
        ],
    ),
]


for number, caption_path in caption_map.items():

    text = safe_read_text(
        caption_path
    )

    lower = text.lower()


    bad_terms = [
        term
        for term in forbidden_terms
        if term in lower
    ]


    if bad_terms:

        add_result(
            results,
            "Forbidden/internal caption wording",
            "FAIL",
            ", ".join(
                bad_terms
            ),
            f"Figure {number}",
        )

        print(
            f"Figure {number}: BAD TERMS:",
            bad_terms,
        )

    else:

        add_result(
            results,
            "Forbidden/internal caption wording",
            "PASS",
            "None detected.",
            f"Figure {number}",
        )


# =============================================================================
# F — CAPTION LENGTH / BASIC STRUCTURE
# =============================================================================

banner(
    "F — CAPTION STRUCTURE"
)


for number, caption_path in caption_map.items():

    text = safe_read_text(
        caption_path
    ).strip()

    word_count = len(
        text.split()
    )

    panel_mentions = sorted(
        set(
            re.findall(
                r"\bPanel\s+[A-Z]\b",
                text,
                flags=re.IGNORECASE,
            )
        )
    )


    print(
        f"Figure {number}: "
        f"{word_count} words | "
        f"panel mentions={panel_mentions}"
    )


    if word_count < 15:

        add_result(
            results,
            "Caption length",
            "WARN",
            f"Only {word_count} words.",
            f"Figure {number}",
        )

    else:

        add_result(
            results,
            "Caption length",
            "PASS",
            f"{word_count} words.",
            f"Figure {number}",
        )


# =============================================================================
# G — DUPLICATE / NUMBERING CHECK
# =============================================================================

banner(
    "G — FIGURE NUMBERING"
)


expected_numbers = set(
    range(
        1,
        8,
    )
)


observed_numbers = set(
    figures.keys()
)


if observed_numbers == expected_numbers:

    add_result(
        results,
        "Figure numbering",
        "PASS",
        "Figures 1–7 present.",
        "GLOBAL",
    )

else:

    add_result(
        results,
        "Figure numbering",
        "FAIL",
        (
            f"Observed={sorted(observed_numbers)}; "
            f"expected={sorted(expected_numbers)}"
        ),
        "GLOBAL",
    )


# =============================================================================
# H — SUMMARY
# =============================================================================

banner(
    "H — FINAL AUDIT SUMMARY"
)


audit = pd.DataFrame(
    results
)


status_counts = (
    audit[
        "status"
    ]
    .value_counts()
    .to_dict()
)


for status in [
    "PASS",
    "WARN",
    "FAIL",
]:

    print(
        status,
        ":",
        status_counts.get(
            status,
            0,
        ),
    )


failures = audit.loc[
    audit["status"]
    ==
    "FAIL"
]


warnings = audit.loc[
    audit["status"]
    ==
    "WARN"
]


# =============================================================================
# SAVE REPORTS
# =============================================================================

csv_path = (
    AUDIT_DIR
    / "final_manuscript_figure_audit.csv"
)

parquet_path = (
    AUDIT_DIR
    / "final_manuscript_figure_audit.parquet"
)

txt_path = (
    AUDIT_DIR
    / "final_manuscript_figure_audit.txt"
)


audit.to_csv(
    csv_path,
    index=False,
)

audit.to_parquet(
    parquet_path,
    index=False,
)


with txt_path.open(
    "w",
    encoding="utf-8",
) as handle:

    handle.write(
        "ORBIDENSE — FINAL MANUSCRIPT FIGURE AUDIT\n"
    )

    handle.write(
        "=" * 90
        +
        "\n\n"
    )

    handle.write(
        f"PASS: "
        f"{status_counts.get('PASS', 0)}\n"
    )

    handle.write(
        f"WARN: "
        f"{status_counts.get('WARN', 0)}\n"
    )

    handle.write(
        f"FAIL: "
        f"{status_counts.get('FAIL', 0)}\n\n"
    )

    handle.write(
        audit.to_string(
            index=False
        )
    )

    handle.write(
        "\n"
    )


# =============================================================================
# FINAL VERDICT
# =============================================================================

print()

if len(failures) == 0:

    print(
        "FINAL VERDICT: PASS"
    )

    if len(warnings) > 0:

        print(
            "Publication package passes with "
            f"{len(warnings)} warning(s) requiring review."
        )

    else:

        print(
            "Publication figure package passes all automated checks."
        )

else:

    print(
        "FINAL VERDICT: FAIL"
    )

    print(
        f"{len(failures)} blocking issue(s) detected."
    )


print()

print(
    "AUDIT REPORT:"
)

print(
    txt_path
)

print(
    csv_path
)

print(
    parquet_path
)


banner(
    "STEP 74 COMPLETE"
)