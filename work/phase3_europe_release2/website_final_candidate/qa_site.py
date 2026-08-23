from pathlib import Path
import json
import sys

R = Path(__file__).resolve().parent
errors = []
passes = []

def ok(condition, message):
    (passes if condition else errors).append(message)
    print(("PASS  " if condition else "FAIL  ") + message)

index = R / "index.html"
css = R / "styles.css"
js = R / "app.js"
data = R / "assets" / "data" / "site_data.json"

for p in [index, css, js, data]:
    ok(
        p.exists() and p.stat().st_size > 100,
        f"{p.relative_to(R)} exists and is non-empty"
    )

D = json.loads(
    data.read_text(
        encoding="utf-8"
    )
)

facts = D.get(
    "facts",
    {}
)

for k, v in {
    "urban_centres": 1100,
    "summer_seasons": 35,
    "thermal_dimensions": 3,
    "city_years": 38500,
    "strict_profiles": 87,
    "strict_night": 68,
    "strict_day": 19,
}.items():
    ok(
        facts.get(k) == v,
        f"{k} = {v}"
    )

cities = D.get(
    "cities",
    []
)

metrics = D.get(
    "city_metrics",
    {}
)

strict_profiles = D.get(
    "strict_profiles",
    []
)

typologies = D.get(
    "typology_summary",
    []
)

ok(
    len(cities) == 1100,
    "1,100 cities bound"
)

ok(
    len(metrics) == 1100,
    "1,100 cities have metric evidence"
)

ok(
    len(strict_profiles) == 87,
    "87 strict profiles bound"
)

ok(
    len(typologies) == 5,
    "5 typology clusters resolved"
)

metric_dimensions = {
    key
    for city in metrics.values()
    for key in city.keys()
}

ok(
    metric_dimensions == {"UTCI", "T2M", "NIGHT"},
    "UTCI, T2M and NIGHT metric dimensions present"
)

# End-to-end Milan source validation.
milan = next(
    (
        c for c in cities
        if str(c.get("city_name", "")).lower() == "milan"
    ),
    None
)

ok(
    milan is not None,
    "Milan city identity present"
)

if milan is not None:

    milan_metrics = metrics.get(
        str(milan.get("city_id")),
        {}
    )

    expected_milan = {
        "UTCI": {
            "trend": 0.377710,
            "q": 0.075849,
            "sig": False,
            "rank_1991": 29.0,
            "rank_2025": 54.0,
            "rank_change": 25.0,
        },
        "T2M": {
            "trend": 0.504730,
            "q": 0.027822,
            "sig": True,
            "rank_1991": 63.0,
            "rank_2025": 125.0,
            "rank_change": 62.0,
        },
        "NIGHT": {
            "trend": 0.477127,
            "q": 0.010496,
            "sig": True,
            "rank_1991": 70.0,
            "rank_2025": 118.0,
            "rank_change": 48.0,
        },
    }

    for dim, expected in expected_milan.items():

        observed = milan_metrics.get(
            dim,
            {}
        )

        ok(
            abs(
                float(
                    observed.get(
                        "trend_per_decade",
                        999
                    )
                )
                -
                expected["trend"]
            ) < 1e-5,
            f"Milan {dim} trend matches frozen Phase-2 source"
        )

        ok(
            abs(
                float(
                    observed.get(
                        "hac_q_value",
                        999
                    )
                )
                -
                expected["q"]
            ) < 1e-5,
            f"Milan {dim} HAC q-value matches frozen source"
        )

        ok(
            observed.get(
                "hac_fdr_significant"
            )
            ==
            expected["sig"],
            f"Milan {dim} HAC-FDR status matches frozen source"
        )

        ok(
            float(
                observed.get(
                    "rank_1991",
                    -999
                )
            )
            ==
            expected["rank_1991"],
            f"Milan {dim} 1991 rank matches frozen source"
        )

        ok(
            float(
                observed.get(
                    "rank_2025",
                    -999
                )
            )
            ==
            expected["rank_2025"],
            f"Milan {dim} 2025 rank matches frozen source"
        )

        ok(
            float(
                observed.get(
                    "endpoint_rank_change",
                    -999
                )
            )
            ==
            expected["rank_change"],
            f"Milan {dim} rank change matches frozen source"
        )

for n in range(1, 8):

    ok(
        (
            R
            / "assets"
            / "figures"
            / f"figure-{n}.png"
        ).exists(),
        f"Figure {n} present"
    )

H = index.read_text(
    encoding="utf-8"
)

J = js.read_text(
    encoding="utf-8"
)

C = css.read_text(
    encoding="utf-8"
)

sections = [
    "overview",
    "europe",
    "city",
    "typologies",
    "rankings",
    "evidence",
    "methods",
    "data",
    "about",
]

for s in sections:

    ok(
        f'id="{s}"' in H,
        f"Section {s}"
    )

    ok(
        f'data-route="{s}"' in H,
        f"Route {s}"
    )

ok(
    "assets/data/site_data.json" in J
    and
    "fetch(" in J,
    "Front-end data binding"
)

ok(
    "L.map(" in J
    and
    "tile.openstreetmap.org" in J,
    "Geographic map layer"
)

ok(
    "city_metrics" in J,
    "City metric binding"
)

ok(
    "typology_summary" in J,
    "Typology binding"
)

ok(
    "manifest" in J,
    "Manifest binding"
)

ok(
    "@media" in C,
    "Responsive CSS"
)

for phrase in [
    "observational",
    "does not establish",
    "continental/city-scale",
]:

    ok(
        phrase in H.lower(),
        f"Scientific guardrail: {phrase}"
    )

for k, n in {
    "rank_windows": 6,
    "top20": 6,
    "adjustments": 3,
    "perturbations": 3,
}.items():

    ok(
        len(
            D.get(
                "robustness",
                {}
            ).get(
                k,
                []
            )
        )
        >=
        n,
        f"Robustness {k}"
    )

states = {
    str(
        x.get(
            "state",
            ""
        )
    ).lower()
    for x in D.get(
        "evidence_states",
        []
    )
}

for state in [
    "released",
    "pending",
    "locked",
]:

    ok(
        state in states,
        f"Evidence state {state}"
    )

for bad in [
    "publication-safe",
    "headline-safe",
    "illustrative only",
    "temporary debug",
]:

    ok(
        bad not in (H + J).lower(),
        f"Internal phrase absent: {bad}"
    )

print()
print("=" * 92)
print("ORBIDENSE STEP 78 — FINAL-CANDIDATE WEBSITE QA")
print("=" * 92)
print("PASS:", len(passes))
print("ERRORS:", len(errors))

if errors:
    print()
    print("FINAL WEBSITE QA: FAIL")
    sys.exit(1)

print()
print("FINAL WEBSITE QA: PASS")
