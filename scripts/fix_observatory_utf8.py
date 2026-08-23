from pathlib import Path

files = [
    Path(r"app\static\js\europe_observatory.js"),
    Path(r"app\templates\europe_observatory.html"),
]

replacements = {
    "\u00e2\u2030\u00a5": "\u2265",   # ≥
    "\u00e2\u20ac\u201d": "\u2014",   # —
    "\u00e2\u2020\u2019": "\u2192",   # →
    "\u00c2\u00b7": "\u00b7",         # ·
    "\u00e2\u20ac\u201c": "\u2013",   # –
    "\u00c2\u00b0C": "\u00b0C",       # °C
    "\u00c2\u00b0": "\u00b0",         # °
}

for path in files:
    text = path.read_text(encoding="utf-8")

    for bad, good in replacements.items():
        text = text.replace(bad, good)

    path.write_text(text, encoding="utf-8")

    print("REPAIRED:", path)

print("ORBIDENSE UTF-8 BASIC REPAIR: PASS")
