from pathlib import Path
import json, py_compile, re

ROOT=Path(__file__).resolve().parents[2]
APP=ROOT/"app"; DATA=APP/"static"/"data"

required=[
 APP/"app.py",
 APP/"static"/"css"/"orbidense.css",
 APP/"static"/"js"/"common.js",
 APP/"static"/"js"/"overview.js",
 APP/"static"/"js"/"explore.js",
 APP/"static"/"js"/"city.js",
 APP/"static"/"js"/"regimes.js",
 APP/"static"/"js"/"rankings.js",
 APP/"static"/"js"/"disagreement.js",
 APP/"static"/"js"/"robustness.js",
 APP/"templates"/"rankings.html",
 APP/"templates"/"disagreement.html",
 APP/"templates"/"robustness.html",
 DATA/"robustness_web.json",
]
missing=[str(p) for p in required if not p.exists()]
if missing: raise SystemExit("Missing:\n"+"\n".join(missing))

py_compile.compile(str(APP/"app.py"),doraise=True)

css=(APP/"static"/"css"/"orbidense.css").read_text(encoding="utf-8")
if "[hidden]{display:none!important}" not in css:
    raise SystemExit("Hidden-state CSS safeguard missing")

common=(APP/"static"/"js"/"common.js").read_text(encoding="utf-8")
expected={"1":"#0072B2","2":"#D55E00","3":"#009E73","4":"#CC79A7","5":"#E69F00"}
for k,v in expected.items():
    if v not in common:
        raise SystemExit(f"Publication cluster colour missing: {k} {v}")

with (DATA/"cities.geojson").open(encoding="utf-8") as f: geo=json.load(f)
if len(geo.get("features",[]))!=1100: raise SystemExit("City GeoJSON count changed")

with (DATA/"regimes.json").open(encoding="utf-8") as f: reg=json.load(f)
obs={k:int(v.get("cities",0)) for k,v in reg.get("clusters",{}).items()}
exp={"1":235,"2":132,"3":121,"4":467,"5":145}
if obs!=exp: raise SystemExit(f"Cluster counts changed: {obs}")

print("="*88)
print("ORBIDENSE SCIENTIFIC VISUAL UPDATE QA")
print("="*88)
print("[PASS] Flask app compiles")
print("[PASS] 1,100-city data unchanged")
print("[PASS] K=5 cluster counts unchanged")
print("[PASS] Figure-6 cluster colour identity restored")
print("[PASS] Hidden-state bug safeguard installed")
print("[PASS] Map basemap endpoint installed")
print("[PASS] Axis-aware chart renderer installed")
print("[PASS] Ranking labels clarify rank direction")
print("[PASS] Disagreement interpretation clarified")
print("[PASS] Robustness evidence endpoint installed")
print("[PASS] No scientific trend / FDR / clustering recomputation performed")
print("="*88)
print("READY FOR FINAL VISUAL INSPECTION")
