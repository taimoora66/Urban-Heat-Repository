from __future__ import annotations
import json
import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
DATA = APP / "static" / "data"

required = [
    APP / "app.py",
    APP / "templates" / "base.html",
    APP / "templates" / "overview.html",
    APP / "templates" / "explore.html",
    APP / "templates" / "city.html",
    APP / "templates" / "regimes.html",
    APP / "templates" / "rankings.html",
    APP / "templates" / "disagreement.html",
    APP / "templates" / "robustness.html",
    APP / "templates" / "methods.html",
    APP / "static" / "css" / "orbidense.css",
    APP / "static" / "js" / "common.js",
    APP / "static" / "js" / "overview.js",
    DATA / "metadata.json",
    DATA / "europe_summary.json",
    DATA / "cities.geojson",
    DATA / "city_index.json",
    DATA / "regimes.json",
    DATA / "rankings.json",
    DATA / "disagreement.json",
]

missing = [str(p) for p in required if not p.exists()]
if missing:
    raise SystemExit("Missing required files:\n" + "\n".join(missing))

py_compile.compile(str(APP / "app.py"), doraise=True)

with (DATA / "cities.geojson").open(encoding="utf-8") as f:
    geo = json.load(f)
with (DATA / "city_index.json").open(encoding="utf-8") as f:
    index = json.load(f)
with (DATA / "europe_summary.json").open(encoding="utf-8") as f:
    europe = json.load(f)
with (DATA / "regimes.json").open(encoding="utf-8") as f:
    regimes = json.load(f)

if len(geo.get("features", [])) != 1100:
    raise SystemExit(f"Expected 1100 GeoJSON features, found {len(geo.get('features', []))}")
if len(index) != 1100:
    raise SystemExit(f"Expected 1100 city-index records, found {len(index)}")

city_files = list((DATA / "cities").glob("*.json"))
if len(city_files) != 1100:
    raise SystemExit(f"Expected 1100 city JSON files, found {len(city_files)}")

expected_clusters = {"1":235,"2":132,"3":121,"4":467,"5":145}
observed = {k:int(v.get("cities",0)) for k,v in regimes.get("clusters",{}).items()}
for k,v in expected_clusters.items():
    if observed.get(k) != v:
        raise SystemExit(f"Cluster {k}: expected {v}, observed {observed.get(k)}")

for metric in ("utci","t2m","night"):
    if metric not in europe.get("trends", {}):
        raise SystemExit(f"Missing Europe trend for {metric}")

print("="*88)
print("ORBIDENSE FINAL WEBSITE QA")
print("="*88)
print("[PASS] Flask app compiles")
print("[PASS] Required templates present")
print("[PASS] CSS and JavaScript assets present")
print("[PASS] 1,100 GeoJSON city features")
print("[PASS] 1,100 city-index records")
print("[PASS] 1,100 per-city JSON records")
print("[PASS] K=5 cluster counts preserved")
print("[PASS] Europe UTCI/T2M/Night trends present")
print("[PASS] Scientific data products not recalculated by frontend QA")
print("="*88)
print("READY TO LAUNCH")
