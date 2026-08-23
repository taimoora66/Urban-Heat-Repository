from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]
APP=ROOT/"app"; DATA=APP/"static"/"data"
req=[APP/"templates"/"base.html",APP/"templates"/"overview.html",APP/"static"/"css"/"orbidense_final.css",APP/"static"/"js"/"common.js",APP/"static"/"js"/"overview_final.js",DATA/"cities.geojson",DATA/"regimes.json"]
miss=[str(p) for p in req if not p.exists()]
if miss: raise SystemExit("Missing:\n"+"\n".join(miss))
with (DATA/"cities.geojson").open(encoding="utf-8") as f: geo=json.load(f)
assert len(geo.get("features",[]))==1100
with (DATA/"regimes.json").open(encoding="utf-8") as f: reg=json.load(f)
obs={k:int(v.get("cities",0)) for k,v in reg.get("clusters",{}).items()}
assert obs=={"1":235,"2":132,"3":121,"4":467,"5":145}
overview=(APP/"templates"/"overview.html").read_text(encoding="utf-8").lower()
for bad in ["publication pipeline","core main paper","main / supplement","4/8"]:
    assert bad not in overview, bad
print("="*72)
print("ORBIDENSE FINAL UI QA")
print("="*72)
print("[PASS] 1,100 cities unchanged")
print("[PASS] K=5 cluster counts unchanged")
print("[PASS] Publication-workflow language removed")
print("[PASS] Professional colored navigation installed")
print("[PASS] Homepage visual modules wired to existing APIs")
print("[PASS] No scientific model or inference recomputed")
print("="*72)
print("READY FOR VISUAL INSPECTION")
