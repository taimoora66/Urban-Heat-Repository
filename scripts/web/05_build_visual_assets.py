from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "app" / "static" / "data"
WORK = ROOT / "work" / "phase2_longterm"

DATA.mkdir(parents=True, exist_ok=True)

def build_basemap():
    out = DATA / "europe_basemap.geojson"
    candidates = [
        ROOT / "data" / "boundaries" / "natural_earth" / "ne_50m_admin_0_countries.shp",
        ROOT / "data" / "boundaries" / "ne_50m_admin_0_countries.shp",
    ]
    shp = next((p for p in candidates if p.exists()), None)
    if shp is None:
        print("[WARN] Natural Earth shapefile not found; basemap will use fallback grid.")
        return False
    try:
        import geopandas as gpd
        from shapely.geometry import box
        gdf = gpd.read_file(shp).to_crs(4326)
        clip = box(-25.5, 33.5, 45.5, 72.5)
        gdf = gdf[gdf.geometry.intersects(clip)].copy()
        gdf["geometry"] = gdf.geometry.intersection(clip).simplify(0.05, preserve_topology=True)
        keep = [c for c in ["ADMIN","NAME","SOVEREIGNT","geometry"] if c in gdf.columns]
        gdf = gdf[keep]
        out.write_text(gdf.to_json(), encoding="utf-8")
        print(f"[PASS] Europe basemap: {len(gdf)} polygons")
        return True
    except Exception as e:
        print(f"[WARN] Basemap build failed: {e}")
        return False

def records(path):
    import pandas as pd
    df = pd.read_parquet(path)
    return df.where(df.notna(), None).to_dict("records"), list(df.columns)

def classify_robustness():
    result = {
        "status": "summary_only",
        "window_stability": [],
        "top20_stability": [],
        "spatial_concentration": [],
        "country_concentration": [],
        "source_files": [],
    }
    files = list(WORK.rglob("*.parquet"))
    candidates = []
    for p in files:
        n = p.name.lower()
        if any(token in n for token in ["fig07", "robust", "top20", "top_20", "window", "concentration"]):
            candidates.append(p)
    for p in candidates:
        try:
            recs, cols = records(p)
        except Exception:
            continue
        c = " ".join(x.lower() for x in cols)
        bucket = None
        if ("window" in c or "period" in c) and any(x in c for x in ["corr","correlation","rank"]):
            bucket = "window_stability"
        elif "top" in c and any(x in c for x in ["overlap","jaccard","membership","intersection"]):
            bucket = "top20_stability"
        elif any(x in c for x in ["100km","100_km","distance","neighbor","neighbour","local"]) and any(x in c for x in ["concentration","share","count","fraction","percent"]):
            bucket = "spatial_concentration"
        elif "country" in c and any(x in c for x in ["concentration","share","same","fraction","percent"]):
            bucket = "country_concentration"
        if bucket and not result[bucket]:
            result[bucket] = recs[:500]
            result["source_files"].append(str(p.relative_to(ROOT)))
    if any(result[k] for k in ["window_stability","top20_stability","spatial_concentration","country_concentration"]):
        result["status"] = "data_available"
    (DATA / "robustness_web.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("[PASS] robustness_web.json:", result["status"])

if __name__ == "__main__":
    print("="*84)
    print("ORBIDENSE WEB VISUAL ASSET BUILDER")
    print("="*84)
    build_basemap()
    classify_robustness()
    print("="*84)
    print("VISUAL ASSET BUILD COMPLETE")
