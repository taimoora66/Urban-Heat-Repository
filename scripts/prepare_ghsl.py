import argparse
from pathlib import Path
import geopandas as gpd
p=argparse.ArgumentParser()
p.add_argument("--input",required=True); p.add_argument("--id-field",required=True); p.add_argument("--name-field",required=True); p.add_argument("--country-field",required=True)
a=p.parse_args(); g=gpd.read_file(a.input)
print("INPUT CRS:",g.crs); print("ROWS:",len(g)); print("COLUMNS:",g.columns.tolist())
for f in [a.id_field,a.name_field,a.country_field]:
    if f not in g.columns: raise ValueError(f"Field {f!r} not found. Inspect COLUMNS and rerun.")
g=g.rename(columns={a.id_field:"city_id",a.name_field:"city",a.country_field:"country"})[["city_id","city","country","geometry"]].copy()
g["city_id"]=g["city_id"].astype(str); Path("work/boundaries").mkdir(parents=True,exist_ok=True)
g.to_file("work/boundaries/ghsl_cities_global.gpkg",driver="GPKG")
it=g[g["country"].astype(str).str.contains("Italy",case=False,na=False)].copy()
it.to_file("work/boundaries/ghsl_cities_italy.gpkg",driver="GPKG")
print("GLOBAL CITIES:",len(g)); print("ITALIAN CITIES:",len(it))
