import argparse
from pathlib import Path
import numpy as np,pandas as pd,geopandas as gpd,xarray as xr
p=argparse.ArgumentParser()
for x in ["cities","netcdf","variable","metric","unit","period","source-id","native-resolution-label","output"]:
    p.add_argument("--"+x,required=True)
p.add_argument("--aggregation",choices=["mean","max","p95"],default="p95")
p.add_argument("--kelvin-to-celsius",action="store_true")
a=p.parse_args()
cities=gpd.read_file(a.cities).to_crs(4326)
missing={"city_id","city","country","geometry"}-set(cities.columns)
if missing: raise ValueError(f"Cities missing columns: {missing}")
ds=xr.open_dataset(a.netcdf)
if a.variable not in ds: raise ValueError(f"{a.variable!r} not found. Available: {list(ds.data_vars)}")
da=ds[a.variable].squeeze(drop=True)
lat=next((x for x in ["latitude","lat","y"] if x in da.coords),None)
lon=next((x for x in ["longitude","lon","x"] if x in da.coords),None)
if not lat or not lon: raise ValueError(f"Could not identify lat/lon. Coords: {list(da.coords)}")
other=[d for d in da.dims if d not in [lat,lon]]
if other:
    if a.aggregation=="mean": red=da.mean(other,skipna=True)
    elif a.aggregation=="max": red=da.max(other,skipna=True)
    else: red=da.quantile(0.95,dim=other,skipna=True)
else: red=da
vals=np.asarray(red.values,dtype=float)
if a.kelvin_to_celsius: vals-=273.15
lats=np.asarray(red[lat].values); lons=np.asarray(red[lon].values)
lg,ag=np.meshgrid(lons,lats)
flat=pd.DataFrame({"lon":lg.ravel(),"lat":ag.ravel(),"value":vals.ravel()}).dropna()
pts=gpd.GeoDataFrame(flat,geometry=gpd.points_from_xy(flat.lon,flat.lat),crs=4326)
rows=[]
for _,c in cities.iterrows():
    inside=pts[pts.geometry.within(c.geometry)|pts.geometry.touches(c.geometry)]
    if inside.empty:
        cent=c.geometry.centroid; idx=((flat.lon-cent.x)**2+(flat.lat-cent.y)**2).idxmin()
        value=float(flat.loc[idx,"value"]); method="nearest_grid_fallback"
    else:
        value=float(inside.value.mean()); method="polygon_grid_mean"
    rows.append({"city_id":str(c.city_id),"city":c.city,"country":c.country,"metric":a.metric,"value":value,"unit":a.unit,
                 "period":a.period,"source_id":a.source_id,"native_resolution_label":a.native_resolution_label,
                 "aggregation_method":method,"evidence_status":"observed/reanalysis"})
out=pd.DataFrame(rows); Path(a.output).parent.mkdir(parents=True,exist_ok=True); out.to_parquet(a.output,index=False)
print(out.head(20).to_string(index=False)); print("WORLD TABLE COMPLETE:",len(out),"cities")
