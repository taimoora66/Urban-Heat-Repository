import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
p=argparse.ArgumentParser(); p.add_argument("--config",required=True); p.add_argument("--output",required=True); a=p.parse_args()
cfg=json.loads(Path(a.config).read_text(encoding="utf-8")); d=pd.read_parquet(cfg["data"]).copy()
d["timestamp"]=pd.to_datetime(d["timestamp"],utc=True); target=cfg["target"]; features=cfg["features"]
for c in [target,"latitude","longitude","timestamp"]+features:
    if c not in d: raise ValueError(f"Missing required model column: {c}")
lat_km=111.32; lon_km=111.32*np.cos(np.deg2rad(d.latitude.mean())); bs=float(cfg.get("block_size_km",2.0))
xb=np.floor((d.longitude-d.longitude.min())*lon_km/bs).astype(int); yb=np.floor((d.latitude-d.latitude.min())*lat_km/bs).astype(int)
d["_group"]=xb.astype(str)+"_"+yb.astype(str)
models={
 "mean_baseline":DummyRegressor(strategy="mean"),
 "ridge":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),Ridge(alpha=1.0)),
 "random_forest":make_pipeline(SimpleImputer(strategy="median"),RandomForestRegressor(n_estimators=300,min_samples_leaf=3,random_state=cfg.get("random_state",42),n_jobs=-1)),
 "hist_gradient_boosting":make_pipeline(SimpleImputer(strategy="median"),HistGradientBoostingRegressor(random_state=cfg.get("random_state",42)))
}
X=d[features]; y=d[target]; rows=[]; groups=d["_group"]
n=min(int(cfg.get("spatial_splits",5)),groups.nunique())
if n<2: raise ValueError("Need at least two spatial groups.")
for fold,(tr,te) in enumerate(GroupKFold(n_splits=n).split(X,y,groups),1):
    for name in cfg["models"]:
        m=clone(models[name]); m.fit(X.iloc[tr],y.iloc[tr]); pred=m.predict(X.iloc[te])
        rows += [[name,"spatial_block",fold,int(idx),float(o),float(p)] for idx,o,p in zip(d.index[te],y.iloc[te],pred)]
d["_summer"]=d.timestamp.dt.year
for yr in sorted(d["_summer"].dropna().unique()):
    tr=d["_summer"]!=yr; te=d["_summer"]==yr
    if tr.sum()==0 or te.sum()==0: continue
    for name in cfg["models"]:
        m=clone(models[name]); m.fit(X.loc[tr],y.loc[tr]); pred=m.predict(X.loc[te])
        rows += [[name,"summer_holdout",int(yr),int(idx),float(o),float(p)] for idx,o,p in zip(d.index[te],y.loc[te],pred)]
out=pd.DataFrame(rows,columns=["model","validation_scheme","fold","row_id","observed","predicted"])
Path(a.output).parent.mkdir(parents=True,exist_ok=True); out.to_parquet(a.output,index=False)
print("MODEL VALIDATION COMPLETE:",len(out),"held-out predictions")
