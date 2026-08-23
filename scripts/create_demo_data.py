from pathlib import Path
import numpy as np, pandas as pd
rng=np.random.default_rng(42)
Path("demo_data").mkdir(exist_ok=True)
cities=["Milano","Roma","Torino","Bologna","Firenze","Napoli","Bari","Palermo"]
world=pd.DataFrame({
 "city_id":[f"DEMO{i:02d}" for i in range(len(cities))],"city":cities,"country":["Italy"]*8,
 "metric":["UTCI"]*8,"value":[36.8,38.7,35.6,37.1,37.5,39.4,40.2,41.0],"unit":["degC"]*8,
 "period":["synthetic-demo"]*8,"source_id":["synthetic"]*8,"native_resolution_label":["synthetic"]*8,
 "aggregation_method":["synthetic"]*8,"evidence_status":["synthetic-demo"]*8})
world.to_csv("demo_data/world_demo.csv",index=False)
n=30
city=pd.DataFrame({"spatial_id":[f"NIL{i:02d}" for i in range(1,n+1)],
                   "neighbourhood":[f"Demo neighbourhood {i:02d}" for i in range(1,n+1)]})
base=rng.normal(0,1,n)
for name,shift in [("LST",3),("Air temperature",0),("UTCI",5),("Night temperature",-2)]:
    city[name]=30+shift+2*base+rng.normal(0,1.5,n)
city.to_csv("demo_data/milan_demo.csv",index=False)
rows=[]
for model,noise in [("mean_baseline",2.8),("ridge",1.8),("random_forest",1.4),("hist_gradient_boosting",1.3)]:
    obs=rng.normal(30,4,120); pred=obs+rng.normal(0,noise,120)
    for fold in range(1,6):
        s=slice((fold-1)*24,fold*24)
        for o,p in zip(obs[s],pred[s]): rows.append([model,"spatial_block",fold,float(o),float(p)])
pd.DataFrame(rows,columns=["model","validation_scheme","fold","observed","predicted"]).to_csv("demo_data/validation_demo.csv",index=False)
print("SYNTHETIC DEMO DATA: PASS")
