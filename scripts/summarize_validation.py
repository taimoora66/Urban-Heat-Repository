import sys,pandas as pd
from src.heat_modeling.metrics import regression_metrics
d=pd.read_parquet(sys.argv[1]); rows=[]
for (m,s),g in d.groupby(["model","validation_scheme"]): rows.append({"model":m,"validation_scheme":s,**regression_metrics(g.observed,g.predicted)})
print(pd.DataFrame(rows).sort_values(["validation_scheme","rmse"]).to_string(index=False))
