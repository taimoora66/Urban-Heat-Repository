import numpy as np
import pandas as pd

def regression_metrics(observed,predicted):
    y=np.asarray(observed,dtype=float); p=np.asarray(predicted,dtype=float)
    mask=np.isfinite(y)&np.isfinite(p); y,p=y[mask],p[mask]
    if len(y)==0:
        return {"n":0,"bias":np.nan,"mae":np.nan,"rmse":np.nan,"correlation":np.nan}
    e=p-y
    corr=np.corrcoef(y,p)[0,1] if len(y)>1 and np.std(y)>0 and np.std(p)>0 else np.nan
    return {"n":int(len(y)),"bias":float(np.mean(e)),"mae":float(np.mean(abs(e))),
            "rmse":float(np.sqrt(np.mean(e**2))),
            "correlation":float(corr) if np.isfinite(corr) else np.nan}

def top_fraction_jaccard(a,b,fraction=0.20):
    f=pd.DataFrame({"a":a,"b":b}).dropna()
    if f.empty: return np.nan
    n=max(1,int(np.ceil(len(f)*fraction)))
    A=set(f.nlargest(n,"a").index); B=set(f.nlargest(n,"b").index)
    return len(A&B)/len(A|B)

def rank_stability(metric_frame,id_col="spatial_id"):
    cols=[c for c in metric_frame.columns if c!=id_col]
    ranks=metric_frame[cols].rank(ascending=False,method="average")
    out=pd.DataFrame({id_col:metric_frame[id_col]})
    out["mean_rank"]=ranks.mean(axis=1)
    out["best_rank"]=ranks.min(axis=1)
    out["worst_rank"]=ranks.max(axis=1)
    out["rank_spread"]=out["worst_rank"]-out["best_rank"]
    threshold=max(1,int(np.ceil(len(metric_frame)*0.20)))
    out["top_quintile_count"]=(ranks<=threshold).sum(axis=1)
    return out
