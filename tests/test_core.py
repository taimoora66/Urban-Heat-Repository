import pandas as pd
from src.heat_modeling.metrics import regression_metrics,top_fraction_jaccard,rank_stability
from src.heat_modeling.contracts import require_columns,WORLD_REQUIRED

def test_metrics_perfect():
    m=regression_metrics([1,2,3],[1,2,3]); assert m["rmse"]==0; assert round(m["correlation"],8)==1

def test_jaccard_identical():
    a=pd.Series([1,2,3,4,5],index=list("abcde")); assert top_fraction_jaccard(a,a)==1

def test_rank_stability():
    f=pd.DataFrame({"spatial_id":["a","b","c"],"m1":[3,2,1],"m2":[1,2,3]}); assert "rank_spread" in rank_stability(f).columns

def test_contract():
    assert require_columns(pd.DataFrame(columns=sorted(WORLD_REQUIRED)),WORLD_REQUIRED)
