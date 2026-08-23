import argparse
from pathlib import Path
import numpy as np,rasterio,geopandas as gpd
from rasterio.mask import mask
p=argparse.ArgumentParser()
p.add_argument("--st-b10",required=True); p.add_argument("--qa-pixel",required=True); p.add_argument("--output",required=True); p.add_argument("--boundary")
a=p.parse_args()
with rasterio.open(a.st_b10) as st, rasterio.open(a.qa_pixel) as qa:
    if st.shape!=qa.shape or st.transform!=qa.transform: raise ValueError("ST_B10 and QA_PIXEL are not aligned.")
    dn=st.read(1).astype("float32"); q=qa.read(1)
    bad=np.zeros(q.shape,dtype=bool)
    for bit in [0,1,2,3,4,5]: bad|=(q&(1<<bit))!=0
    c=dn*0.00341802+149.0-273.15; c[(dn==0)|bad]=np.nan
    profile=st.profile.copy(); profile.update(dtype="float32",nodata=-9999.0,count=1,compress="deflate")
    data=np.where(np.isfinite(c),c,-9999.0).astype("float32")
    if a.boundary:
        from rasterio.io import MemoryFile
        geom=gpd.read_file(a.boundary).to_crs(st.crs)
        with MemoryFile() as mem:
            with mem.open(**profile) as tmp:
                tmp.write(data,1); clipped,tr=mask(tmp,geom.geometry,crop=True,nodata=-9999.0)
                profile.update(height=clipped.shape[1],width=clipped.shape[2],transform=tr); data=clipped[0]
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
with rasterio.open(a.output,"w",**profile) as dst: dst.write(data,1)
print("LANDSAT SCENE PREPROCESSING COMPLETE:",a.output)
