import argparse,json
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("--dataset",required=True); p.add_argument("--request",required=True); p.add_argument("--output",required=True)
a=p.parse_args()
import cdsapi
req=json.loads(Path(a.request).read_text(encoding="utf-8"))
if not isinstance(req,dict) or not req: raise ValueError("Request JSON must be one non-empty object.")
out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
cdsapi.Client().retrieve(a.dataset,req,str(out))
print("CDS DOWNLOAD COMPLETE")
