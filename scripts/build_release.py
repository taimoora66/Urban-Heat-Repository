import argparse,json,shutil
from datetime import datetime,timezone
from pathlib import Path
p=argparse.ArgumentParser()
for x in ["world","city","validation","cooling"]: p.add_argument(f"--{x}")
p.add_argument("--release-id",required=True)
p.add_argument("--status",choices=["synthetic-demo","candidate","published"],required=True)
p.add_argument("--output",default="data/releases/current")
a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
for old in out.iterdir():
    if old.is_file(): old.unlink()
files={}
for key,src in [("world",a.world),("city",a.city),("validation",a.validation),("cooling",a.cooling)]:
    if src:
        s=Path(src)
        if not s.exists(): raise FileNotFoundError(s)
        dest=out/f"{key}{s.suffix}"; shutil.copy2(s,dest); files[key]=dest.name
manifest={"release_id":a.release_id,"status":a.status,"generated_at":datetime.now(timezone.utc).isoformat(),
          "synthetic":a.status=="synthetic-demo","files":files,
          "limitations":["Synthetic releases are for software testing only." if a.status=="synthetic-demo" else "Candidate outputs require scientific review before publication.",
                         "Exposure metrics are not equivalent to validated health risk."]}
(out/"release_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
print(f"RELEASE BUILT: {a.release_id} [{a.status}]")
