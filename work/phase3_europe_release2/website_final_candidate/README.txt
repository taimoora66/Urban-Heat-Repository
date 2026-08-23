ORBIDENSE FINAL-CANDIDATE WEBSITE

From project root:
python -m py_compile "scripts\phase3\78_build_orbidense_final_candidate.py"
python "scripts\phase3\78_build_orbidense_final_candidate.py"

Then:
cd "work\phase3_europe_release2\website_final_candidate"
python -m py_compile "qa_site.py"
python "qa_site.py"
python -m http.server 8080 --bind 127.0.0.1

Open:
http://127.0.0.1:8080

Keep website_prototype and website_prototype_v2 as design checkpoints until this version is reviewed.
