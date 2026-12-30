"""Retrospective independent held target evaluation, after source policy fixed."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y128"))
from selected_archive import selected
def main():
 for d in json.loads((ROOT/"y204/actual.json").read_text()):
  seed=d["seed"];p=ROOT/"y143/evidence"/f"{seed}-stock"
  panels={r["key"]:r for r in selected(Path(str(p)+".native.parts.json"),Path(str(p)+".archive.json"),lambda r:r["stage"]=="panel" and r["tag"]=="source_calibrated")}
  assert len(panels)==36
  for arm,rs in d["results"].items():
   q=rs["wrappers"];assert all(v["source_target"]==panels[v["wrapper"]]["ranks"][0]["target"] for v in q)
   print(seed,arm,"target matches",36,"actual held first before/uncompressed/packed",*[sum(v[k]==panels[v["wrapper"]]["ranks"][0]["target"]for v in q)for k in ("original_winner","candidate_winner","packed_winner")])
   for v in q:
    if v["changed"]:print(v["wrapper"],panels[v["wrapper"]]["ranks"][0]["target"],panels[v["wrapper"]]["exact"],v["original_winner"],v["candidate_winner"])
if __name__=="__main__":main()
