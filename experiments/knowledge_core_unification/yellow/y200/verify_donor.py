"""Verify every actual reverse donor write separately, no variant execution."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y128"))
from selected_archive import selected
def main():
 p=ROOT/"y151/evidence/3809-historical_reverse";a=json.loads((ROOT/"y200/actual.json").read_text())
 r=a["results"][0];w=[]
 for d in selected(Path(str(p)+".native.parts.json"),Path(str(p)+".archive.json"),lambda d:d["stage"]=="writer"and d["wave"]==7):
  v=d["receipt"];assert v["scored"];w.append(dict(source=v["lesson_id"].split("-",2)[2],position=v["position"],weight_sha=v["w_after"]))
 assert r["native_donor_exact"]and r["stages"]==w and len(w)==24
 print("24/24 actual native reverse per-update W SHA exact")
if __name__=="__main__":main()
