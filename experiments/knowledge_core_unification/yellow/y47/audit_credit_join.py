"""Independent ordered native decoder-input credit receipt joins."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
def run(path,audit):
 h=hashlib.sha256();previous=None;c=Counter()
 for l in path.open("rb"):
  h.update(l);r=json.loads(l)
  if previous is not None:
   assert r["stage"]=="margin_guard","credit transform immediately followed by actual local guard"
   sid=r["lesson_id"].split("-",2)[2];assert sid==previous["source"] and (r["role"]=="ONSET")==previous["onset"]
   c["onset"if previous["onset"]else"stop"]+=1
   assert previous["authorized"]==previous["onset"]
   previous=None
  if r["stage"]=="population_gain" and r["kind"]=="transpose_or_other":
   assert r["training"];previous=r
 assert previous is None and h.hexdigest()==audit["raw_sha256"] and c["onset"]==audit["actual_transpose_or_other"]
 return dict(arm=audit["arm"],seed=audit["seed"],actual_ordered_onset_credit_joins=c["onset"],actual_ordered_stop_credit_joins=c["stop"],execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 out=[run(x,json.loads((Path(__file__).parent/"evidence"/(x.stem+".audit.json")).read_text()))for x in a.raw]
 with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
 print(out)
if __name__=="__main__":main()
