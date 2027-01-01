import argparse,json
from pathlib import Path
import numpy as np
import torch
from trajectory import run,compare,ROOT
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 prior=json.loads((ROOT/"y192"/"actual.json").read_text());q=next(v for v in prior if v["seed"]==3803)
 s=q["stock"];f=q["sorted"];c=run("y179","3803-historical_sorted_stop_quarter");r=compare(s,c);assert r["gains"]==q["gains"]and [v["key"]for v in r["losses"]]==[v["key"]for v in q["losses"]]
 k=r["losses"][0]["source"];i=c["source_keys"].index(k)
 def summarize(v):
  return dict(arm=v["arm"],sha=v["raw_sha256"],W0=v["W0"],source=k,initial=v["initial"][i],fixed=v["final"][i],live=v["actual_final_source"][i],by_role=v["by_role"],trajectory=[dict(lesson=u["lesson_id"],role=u["role"],margin=u["records"][i],cap_01=u["floors"]["0.01"]["cap"])for u in v["updates"]],execution_permitted=False)
 out=dict(seed=3803,stock=summarize(s),sorted=summarize(f),combo=summarize(c),losses=r["losses"],same_gain_loss_case_sets=True,execution_permitted=False)
 with a.out.open("x")as x:json.dump(out,x,sort_keys=True,indent=2);x.write("\n")
 print("loss",r["losses"]);print("combo mask dose",c["by_role"]);print("combo initial fixed live",c["initial"][i],c["final"][i],c["actual_final_source"][i])
if __name__=="__main__":main()
