"""Actual same-case forward/reverse physical and weight/read comparison."""
import argparse,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("y174_diag",ROOT/"y174"/"diagnose.py");D=importlib.util.module_from_spec(spec);spec.loader.exec_module(D)
sys.path.insert(0,str(ROOT/"y160"))
from factorial import run as factorial
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 specs={"stock":("y108","3809-stock"),"forward":("y151","3809-historical_sorted"),"reverse":("y151","3809-historical_reverse")}
 owners={k:D.load(*v)for k,v in specs.items()}
 physical={k:D.compare(owners[i],owners[j])for k,i,j in [("forward_reverse","forward","reverse"),("stock_reverse","stock","reverse")]}
 fact=factorial(ROOT,3809,specs)
 v=dict(seed=3809,actual_qualified_physical=physical,factorial=fact,execution_permitted=False)
 with a.out.open("x")as f:json.dump(v,f,sort_keys=True,indent=2);f.write("\n")
 for k,d in physical.items():
  q=[x for x in d["rows"]if not x["prefix"]and x["arrays"]["actual_transmitted"]["exact"]]
  print(k,{m:v for m,v in d.items()if m!="rows"});print("identical inputs",len(q),"both teacher",sum("teacher"in x["arrays"]for x in q),"teacher changed",sum("teacher"in x["arrays"]and not x["arrays"]["teacher"]["exact"]for x in q),"event change",sum(x["events"][0]!=x["events"][1]for x in q))
 print(fact["grids"],{k:{m:v[m]for m in("case_classification","mean_W_effect","mean_read_effect","mean_held_read_cos","mean_teacher_x_cos")}for k,v in fact["effects"].items()})
if __name__=="__main__":main()
