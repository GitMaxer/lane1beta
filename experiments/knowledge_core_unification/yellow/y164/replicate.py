"""Independently observed W and read features, cross-grid diagnostic."""
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y160"))
from factorial import run
def main():
 p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(3803,3823),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 seed=a.seed;torch.set_num_threads(1)
 b,c=("y108","y136")if seed==3803 else("y150","y150")
 r=run(ROOT,seed,{"stock":(b,f"{seed}-stock"),"quarter":(c,f"{seed}-stop_quarter")})
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["grids"],{k:{m:v[m]for m in ("case_classification","mean_W_effect","mean_read_effect","mean_teacher_x_cos","mean_held_read_cos")}for k,v in r["effects"].items()})
if __name__=="__main__":main()
