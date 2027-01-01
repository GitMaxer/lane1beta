"""Exact chosen grouped/transition source packed bodies; no new native read."""
import argparse,json,hashlib,sys,time,statistics
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y176"),str(ROOT/"y128"),str(ROOT/"y135")]
from selected_archive import selected
from diagnose_split import dec
from qualified_read import Binding,build_record
from block_codec import encode,Elided,BOUNDS
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
 for s in json.loads((ROOT/"y204"/"actual.json").read_text()):
  seed=s["seed"];b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json")
  C={};P={}
  for d in selected(man,rec,lambda d:d["stage"]in("paired_source_probe","inverse_calibration")):
   if d["stage"]=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
   else:assert d["authority"] and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION";P[d["phase"],d["source"]]=d
  assert len(C)==36 and len(P)==72
  for arm,y in s["results"].items():
   rows=[];old_entries=[];new_entries=[]
   for r in y["records"]:
    k=r["source"];c=C[k];pre,post=P["pre",k],P["post",k]
    assert pre["row"]==post["row"]==c["row"] and pre["target"]==post["target"] and pre["target"][0]==c["target"]
    assert pre["positions"]["0"]["feature"]["sha256"]==c["pre_feature_sha"] and post["positions"]["0"]["feature"]["sha256"]==c["post_feature_sha"]
    B=Binding(c["row"],k,c["post_feature_sha"],hashlib.sha256((k+":"+str(c["row"])).encode()).hexdigest());x=dec(pre["positions"]["0"]["feature"]).astype(np.float64);z=dec(post["positions"]["0"]["feature"]).astype(np.float64);d=x-z
    for v,l,h in zip(r["alpha"],BOUNDS,BOUNDS[1:]):d[l:h]*=v
    d=d.astype(np.float32);c0=build_record(B,d,"fp32"if r["codec"]=="signed_zero"else r["codec"])
    if c0.packed is None:
     n=len(c0.zero_mask)if c0.zero_mask else 0;rows.append(dict(source=k,original=n,elided=n,elided_mask=None))
    else:
     p0=c0.packed;q=encode(p0);assert q.decode().tobytes()==p0.decode().tobytes()
     rows.append(dict(source=k,original=p0.body_bytes(),elided=q.body_bytes(),elided_mask=q.mask if type(q)is Elided else None))
     old_entries.append(p0);new_entries.append(q)
   old=sum(r["original"]for r in rows);new=sum(r["elided"]for r in rows);assert old==y["payload"] and new<=old
   times=[[],[]]
   for i in range(31):
    for j in (range(2)if i%2==0 else (1,0)):
     t=time.perf_counter_ns();[r.decode()for r in (old_entries,new_entries)[j]];times[j].append((time.perf_counter_ns()-t)/1e6)
   out.append(dict(seed=seed,arm=arm,original=old,elided=new,saved=old-new,elided_rows=sum(r["elided_mask"]is not None for r in rows),original_decode_ms=statistics.median(times[0]),elided_decode_ms=statistics.median(times[1]),records=rows,execution_permitted=False))
 with a.out.open("x")as f:json.dump(out,f,sort_keys=True,indent=2);f.write("\n")
 for r in out:print({k:v for k,v in r.items()if k!="records"})
if __name__=="__main__":main()
