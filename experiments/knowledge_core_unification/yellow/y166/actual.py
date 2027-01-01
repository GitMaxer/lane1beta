import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y165"),str(ROOT/"y128")]
from bench import dec
from selected_archive import selected
from cone import rotate
def run(seed):
 folder="y150"if seed==3823 else"y136";stem=f"{seed}-stop_quarter";b=ROOT/folder/"evidence"/stem
 man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".chain.json").read_text());prev=json.loads((ROOT/"y157"/f"{seed}.json").read_text())
 assert proof["status"]=="INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS"and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"]==prev["raw_sha256"]
 Q={};S={};T={};pending=None;events=[]
 for d in selected(man,rec,lambda d:d["stage"]in("all_rival_probe","paired_source_probe","terminal_dose","margin_guard")):
  st=d["stage"]
  if st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe"and d["source"]not in Q;Q[d["source"]]=dec(d["feature"])
  elif st=="paired_source_probe"and d["phase"]=="pre":
   v=d["positions"]["1"];assert d["authority"] and d["source"]in Q
   if v["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION":
    assert v["target"]==50256 and v["prefix"]==d["target"][:1];S[d["source"]]=dec(v["feature"])
  elif st=="terminal_dose":
   assert pending is None and d["mode"]=="uniform_quarter";pending=d
  elif st=="margin_guard"and d["lesson_id"].startswith("wave7-"):
   sid=d["lesson_id"].split("-",2)[2];x=dec(d["feature"])
   if d["role"]=="ONSET":
    assert sid not in T;T[sid]=x
   else:
    assert pending and pending["source"]==sid and [r["source"]for r in d["records"]]==list(T)
    z=dec(pending["original_direction"]);assert np.array_equal(z*.25,dec(d["projected"]))
    H=np.stack([Q[k]for k in sorted(Q)]+list(T.values()));sk=sorted(S);P=np.stack([S[k]for k in sk]);own=sk.index(sid)if sid in S else None
    _,sv,V=np.linalg.svd(H,full_matrices=False);B=V[:int((sv>1e-10*max(1.,sv[0])).sum())];r=.75*(z-B.T@(B@z));ref=prev["adaptive"][len(events)]
    assert ref["source"]==sid and ref["alpha"]==.75 and abs(x@r-ref["teacher_add_progress"])<1e-10
    q,m=rotate(H,P,z,x,own);dif=P@(q-r);actual32=(.25*z+q).astype(np.float32).astype(np.float64)-(.25*z+r).astype(np.float32).astype(np.float64)
    assert min(dif)>=-1e-10 and np.max(np.abs(H@q))<1e-8 and x@q>=.99*(x@r)-1e-10
    events.append(dict(source=sid,**m,old_teacher=float(x@r),teacher=float(x@q),minimum_all_STOP_change=float(min(dif)),own_original=float(P[own]@r)if own is not None else None,own_new=float(P[own]@q)if own is not None else None,own_change=float(dif[own])if own is not None else None,max_ONSET_fp32_delta=float(np.max(np.abs(H[:36]@actual32))),min_STOP_fp32_delta=float(np.min(P@actual32))));pending=None
 assert len(events)==len(proof["dose_records"]) and pending is None
 return dict(seed=seed,raw_sha256=proof["raw_sha256"],events=events,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
 R=[run(s)for s in(3803,3809,3823)]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:
  e=r["events"];print(r["seed"],len(e),sum(v["angle"]>0 for v in e),sum(v["own_change"]or 0 for v in e),sum(v["teacher"]for v in e)/sum(v["old_teacher"]for v in e),min(v["minimum_all_STOP_change"]for v in e),max(v["max_ONSET_fp32_delta"]for v in e))
if __name__=="__main__":main()
