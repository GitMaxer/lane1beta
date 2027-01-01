"""Independent actual paired source evidence and original stock parity."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def sha_obj(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def dec(r):
 b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
FIELDS=("actual","ranks","receipts","scoped","events","sidecar_after")
def held_digest(d):return {k:sha_obj(d[k])for k in FIELDS}
def control(path):
 H=hashlib.sha256();P={};t=None
 with path.open("rb")as f:
  for l in f:
   H.update(l);d=json.loads(l)
   if d["stage"]=="panel" and d["tag"]in ("A","B","rehearsal"):P[d["tag"],d["key"]]=held_digest(d)
   elif d["stage"]=="terminal":t=d
 assert t["status"]=="COMPLETE" and t["arm"]=="stock"and len(P)==90
 return H.hexdigest(),P,t
def audit(path,original,control_reader=control):
 H=hashlib.sha256();P={};pairs={};traces={};anchors={};probes={};pre_onsets={};DR={};last_panel=None;t=None;start=None
 with path.open("rb")as f:
  for l in f:
   H.update(l);d=json.loads(l);st=d["stage"]
   if st=="start":start=d
   elif st=="native_pair_credit":pairs[d["pair_id"]]=d
   elif st=="relation_native_trace":traces[d["source"]]=d
   elif st=="wave_anchor":anchors[d["wave"]]=d
   elif st=="all_rival_probe":pre_onsets[d["source"]]=d
   elif st=="panel"and d["tag"]in ("A","B","rehearsal"):P[d["tag"],d["key"]]=held_digest(d)
   elif st=="panel"and d["tag"]in ("training_probe-pair-pre","training_probe-pair-post"):
    assert last_panel is None;last_panel=d
   elif st=="paired_source_probe":
    phase=d["phase"];sid=d["source"];p=last_panel;assert p and p["key"]==sid and p["tag"]=="training_probe-pair-"+phase
    last_panel=None;key=(phase,sid);assert key not in probes
    pair=pairs[d["acquired_pair"]];tr=traces[sid];a=anchors[6 if phase=="pre"else 7]
    assert pair["lesson_id"].split("-",2)[2]==sid and [u["target_token_id"]for u in pair["actual"]]==d["target"]and tr["row"]==d["row"] and tr["fact_status"]=="QUALIFIED"
    assert d["authority"]==any(v["stage"]=="relation_selected"and v["authority"]for v in p["scoped"]) and d["owner"]==p["owner_after"] and d["sidecar"]==p["sidecar_after"] and d["projector_sha"]==a["projector_sha"]and d["clock"]==a["clock"]
    assert d["decision_ids"]==p["actual"]["decision_ids"] and d["learned_EOS"]==p["actual"]["learned_eos"] and d["physical_eval_ticks"]==p["actual"]["physical_ticks"]
    ranks={r["position"]:r for r in p["ranks"]};rec={}
    for pos in (0,1):
     v=d["positions"][str(pos)];r=ranks.get(pos);target=d["target"][pos];prefix=d["target"][:pos]
     ok=bool(d["authority"]and r and r["eventful"] and r["target"]==target and r["prefix"]==prefix and d["decision_ids"][:pos]==prefix)
     events=[dec(e["read"])for e in p["events"]if e["stage"]=="decoder_component"and e["pos"]==pos]
     matches=[x for x in events if r and data_sha256(torch.from_numpy(x))==r["feature_sha256"]]
     ok=ok and len(matches)>0
     assert v["target"]==target and v["prefix"]==prefix
     if ok:
      assert v["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"and len(matches)==1
      z=dec(v["feature"]);assert z.shape==(516,)and np.array_equal(matches[0],z)and data_sha256(torch.from_numpy(z))==v["feature_digest"]==r["feature_sha256"]and v["score_sha"]==r["score_f32_sha256"]and v["winner"]==r["winner"]
      raw=base64.b64decode(r["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==v["score_sha"]and int(np.frombuffer(raw,np.float32).argmax())==v["winner"]
      rec[str(pos)]=dict(status=v["status"],feature_sha=v["feature"]["sha256"],target=target,winner=v["winner"],margin=r["margin"])
      DR[phase,sid,pos]=z.astype(np.float64)
     else:
      assert v["status"]=="UNAVAILABLE_ACTUAL_SOURCE_POSITION"and v["feature"] is None
      rec[str(pos)]=dict(status=v["status"],target=target)
    probes[key]=dict(source=sid,row=d["row"],acquired_pair=d["acquired_pair"],authority=d["authority"],owner=d["owner"],projector_sha=d["projector_sha"],physical_eval_ticks=d["physical_eval_ticks"],positions=rec,learned_EOS=d["learned_EOS"])
   elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and t["arm"]=="stock"and last_panel is None and len(probes)==72 and len(P)==90 and len(pre_onsets)==36
 K=sorted(pre_onsets);assert set(probes)=={(phase,k)for phase in ("pre","post")for k in K}
 refsha,Q,ref=control_reader(original);assert t["seed"]==ref["seed"] and t["train_ticks"]==ref["train_ticks"]==1200 and set(P)==set(Q) and t["B"]==ref["B"]and t["final"]==ref["final"]
 parity={f:sum(P[k][f]==Q[k][f]for k in P)for f in FIELDS}
 req_equal=all(v==90 for v in parity.values())
 assert req_equal,"paired source probes altered original held native control"
 same=sum(probes["pre",k]["positions"]["0"].get("feature_sha")==pre_onsets[k]["feature"]["sha256"]for k in K)
 metrics={}
 for phase in ("pre","post"):
  R=[probes[phase,k]for k in K]
  metrics[phase]=dict(authority=sum(r["authority"]for r in R),ONSET=sum(r["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"for r in R),STOP=sum(r["positions"]["1"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"for r in R),STOP_correct=sum(r["positions"]["1"].get("winner")==50256 for r in R),eval_ticks=sum(r["physical_eval_ticks"]for r in R))
 drift=[]
 for k in K:
  for pos in (0,1):
   if ("pre",k,pos)in DR and ("post",k,pos)in DR:
    x=DR["pre",k,pos];y=DR["post",k,pos];drift.append(dict(source=k,position=pos,cos=float(x@y/(np.linalg.norm(x)*np.linalg.norm(y))),distance=float(np.linalg.norm(x-y))))
 return dict(status="INDEPENDENT_Y108_ACTUAL_SOURCE_PAIR_PARITY_PASS",raw_sha256=H.hexdigest(),original_sha256=refsha,held_panel_parity=parity,seed=t["seed"],actual_train_ticks=t["train_ticks"],pre_ONSET_same_original_probe=same,metrics=metrics,probe_records=list(probes.values()),drift=drift,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("original",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=audit(a.raw,a.original)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print({k:r[k]for k in ("status","seed","held_panel_parity","metrics","pre_ONSET_same_original_probe")})
if __name__=="__main__":main()
