"""Actual native observed source-level Mesh/readout decomposition vs archived sensory."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y128"))
from selected_archive import selected

def req(v,m):
 if not v:raise ValueError(m)
def dec(r):
 b=base64.b64decode(r["b64"],validate=True);req(hashlib.sha256(b).hexdigest()==r["sha256"],"actual typed vector hash")
 return np.frombuffer(b,dtype=np.dtype(r["dtype"])).reshape(r["shape"]).copy()
def geometry(x,y):
 req(x.shape==y.shape,"matched vector shape");a=x.astype(np.float64);b=y.astype(np.float64);n=np.linalg.norm(a)*np.linalg.norm(b)
 return dict(exact=bool(np.array_equal(x,y)),cos=float(a@b/n)if n>0 else None,rms=float(np.linalg.norm(a-b)/np.sqrt(a.size)),distance=float(np.linalg.norm(a-b)))
def panel(d):
 p={};t={r["pos"]:r for r in d["scoped"]if r["stage"]=="relation_token_transport"}
 a={r["pos"]:r for r in d["scoped"]if r["stage"]=="relation_apical"}
 for r in d["ranks"]:
  pos=r["position"];m=t[pos];q=a[pos];req(m["prefix"]==r["prefix"]==q["prefix"],"actual same committed prefix")
  fv=None;score=None
  if r["eventful"]:
   f=[dec(e["read"])for e in d["events"]if e["stage"]=="decoder_component"and e["pos"]==pos]
   hits=[x for x in f if data_sha256(torch.from_numpy(x))==r["feature_sha256"]]
   req(len(hits)==1,"actual physically read feature identity");fv=hits[0]
   raw=base64.b64decode(r["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==r["score_f32_sha256"],"actual full-vocab scores");score=np.frombuffer(raw,np.float32).copy();req(score.argmax()==r["winner"],"actual winner")
  p[pos]=dict(prefix=r["prefix"],row=q["row"],trace_status=q["trace_status"],trace_sha=q["trace_sha"],mesh=dec(m["native_mesh"]),transmitted=dec(m["actual_transmitted"]),feature=fv,scores=score,margin=r["margin"]if r["eventful"]else None,target=r["target"],winner=r["winner"]if r["eventful"]else None)
 return dict(positions=p,exact=d["exact"],decision=d["actual"]["decision_ids"],ticks=d["actual"]["physical_ticks"])
def run(raw,manifest,receipt,proof):
 H=hashlib.sha256();R={};rows=set();a=proof["observer_raw_sha"];b=proof["apical_raw_sha"];req(proof["status"]=="EXACT_APICAL_PRESLEEP_AND_NATIVE_SOURCE_COMPARISON"and proof["actual_window_exact"],"exact prior source control comparison")
 original=json.loads(receipt.read_text());req(original["raw_sha256"]==a,"same original sensory receipt")
 for d in selected(manifest,receipt,lambda q:q["stage"]=="panel"and q["tag"]in("pre","post","debt")):
  k=d["tag"],d["key"];req(k not in R,"unique archived panel");R[k]=panel(d)
 with raw.open("rb")as f:
  for l in f:
   H.update(l);d=json.loads(l)
   if d["stage"]=="actual_swr_callback":rows.add(d["row"])
   elif d["stage"]=="panel"and d["tag"]in("pre","post","debt"):
    k=d["tag"],d["key"];req(k in R,"matched actual source panel");R[k]=(R[k],panel(d))
 req(H.hexdigest()==b and len(R)==54 and len(rows)==4 and all(isinstance(v,tuple)for v in R.values()),"all54 exact matched panel IDs")
 O=[];panels=[]
 for (tag,key),(x,y)in sorted(R.items()):
  same=sorted(set(x["positions"])&set(y["positions"]))
  panels.append(dict(tag=tag,key=key,observer_exact=x["exact"],apical_exact=y["exact"],observer_decision=x["decision"],apical_decision=y["decision"],observer_ticks=x["ticks"],apical_ticks=y["ticks"]))
  for pos in same:
   u=x["positions"][pos];v=y["positions"][pos]
   if u["prefix"]!=v["prefix"]:continue
   req(u["target"]==v["target"],"same expected scoring target")
   good=u["row"] is not None and u["row"]==v["row"] and u["trace_status"]==v["trace_status"]=="unique" and u["trace_sha"]==v["trace_sha"]
   rec=dict(tag=tag,key=key,position=pos,source_row=u["row"]if good else None,actual_same_source=good,replayed=bool(good and u["row"]in rows),mesh=geometry(u["mesh"],v["mesh"]),transmitted=geometry(u["transmitted"],v["transmitted"]),observer_eventful=u["feature"]is not None,apical_eventful=v["feature"]is not None)
   if u["feature"]is not None and v["feature"]is not None:
    req(u["scores"].shape==v["scores"].shape,"same actual full vocabulary")
    rec.update(feature=geometry(u["feature"],v["feature"]),score=geometry(u["scores"],v["scores"]))
    if u["target"] is not None and u["margin"] is not None and v["margin"] is not None:
     rec.update(margin_before=u["margin"],margin_after=v["margin"],margin_delta=v["margin"]-u["margin"],before_correct=u["winner"]==u["target"],after_correct=v["winner"]==v["target"])
    else:rec["target_unavailable_after_actual_prefix"]=True
   O.append(rec)
 A={}
 for tag in ("pre","post","debt"):
  for g in ("replayed","other","unbound"):
   q=[r for r in O if r["tag"]==tag and r["position"]==0 and ((g=="replayed"and r["replayed"])or(g=="other"and r["actual_same_source"]and not r["replayed"])or(g=="unbound"and not r["actual_same_source"]))]
   h=[r for r in q if "margin_delta"in r]
   A[tag+":"+g]=dict(rows=len(q),both_eventful=len(h),mesh_exact=sum(r["mesh"]["exact"]for r in q),transmitted_exact=sum(r["transmitted"]["exact"]for r in q),mean_mesh_cos=float(np.mean([r["mesh"]["cos"]for r in q]))if q else None,mean_feature_cos=float(np.mean([r["feature"]["cos"]for r in h]))if h else None,mean_margin_delta=float(np.mean([r["margin_delta"]for r in h]))if h else None,observer_correct=sum(r["before_correct"]for r in h),apical_correct=sum(r["after_correct"]for r in h),same_score_bytes=sum(r["score"]["exact"]for r in h))
 return dict(status="EXACT_ACTUAL_MATCHED_APICAL_MESH_PANEL_DIAGNOSTIC",observer_raw_sha=a,apical_raw_sha=b,actual_callback_rows=sorted(rows),aggregates=A,positions=O,panels=panels,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();d=run(a.raw,a.manifest,a.receipt,json.loads(a.proof.read_text()))
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(d["aggregates"])
if __name__=="__main__":main()
