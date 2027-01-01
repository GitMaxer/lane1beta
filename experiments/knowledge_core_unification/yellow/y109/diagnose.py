"""Post-hoc native source-authority versus lexical EOS geometry, no fit."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from diagnose_pair_helper import dec
def cosine(x,M):
 n=np.linalg.norm(x);v=np.linalg.norm(M,axis=1)
 if n<1e-12:return None
 w=v>1e-12
 if not w.any():return None
 return float(np.max(M[w]@x/(v[w]*n)))
def auc(yes,no):
 y=np.array([v for v in yes if v is not None]);n=np.array([v for v in no if v is not None])
 if not len(y)or not len(n):return None
 return float(((y[:,None]>n).sum()+.5*(y[:,None]==n).sum())/(len(y)*len(n)))
def run(path):
 H=hashlib.sha256();hist={};probes={};R=[];t=None
 with path.open("rb")as f:
  for l in f:
   H.update(l);d=json.loads(l);st=d["stage"]
   if st=="margin_guard"and d["role"]=="ONSET":
    hist[d["lesson_id"].split("-",2)[2]]=dec(d["feature"]).astype(np.float64)
   elif st=="all_rival_probe"and d["phase"]==4:
    assert d["kind"]=="actual_current_training_probe";probes[d["source"]]=dec(d["feature"]).astype(np.float64)
   elif st=="panel" and d["tag"]in ("phase-4","negative","revoked"):
    rank=d["ranks"][0];assert rank["eventful"] and rank["position"]==0
    a=[dec(e["read"])for e in d["events"]if e["stage"]=="decoder_component"and e["pos"]==0]
    a=[x for x in a if data_sha256(torch.from_numpy(x))==rank["feature_sha256"]];assert len(a)==1
    x=a[0].astype(np.float64);raw=base64.b64decode(rank["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==rank["score_f32_sha256"]
    s=np.frombuffer(raw,np.float32);assert len(s)==50257 and rank["winner"]==int(s.argmax())
    auth=any(v["stage"]=="relation_selected"and v["authority"]for v in d["scoped"])
    a0=d["actual"];eos=float(s[50256]-s[:50256].max())
    r=dict(tag=d["tag"],key=d["key"],authority=auth,exact=d["exact"],EOS_margin=eos,winner=rank["winner"],blank_eos=bool(a0["decision_ids"]==[50256]and a0["learned_eos"]and not a0["observed_output"].strip()and a0["eventless_decisions"]==0),feature_norm=float(np.linalg.norm(x)),binding_fraction=float(np.linalg.norm(x[128:384])/np.linalg.norm(x)),x=x)
    R.append(r)
   elif st=="terminal":t=d
 assert t["status"]=="COMPLETE" and len(R)==78 and len(hist)>0
 M=np.stack(list(hist.values()));Q=np.stack(list(probes.values())) if probes else None
 for r in R:
  x=r.pop("x");r["teacher_cos"]=cosine(x,M);r["teacher_binding_cos"]=cosine(x[128:384],M[:,128:384])
  r["teacher_nonbinding_cos"]=cosine(np.r_[x[:128],x[384:]],np.c_[M[:,:128],M[:,384:]])
  if Q is not None:r["current_source_cos"]=cosine(x,Q);r["current_binding_cos"]=cosine(x[128:384],Q[:,128:384])
 known=[r for r in R if r["tag"]=="phase-4"];negative=[r for r in R if r["tag"]!="phase-4"]
 assert len(known)==72 and len(negative)==6 and all(not r["authority"]for r in negative)
 metrics={k:auc([r.get(k)for r in known],[r.get(k)for r in negative])for k in ("teacher_cos","teacher_binding_cos","teacher_nonbinding_cos","binding_fraction","current_source_cos","current_binding_cos")}
 metrics["EOS_rejection_AUC"]=auc([r["EOS_margin"]for r in negative],[r["EOS_margin"]for r in known])
 return dict(status="ACTUAL_NATIVE_UNSUPPORTED_SOURCE_GEOMETRY_DIAGNOSTIC",seed=t["seed"],arm=t["arm"],raw_sha256=H.hexdigest(),known_authorized=sum(r["authority"]for r in known),known_exact=sum(r["exact"]for r in known),negative_blank_eos=sum(r["blank_eos"]for r in negative),historical_training_sources=len(hist),current_training_probes=len(probes),AUC_descriptive=metrics,records=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:print(r["arm"],r["known_exact"],r["negative_blank_eos"],r["AUC_descriptive"],flush=True)
if __name__=="__main__":main()
