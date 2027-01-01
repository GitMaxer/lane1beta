"""Independent exact native sparse apical source-token/slow-trace receipts."""
import argparse,base64,hashlib,json,math
from pathlib import Path
import numpy as np
import torch

def req(v,m):
 if not v:raise ValueError(m)
def arr(r):
 b=base64.b64decode(r["b64"],validate=True)
 req(hashlib.sha256(b).hexdigest()==r["sha256"],"exact sparse receipt array hash")
 a=np.frombuffer(b,dtype=np.dtype(r["dtype"])).reshape(r["shape"]).copy();req(np.isfinite(a).all(),"finite sparse actual array");return torch.from_numpy(a)
def audit_step(d,callback):
 rows=arr(d["rows"]);x=arr(d["drives"]);e=arr(d["error"]);slow=arr(d["slow_before"]);sa=arr(d["slow_after"])
 before=torch.stack([arr(r)for r in d["weights_before"]]);after=torch.stack([arr(r)for r in d["weights_after"]])
 n=len(d["active_tokens"]);pos=d["position"];gain=d["replay_gain"];scale=d["scale"]
 req(rows.dtype==torch.int64 and 0<len(rows)<=64 and len(set(rows.tolist()))==len(rows)and rows.min()>=0 and x.shape==slow.shape==sa.shape==(len(rows),) and before.shape==after.shape==(len(rows),n) and e.shape==(n,)and len(set(d["active_tokens"]))==n,"actual sparse row/token inventory")
 req(callback["source"]==d["source"] and callback["row"]==d["row"] and callback["tick"]==d["tick"] and callback["trace_payload"][pos]==d["target"]==d["active_tokens"][d["target_col"]],"actual scoped acquired target and event")
 logits=(x@before)*float(gain);expected=-torch.softmax(logits,dim=0);expected[d["target_col"]]+=1.
 req(torch.equal(e,expected),"independent exact native sparse CE")
 strength=max(.1,min(2.2,.5+abs(float(callback["actual_error"]))));base=.85*strength
 bound=abs(float(gain))*base*float(x.square().sum())*float(e.abs().max())
 expected_scale=base*(min(1.,.5/bound)if bound>0 else 1.)
 req(abs(scale-expected_scale)<1e-12 and d["max_logit_step"]<=.500001,"same native apical trust bound")
 delta=(torch.outer(x,e)*float(scale))*(1./(1.+d["kappa"]*slow)).unsqueeze(1)
 pred=before+delta;predslow=(slow*(1.-d["decay"])+d["lambda_cons"]*(delta.abs().sum(1)/n)).clamp(0.,d["trace_cap"])
 req(torch.equal(after,pred)and torch.equal(sa,predslow)and d["outside_unchanged"]and d["inactive_unchanged"],"independent exact actual native weight and shield")
 return dict(source=d["source"],position=pos,rows=len(rows),applied_norm=float(delta.norm()),actual_delta_norm=float((after-before).norm()),max_logit_step=d["max_logit_step"],w_before=d["w_before"],w_after=d["w_after"])
def run(raw):
 H=hashlib.sha256();steps=[];iso=None;R=[];callbacks=[];t=None;prior=None
 for l in raw.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="actual_apical_sparse_update":steps.append(d)
  elif st=="apical_isolation":
   req(iso is None,"single scope isolation receipt");iso=d
  elif st=="actual_swr_callback":
   req(len(steps)==d["apical_updates"]==2 and [s["position"]for s in steps]==[0,1] and iso and iso["source"]==d["source"]and iso["row"]==d["row"]and iso["tick"]==d["tick"] and iso["registered"]==[d["row"]]==d["registrations"] and iso["vocabulary_unchanged"] and iso["feedback_after"] and all(iso[k+"_before"]==iso[k+"_after"]for k in ("base","core","sll")),"actual callback isolation and two native positions")
   req(d["source_eligible"]and d["apical_write_permitted"]and d["native_resolved"]==d["row"]and d["resonance"]>=d["min_resonance"]and d["trace_before"]==d["trace_after"],"actual source unique replay provenance")
   rr=[audit_step(s,d)for s in steps]
   req(rr[0]["w_before"]==d["w_before"]and rr[0]["w_after"]==rr[1]["w_before"]and rr[-1]["w_after"]==d["w_after"]and d["w_before"]!=d["w_after"],"callback actual apical matrix digest chain")
   if prior is not None:req(d["w_before"]==prior,"continuous same-window matrix chain")
   prior=d["w_after"];callbacks.append(dict(source=d["source"],row=d["row"],tick=d["tick"],trace=d["trace_before"],feedback_before=iso["feedback_before"],feedback_after=iso["feedback_after"]));R.extend(rr);steps=[];iso=None
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and t["arm"]=="apical_sensory" and len(callbacks)==4 and len(R)==t["apical_updates"]==8 and not steps and iso is None and t["postwake_train_ticks"]==0 and t["debt"]==[r["source"]for r in callbacks],"complete actual native apical-only replay cohort")
 return dict(status="INDEPENDENT_Y129_APICAL_SPARSE_CHAIN_PASS",seed=t["seed"],arm=t["arm"],raw_sha256=H.hexdigest(),callbacks=callbacks,updates=R,native_updates=8,changed_rows=sum(x["rows"]for x in R),isolated_base_and_sll=True,sparse_row_arithmetic_exact=True,full_matrix_digest_chain=True,full_matrix_reconstructed=False,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print(r)
if __name__=="__main__":main()
