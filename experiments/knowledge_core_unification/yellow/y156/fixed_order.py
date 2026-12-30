"""Actual native event chain and fixed-teacher-feature order diagnostic."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128")]
from diagnose_split import sha,dec,score,margin,read_panel
from selected_archive import selected
from ziwago.organism.trainer_handoff import data_sha256
def want(d):
 return d["stage"]in ("full_projector_chunk","projector_chain_anchor","relation_token_result","margin_guard","writer","all_rival_probe","selection","full_benefit_snapshot","terminal")or(d["stage"]=="panel"and d["tag"]in ("B","rehearsal"))
def update(W,z,e,g):
 tile=max(1,(4<<20)//(4*W.shape[1]))
 for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=g)
def run(manifest,receipt,proof_path):
 rec=json.loads(receipt.read_text());proof=json.loads(proof_path.read_text())
 assert proof["status"]=="INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS"and rec["raw_sha256"]==proof["raw_sha256"]
 W=torch.empty((516,50257),dtype=torch.float32);end=0;W0=None;pending=None;last=None;latest=None;E=[];Q={};P={};t=None;sel=None;hist=None;real_score_errors=[]
 for d in selected(manifest,receipt,want):
  st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert W0 is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W);W0=W.clone()
  elif st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe"and d["source"]not in Q;Q[d["source"]]=(dec(d["feature"]).astype(np.float64),d["target"])
  elif st=="full_benefit_snapshot":hist=d["proposal"]["chosen"]
  elif st=="selection":sel=d["chosen"]
  elif st=="panel"and d["tag"]in ("B","rehearsal"):P[d["tag"],d["key"]]=read_panel(d)
  elif st=="margin_guard"and W0 is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   actual=torch.from_numpy(np.frombuffer(raw,np.float32).copy());e=-torch.softmax(actual,dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]
   x=torch.from_numpy(dec(d["feature"]));z=torch.from_numpy(dec(d["projected"]));g=d["gain"]
   native_score=x@W;err=float((native_score-actual).abs().max());real_score_errors.append(err);assert err<3e-5
   update(W,z,e,g);after=sha(W.numpy());pending=(d["lesson_id"],d["role"],wb,after)
   E.append(dict(sid=sid,pos=pos,x=x,z=z,g=g,target=d["target"],native_error=e,before=wb,after=after,score_error=err,actual_score=actual))
  elif st=="writer"and W0 is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
   last=r["w_after"]
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and t["arm"]=="global_q6"and len(E)==proof["chain_updates"]and pending is None and last==sha(W.numpy())and len(Q)==36 and len(P)==72 and len(sel)==len(hist)==12
 blocks={s:[e for e in E if e["sid"]==s]for s in sel};assert [e for s in sel for e in blocks[s]]==E and all([e["pos"]for e in v]==sorted(e["pos"]for e in v)for v in blocks.values())
 replacement=iter(sorted(set(sel)-set(hist)));replaced=[s if s in sel else next(replacement)for s in hist];assert set(replaced)==set(sel)and len(set(hist)&set(sel))==11
 orders={"actual":sel,"historical_replaced":replaced,"reverse":list(reversed(sel)),"rotate1":sel[1:]+sel[:1],"rotate6":sel[6:]+sel[:6]}
 keys=sorted(Q);X=np.stack([Q[k][0]for k in keys]);targets=np.array([Q[k][1]for k in keys])
 held=sorted(k for phase,k in P if phase=="B");Xb=np.stack([P["B",k]["x"]for k in held]);Xf=np.stack([P["rehearsal",k]["x"]for k in held]);y=np.array([P["B",k]["target"]for k in held])
 base=margin(score(W0,X),targets);floor=np.clip(base,0.,.05);positive=base>0
 def metrics(w):
  m=margin(score(w,X),targets);s0=score(w,Xb);s1=score(w,Xf);d0=margin(s0,y);d1=margin(s1,y)
  return dict(source_positive=int((m>0).sum()),source_crossings=int((positive&(m<=0)).sum()),source_floor_losses=int((positive&(m<floor-1e-8)).sum()),source_utility=float(np.logaddexp(0.,-base).sum()-np.logaddexp(0.,-m).sum()-4*np.maximum(floor-m,0.)[positive].sum()),held_frozen_B_first=int((d0>0).sum()),held_observed_q6_final_first=int((d1>0).sum()),held_B_mean_margin=float(d0.mean()),held_q6_final_mean_margin=float(d1.mean()))
 actual_metrics=metrics(W);results={}
 for name,order in orders.items():
  A=W0.clone();error_matches=0;before_matches=0;after_matches=0;maxdelta=0.;sequence=[]
  for s in order:
   for e in blocks[s]:
    before=sha(A.numpy());yhat=e["x"]@A;error=-torch.softmax(yhat,dim=0);error[e["target"]]+=1.
    error_matches+=int(torch.equal(error,e["native_error"]));before_matches+=int(before==e["before"]);maxdelta=max(maxdelta,float((yhat-e["actual_score"]).abs().max()))
    update(A,e["z"],error,e["g"]);after=sha(A.numpy());after_matches+=int(after==e["after"])
    sequence.append(dict(source=s,position=e["pos"],before=before,after=after))
  distance_sq=0.
  for lo in range(0,A.shape[0],32):distance_sq+=float((A[lo:lo+32].double()-W[lo:lo+32].double()).square().sum())
  results[name]=dict(order=order,error_matches=error_matches,before_matches=before_matches,after_matches=after_matches,max_recorded_score_difference=maxdelta,final_weight_distance=float(np.sqrt(distance_sq)),final_weight_sha=sha(A.numpy()),metrics=metrics(A),sequence=sequence)
 return dict(status="EXACT_NATIVE_FIXED_FEATURE_ORDER_DIAGNOSTIC",seed=t["seed"],raw_sha256=rec["raw_sha256"],actual_chain_updates=len(E),actual_W0_sha=sha(W0.numpy()),actual_W1_sha=sha(W.numpy()),actual_native_score_max_error=max(real_score_errors),actual_metrics=actual_metrics,results=results,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.proof)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["actual_metrics"],{k:{v:q[v]for v in ("error_matches","before_matches","after_matches","final_weight_distance","metrics")}for k,q in r["results"].items()})
if __name__=="__main__":main()
