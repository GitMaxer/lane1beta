"""Transfer actual source-only physical drift to prior wrapper features, offline."""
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
 return d["stage"]in ("full_projector_chunk","projector_chain_anchor","relation_token_result","margin_guard","writer","paired_source_probe","terminal")or(d["stage"]=="panel" and d["tag"]in ("B","rehearsal"))

def fit(x,y,q,mode):
 if mode=="identity":return q.copy()
 delta=y-x; mu=delta.mean(0)
 if mode=="translation":return q+mu
 assert mode=="ridge1"
 A=x-x.mean(0);G=A@A.T;lam=np.trace(G)/len(A);assert lam>0
 return q+mu+(q-x.mean(0))@A.T@np.linalg.solve(G+lam*np.eye(len(A)),delta-mu)

def run(manifest,receipt,proof_path,chain_path):
 proof=json.loads(proof_path.read_text());chain=json.loads(chain_path.read_text());rec=json.loads(receipt.read_text())
 assert proof["status"]=="INDEPENDENT_Y108_ACTUAL_SOURCE_PAIR_PARITY_PASS" and chain["status"]=="INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS"and rec["raw_sha256"]==proof["raw_sha256"]==chain["raw_sha256"]
 W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;latest=None;n=0;last=None;t=None;P={};R={}
 for d in selected(manifest,receipt,want):
  st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W);anchor=d
  elif st=="paired_source_probe":
   k=(d["phase"],d["source"]);assert k not in R and d["authority"] and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"
   v=d["positions"]["0"];x=dec(v["feature"]);assert x.shape==(516,)and v["feature_digest"]==data_sha256(torch.from_numpy(x)) and d["projector_sha"]==data_sha256(W)
   R[k]=(d,x.astype(np.float64))
  elif st=="panel"and d["tag"]in ("B","rehearsal"):
   k=(d["tag"],d["key"]);assert k not in P;P[k]=read_panel(d)
  elif st=="margin_guard"and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]
   z=torch.from_numpy(dec(d["projected"]));tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=d["gain"])
   pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()));n+=1
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
   last=r["w_after"]
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and t["arm"]=="stock"and n==chain["chain_updates"]and pending is None and last==sha(W.numpy())
 keys=sorted(k for phase,k in R if phase=="pre");held=sorted(k for tag,k in P if tag=="B")
 assert len(keys)==len(held)==36 and len(R)==len(P)==72
 source_rows={}
 for i,k in enumerate(keys):
  a,b=(R[p,k][0]for p in ("pre","post"));assert a["row"]==b["row"] and a["target"]==b["target"] and a["row"]not in source_rows;source_rows[a["row"]]=i
  for ph,r in (("pre",a),("post",b)):
   m=[v for v in proof["probe_records"]if v["source"]==k and v["projector_sha"]==r["projector_sha"]];assert len(m)==1 and m[0]["positions"]["0"]["feature_sha"]==r["positions"]["0"]["feature"]["sha256"]
 X=np.stack([R["pre",k][1]for k in keys]);Y=np.stack([R["post",k][1]for k in keys])
 Q=np.stack([P["B",k]["x"]for k in held]);A=np.stack([P["rehearsal",k]["x"]for k in held])
 # Group enters only as a disjoint diagnostic split, not prediction feature.
 gsrc=np.array([k.split("-")[1]for k in keys]);gh=np.array([k.split("-")[1]for k in held])
 target=np.array([P["B",k]["target"]for k in held]);assert all(P["B",k]["target"]==P["rehearsal",k]["target"]for k in held)
 truth=score(W,A);observed=np.stack([P["rehearsal",k]["scores"]for k in held]);err=float(np.max(np.abs(truth-observed)));assert err<3e-5
 win=truth.argmax(1);m=margin(truth,target);assert all(bool(win[i]==target[i])==P["rehearsal",k]["first_correct"]for i,k in enumerate(held))
 # Independent source-only scalar calibration; no held data in selection.
 source_target=np.array([R["post",k][0]["target"][0]for k in keys]);D=X-Y
 source_base=margin(score(W,Y),source_target)
 alphas=np.array([0.,.25,.5,1.]);source_m=np.stack([margin(score(W,Y+a*D),source_target)for a in alphas])
 best=source_m.argmax(0);best=np.where(source_m[best,np.arange(len(keys))]>source_base+1e-4,best,0)
 chosen=alphas[best];actual_d=chosen[:,None]*D
 assert np.all(np.linalg.norm(actual_d,axis=1)<=np.linalg.norm(D,axis=1)+1e-12)
 # All correction policies are source-only after the actual matched measured dose.
 # Unknown/changed authority falls back to actual unmodified wrapper read.
 modes=("stock","fixed_inverse","source_calibrated","opposite","wrong_source")
 variants={mode:A.copy()for mode in modes};bound=0;maprows=[]
 for i,k in enumerate(held):
  row=P["B",k]["row"];current=P["rehearsal",k]["row"]
  j=source_rows.get(row) if row==current else None
  if j is None:maprows.append(None);continue
  bound+=1;maprows.append(j)
  same=np.flatnonzero(gsrc==gsrc[j]);same=sorted(same);wrong=same[(same.index(j)+1)%len(same)]
  assert wrong!=j and gsrc[wrong]==gsrc[j]
  d=actual_d[j];other=D[wrong]
  variants["fixed_inverse"][i]+=D[j]
  variants["source_calibrated"][i]+=d
  variants["opposite"][i]-=d
  norm=np.linalg.norm(d);on=np.linalg.norm(other)
  assert on>0 or norm==0
  sham=other*(norm/on) if on>0 else np.zeros_like(other)
  variants["wrong_source"][i]+=sham;assert abs(np.linalg.norm(sham)-norm)<1e-12
 source_records=[dict(source=k,row=R["post",k][0]["row"],target=int(source_target[j]),alpha=float(chosen[j]),margins=source_m[:,j].tolist(),base_margin=float(source_base[j]),chosen_margin=float(source_m[best[j],j]),displacement=float(np.linalg.norm(D[j])),correction=float(np.linalg.norm(actual_d[j])))for j,k in enumerate(keys)]
 # Exact native initial B and current held winner are metrics only.
 old_first=np.array([P["B",k]["first_correct"]for k in held]);current_first=win==target
 items={};records=[]
 for mode,z in variants.items():
  S=score(W,z);v=margin(S,target);w=S.argmax(1);correct=w==target
  R0=[]
  for i,k in enumerate(held):
   j=maprows[i]
   R0.append(dict(key=k,mode=mode,source=keys[j]if j is not None else None,alpha=float(chosen[j])if j is not None else 0.,actual_margin=float(m[i]),corrected_margin=float(v[i]),actual_winner=int(win[i]),corrected_winner=int(w[i]),actual_first=bool(current_first[i]),old_first=bool(old_first[i]),corrected_first=bool(correct[i]),correction_l2=float(np.linalg.norm(z[i]-A[i]))))
  records+=R0
  items[mode]=dict(n=len(R0),positive=int(correct.sum()),old_retained=int((old_first&correct).sum()),current_retained=int((current_first&correct).sum()),current_lost=int((current_first&~correct).sum()),current_gained=int((~current_first&correct).sum()),mean_margin_delta=float(np.mean(v-m)),winner_changes=int((w!=win).sum()),l2_mean=float(np.mean(np.linalg.norm(z-A,axis=1))))
 assert items["stock"]["positive"]==int(current_first.sum()) and np.array_equal(variants["stock"],A)
 return dict(status="EXACT_SOURCE_CALIBRATED_INVERSE_TRANSPORT_DIAGNOSTIC",seed=t["seed"],raw_sha256=rec["raw_sha256"],final_weight_sha=last,native_chain_updates=n,actual_final_score_max_error=err,source_pairs=36,held_wrappers=36,matched_row_bound=bound,source_base_positive=int((source_base>0).sum()),source_calibrated_positive=int((source_m[best,np.arange(len(keys))]>0).sum()),source_improved=int((chosen>0).sum()),source_records=source_records,aggregates=items,records=records,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("pairs",type=Path);p.add_argument("chain",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.pairs,a.chain)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["source_improved"],r["source_base_positive"],r["source_calibrated_positive"],json.dumps(r["aggregates"],sort_keys=True))
if __name__=="__main__":main()
