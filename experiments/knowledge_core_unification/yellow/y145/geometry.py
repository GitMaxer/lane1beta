"""Orthogonal context-shared and row-specific correction, exact archived native W."""
import argparse,itertools,json
from pathlib import Path
import numpy as np
import torch
from dataset import load,score,margin

GRID=(0.,.25,.5,1.)
def decompose(D,groups):
 P=[];R=[];wrong=[];wrong_ids=[]
 for i,d in enumerate(D):
  same=[j for j,g in enumerate(groups)if g==groups[i]]
  others=[j for j in same if j!=i];assert others
  u=np.mean(D[others],axis=0);norm=np.linalg.norm(u)
  u=u/norm if norm>0 else np.zeros_like(u)
  p=float(d@u)*u;r=d-p
  w=same[(same.index(i)+1)%len(same)];wr=D[w]-float(D[w]@u)*u
  rn,wn=np.linalg.norm(r),np.linalg.norm(wr)
  assert wn>1e-12*max(1.,np.linalg.norm(D[w])) or rn<=1e-12,"degenerate actual wrong residual, no fabricated sham"
  wr=wr*(rn/wn)if rn>1e-12 else np.zeros_like(wr)
  assert abs(float(p@r))<1e-10 and abs(float(p@wr))<1e-10 and abs(np.linalg.norm(wr)-rn)<1e-10 and np.max(np.abs(p+r-d))<1e-12
  P.append(p);R.append(r);wrong.append(wr);wrong_ids.append(w)
 return np.stack(P),np.stack(R),np.stack(wrong),wrong_ids

def select_coeff(S,T,U,y,p,r,allowed):
 base=margin(S,y);n=len(y);candidates=list(allowed);M=np.stack([margin(S+a*T+b*U,y)for a,b in candidates])
 choices=[];deltas=[];best_m=[]
 for j in range(n):
  a,b=min(candidates,key=lambda v:(-M[candidates.index(v),j],np.linalg.norm(v[0]*p[j]+v[1]*r[j]),v))
  z=M[candidates.index((a,b)),j]
  if z<=base[j]+1e-4:a=b=0.;z=base[j]
  choices.append((a,b));deltas.append(a*p[j]+b*r[j]);best_m.append(float(z))
 return np.array(choices),np.stack(deltas),np.array(best_m)

def run(manifest,receipt,pairs,chain):
 d=load(manifest,receipt,pairs,chain);W=d["W"];X=d["X"];Y=d["Y"];D=X-Y;groups=d["gsrc"];keys=d["keys"];held=d["held"];A=d["A"];Prow=d["P"]
 p,r,w,wrong_ids=decompose(D,groups)
 ys=np.array([d["R"]["post",k][0]["target"][0]for k in keys]);S=score(W,Y);T=score(W,p);U=score(W,r);base=margin(S,ys)
 policies={"stock":((0.,0.),),"shared":tuple((a,0.)for a in GRID),"residual":tuple((0.,b)for b in GRID),"coupled":tuple((a,a)for a in GRID),"joint":tuple(itertools.product(GRID,GRID))}
 choices={};delta={};sm={}
 for mode,grid in policies.items():
  choices[mode],delta[mode],sm[mode]=select_coeff(S,T,U,ys,p,r,grid)
  assert np.all(np.linalg.norm(delta[mode],axis=1)<=np.linalg.norm(D,axis=1)+1e-10)
 a,b=choices["joint"].T;shared=a[:,None]*p;residual=b[:,None]*r
 delta["joint_opposite"]=shared-residual;delta["joint_wrong"]=shared+b[:,None]*w
 assert np.max(np.abs(np.linalg.norm(delta["joint_wrong"],axis=1)-np.linalg.norm(delta["joint"],axis=1)))<1e-10 and np.max(np.abs(np.linalg.norm(delta["joint_opposite"],axis=1)-np.linalg.norm(delta["joint"],axis=1)))<1e-10
 src_idx=d["source_rows"];maprows=[]
 for k in held:
  row=Prow["B",k]["row"];current=Prow["rehearsal",k]["row"]
  maprows.append(src_idx.get(row)if row==current else None)
 current=d["win"]==d["target"];old=np.array([Prow["B",k]["first_correct"]for k in held])
 metrics={};records=[]
 for mode,ds in delta.items():
  Q=A.copy()
  for i,j in enumerate(maprows):
   if j is not None:Q[i]+=ds[j]
  S0=score(W,Q);m0=margin(S0,d["target"]);wins=S0.argmax(1);correct=wins==d["target"]
  gains=[k for i,k in enumerate(held)if not current[i] and correct[i]];losses=[k for i,k in enumerate(held)if current[i] and not correct[i]]
  metrics[mode]=dict(positive=int(correct.sum()),old_retained=int((old&correct).sum()),current_retained=int((current&correct).sum()),gains=gains,losses=losses,mean_margin_delta=float(np.mean(m0-d["margin"])),mean_correction_l2=float(np.mean(np.linalg.norm(Q-A,axis=1))))
  records.extend(dict(key=k,mode=mode,source=keys[maprows[i]]if maprows[i]is not None else None,actual_margin=float(d["margin"][i]),changed_margin=float(m0[i]),actual_winner=int(d["win"][i]),changed_winner=int(wins[i]),correct=bool(correct[i]))for i,k in enumerate(held))
 assert metrics["stock"]["positive"]==int(current.sum())
 source_records=[dict(source=k,row=d["R"]["post",k][0]["row"],shared_l2=float(np.linalg.norm(p[j])),residual_l2=float(np.linalg.norm(r[j])),delta_l2=float(np.linalg.norm(D[j])),wrong_source=keys[wrong_ids[j]],base_margin=float(base[j]),choices={m:list(choices[m][j])for m in policies},margins={m:float(sm[m][j])for m in policies})for j,k in enumerate(keys)]
 joint=set(metrics["joint"]["gains"])
 return dict(status="EXACT_ORTHOGONAL_SHARED_LOCAL_DRIFT_DIAGNOSTIC",seed=d["seed"],raw_sha256=d["raw_sha256"],final_weight_sha=d["final_weight_sha"],native_chain_updates=d["chain_updates"],actual_final_score_max_error=d["actual_final_score_max_error"],source_shared_energy_fraction=float(np.sum(p*p)/np.sum(D*D)),source_joint_unique_vs={m:sorted(joint-set(metrics[m]["gains"]))for m in metrics if m!="joint"},source_records=source_records,metrics=metrics,records=records,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("receipt",type=Path);p.add_argument("pairs",type=Path);p.add_argument("chain",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.manifest,a.receipt,a.pairs,a.chain)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["source_shared_energy_fraction"],json.dumps(r["metrics"],sort_keys=True))
if __name__=="__main__":main()
