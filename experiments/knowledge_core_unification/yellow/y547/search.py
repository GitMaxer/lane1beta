"""Finite FIT-only deterministic null orientation search, strict native FP32 guard."""
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y450.protect import basis
from ziwago.organism.trainer_handoff import data_sha256
from experiments.knowledge_core_unification.yellow.y530.run import norm
DRIFT=2e-6;NORM_TOL=1e-6;FP64_NULL_TOL=1e-10;GRAM_TOL=1e-12;OFFSETS=tuple(range(1,33))

def native_scores(W,X):return torch.stack([torch.from_numpy(row).to(W)@W for row in X])

def orientation(A,D,C,X,cols,seed,budget,inc_cap,old=None):
 """Numerically match existing Y459/Y530 formula, independently audit every bound."""
 X=np.asarray(X,dtype=np.float32);delta=C[:,cols].double()-D[:,cols].double();u,s,v=torch.linalg.svd(delta,full_matrices=False);rank=int((s>s[0]*1e-12).sum());U,_=basis(X);rng=np.random.default_rng(seed+7411);q=torch.from_numpy(rng.normal(size=(D.shape[0],rank)));q-=U@(U.T@q);R,_=torch.linalg.qr(q,mode='reduced');assert R.shape[1]==rank;ideal=(R*s[:rank])@v[:rank];target=norm(D,C)
 null=float((torch.from_numpy(X).double()@ideal).abs().max());gram=float((ideal.T@ideal-delta.T@delta).abs().max());S=D.clone();S[:,cols]=(D[:,cols].double()+ideal).float();initial=norm(S,D);scale=target/initial if initial else 0.;S[:,cols]=(D[:,cols].double()+scale*(S[:,cols].double()-D[:,cols].double())).float();actual=norm(S,D);total=norm(S,A);represented=S[:,cols].double()-D[:,cols].double();fp64_represented=float((torch.from_numpy(X).double()@represented).abs().max());represented_gram=float((represented.T@represented-delta.T@delta).abs().max())
 old=native_scores(D,X) if old is None else old;new=native_scores(S,X);err=float((old-new).abs().max());w0=old.argmax(1).tolist();w1=new.argmax(1).tolist();checks=dict(fp64_null=null<=FP64_NULL_TOL,fp64_gram=gram<=GRAM_TOL,norm=abs(actual-target)<=NORM_TOL,stock_budget=total<=budget+1e-8,increment_budget=actual<=inc_cap+1e-8,raw_drift=err<=DRIFT,argmax=w0==w1)
 meta=dict(seed=seed,rank=rank,target_norm=target,represented_norm=actual,total_A_norm=total,ideal_fp64_null=null,ideal_gram_error=gram,represented_fp64_null=fp64_represented,represented_gram_error=represented_gram,raw_max_drift=err,raw_rms_drift=float(((old-new)**2).mean().sqrt()),old_winners=w0,new_winners=w1,old_score_shas=[data_sha256(z) for z in old],new_score_shas=[data_sha256(z) for z in new],candidate_sha=data_sha256(S),active_columns=cols,checks=checks,admitted=all(checks.values()))
 return S,meta

def search(A,D,C,X,cols,seed,budget,inc_cap):
 old=native_scores(D,X);attempts=[]
 for off in OFFSETS:
  S,rec=orientation(A,D,C,X,cols,seed+off,budget,inc_cap,old);rec['offset']=off;attempts.append(rec)
  if rec['admitted']:return S,attempts
 return None,attempts
