"""Actual native event sparse shield receipt, no alternative update path."""
import math
import torch
from ziwago.organism.trainer_handoff import data_sha256
from fresh_source_alias_capture import tensor

def req(v,m):
 if not v:raise RuntimeError(m)
def capture(ro,p,emit,original,tick):
 calls=[]
 def observe(w,d,error,scale,protect=False,row_gain=None):
  pos=len(calls);req(pos<len(p.target) and w is ro.w_swr_dend_out and not protect and row_gain is None and d.ndim==1 and error.ndim==1 and math.isfinite(scale)and scale>0,"actual scoped native apical local write")
  n=len(ro.col_to_tok);rows=torch.nonzero(d,as_tuple=False).flatten();target=int(p.target[pos]);col=ro.tok_to_col.get(target)
  req(0<n<=4096 and error.numel()==n and 0<len(rows)<=64 and col is not None and w.numel()<=16*1024**2 and len(ro.shield.u_slow)==w.shape[0],"bounded actual native apical feature inventory")
  before=w.index_select(0,rows)[:,:n].clone();slow=ro.shield.u_slow.index_select(0,rows).clone();dr=d.index_select(0,rows).clone();mask=torch.ones(w.shape[0],dtype=torch.bool,device=w.device);mask[rows]=False
  outside=data_sha256(w[mask]);inactive=data_sha256(w.index_select(0,rows)[:,n:]);wh=data_sha256(w)
  logits=(dr@before)*float(ro.apical_replay_gain);e=-torch.softmax(logits,dim=0);e[col]+=1.
  req(torch.equal(e,error),"exact actual apical source CE target and native sparse score")
  sh=ro.shield;k=float(sh.kappa_shield);lam=float(sh.lambda_cons);decay=float(sh.delta_decay);cap=float(sh.trace_cap)
  applied=(torch.outer(dr,error)*float(scale))*(1./(1.+k*slow)).unsqueeze(1)
  pred=before+applied;predslow=(slow*(1.-decay)+lam*(applied.abs().sum(1)/n)).clamp(0.,cap)
  original(w,d,error,scale,protect,row_gain)
  after=w.index_select(0,rows)[:,:n].clone();sa=ro.shield.u_slow.index_select(0,rows).clone()
  req(torch.equal(after,pred)and torch.equal(sa,predslow)and data_sha256(w[mask])==outside and data_sha256(w.index_select(0,rows)[:,n:])==inactive,"actual represented sparse apical weights and slow trace")
  max_step=float(abs(ro.apical_replay_gain)*scale*dr.square().sum()*error.abs().max())
  req(max_step<=.500001,"native same-cue trust maximum")
  emit(dict(stage="actual_apical_sparse_update",source=p.source,row=p.row,position=pos,target=target,target_col=col,tick=tick,rows=tensor(rows),drives=tensor(dr),error=tensor(error),active_tokens=list(ro.col_to_tok),scale=float(scale),replay_gain=float(ro.apical_replay_gain),kappa=k,lambda_cons=lam,decay=decay,trace_cap=cap,slow_before=tensor(slow),slow_after=tensor(sa),weights_before=[tensor(v)for v in before],weights_after=[tensor(v)for v in after],w_before=wh,w_after=data_sha256(w),outside_unchanged=True,inactive_unchanged=True,max_logit_step=max_step,execution_permitted=False))
  calls.append((target,len(rows)))
 return observe,calls
