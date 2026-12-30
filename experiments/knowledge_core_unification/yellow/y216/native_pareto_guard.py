"""Prospective training-only native guard. No inference path or default hook."""
import math
import numpy as np
import torch
import margin_guard as mg
from read_guard import Guard as ReadGuard,full_scores,sh,req
from projector_guard import sha
from fresh_source_alias_capture import tensor
from recovery import Chronology,floor_cap,margins
from prewrite import propose
from tracker import exact_norms,advance
FLOOR=.01
class Guard(ReadGuard):
 def __init__(self,mode,emit,writer,probes,phase):
  req(mode=="pareto_prewrite"and phase==2 and len(probes)==36,"prospective fixed recovered floor arm")
  super().__init__("stock",emit,writer,probes,phase)
  self.keys=sorted(self.probes);self.history=Chronology(self.keys);self.wn=None;self.expected_sha=None;self.expected_stamp=None
 def __call__(self,W,x,e,gain,**kw):
  c=self.scope.current if self.scope else None;loop=self.loop
  req(c is not None and self.scope.active and W is loop.w_projector and W.device.type=="cpu"and W.dtype==torch.float32 and kw.get("optimizer")=="sgd"and kw.get("weight_decay")==0.,"actual local native CPU SGD")
  sid=c["lesson_id"].split("-",2)[2];role=c["role"];target=c["target"]
  req(sid in self.probes and role in("ONSET","STOP") and (role=="STOP")== (target==50256) and math.isfinite(gain)and gain>0 and x.dtype==torch.float32 and x.shape==(516,)and bool(torch.isfinite(x).all())and float(x.norm())>1e-8 and bool(torch.isfinite(e).all())and float(e[loop.token_to_col[target]])>0 and int((e>0).sum())==1,"actual scored native position")
  pt=self.probes[sid]["target"];authority=self.prior.check(sid,pt)
  Q=np.stack([self.probes[k]["x"]for k in self.keys]);y=np.array([loop.token_to_col[self.probes[k]["target"]]for k in self.keys])
  before=full_scores(W,Q);m=margins(before,y);self.history.observe(self.keys,m);eligible=self.history.eligible(self.keys,m)
  wb=sha(W);req(wb==c["w_before"],"actual local before-W receipt")
  stamp=(id(W),W.data_ptr(),W._version)
  if self.wn is None:
   req(self.expected_sha is None and self.expected_stamp is None,"fresh exact norm tracker");self.wn=exact_norms(W.numpy());self.expected_sha=wb;self.expected_stamp=stamp
  req(self.expected_sha==wb and self.expected_stamp==stamp,"native norm envelope revision discontinuity")
  # STOP remains exactly original stock guard; audit observed source transition.
  if role=="STOP":
   original=self.original;writes=[]
   def capture(M,z,error,g,**kwargs):
    req(M is W and not writes and sha(M)==wb and z.dtype==torch.float32 and error.dtype==torch.float32,"single exact original STOP write")
    wnext=advance(self.wn,z.detach().numpy(),error.detach().numpy(),g)
    out0=original(M,z,error,g,**kwargs)
    writes.append((sha(z),sha(error),float(g),wnext,sha(M)));return out0
   self.original=capture
   try:out=super().__call__(W,x,e,gain,**kw)
   finally:self.original=original
   req(len(writes)==1 and writes[0][4]==sha(W),"observed exact original STOP write")
   zsha,esha,actual_gain,self.wn,self.expected_sha=writes[0];self.expected_stamp=(id(W),W.data_ptr(),W._version)
   af=full_scores(W,Q);a=margins(af,y);post=self.prior.check(sid,pt);req(authority==post,"actual unchanged source authority through original STOP")
   self.history.observe(self.keys,a)
   self.emit(dict(stage="recovery_observation",lesson_id=c["lesson_id"],role=role,source=sid,weight_before=wb,weight_after=sha(W),before_sha=sh(before),after_sha=sh(af),authority_checks=2,authority_records=post,ever_nonpositive=self.history.ever.tolist(),margins_before=m.tolist(),margins_after=a.tolist(),execution_permitted=False))
   self.emit(dict(stage="norm_tracker",lesson_id=c["lesson_id"],role=role,weight_before=wb,weight_after=self.expected_sha,feature_sha=zsha,error_sha=esha,gain=actual_gain,upper_sha=sh(self.wn),execution_permitted=False))
   return out
  req(target==pt,"actual native ONSET target")
  ed=e.detach().double().numpy();xd=x.detach().double().numpy();D=gain*np.outer(Q@xd,ed)
  proposed,decision=propose(before,Q,y,x.detach().numpy(),e.detach().numpy(),gain,eligible,self.wn,f=FLOOR)
  q=torch.from_numpy(proposed);alpha=decision["scalar_alpha"]
  floor=np.minimum(m,FLOOR);native=margins(before+D,y);pred=margins(before+gain*np.outer(Q@q.double().numpy(),ed),y)
  req(np.allclose(pred,np.asarray(decision["candidate_margin"]),rtol=0.,atol=1e-10),"represented prospective decision margins")
  req(float(q.double().norm())<=float(x.double().norm())+1e-7,"bounded original teacher norm")
  low=np.asarray(decision["candidate_lower"]);scalar_upper=np.asarray(decision["scalar_upper"])
  req(np.all(low[eligible]>=floor[eligible]-3e-5)and np.all(low[eligible]>0.) and (decision["mode"]=="scalar" or np.all(low>=scalar_upper-3e-5)),"represented pre-write certificate")
  before_write=self.prior.check(sid,pt);req(authority==before_write,"source changed before recovery cap")
  wnext=advance(self.wn,q.detach().numpy(),e.detach().numpy(),gain)
  out=self.original(W,q,e,gain,**kw);post=self.prior.check(sid,pt);req(before_write==post,"source changed during recovery cap")
  self.wn=wnext;self.expected_sha=sha(W);self.expected_stamp=(id(W),W.data_ptr(),W._version)
  af=full_scores(W,Q);a=margins(af,y);delta=float(np.max(np.abs(a-pred)))
  req(delta<3e-5 and np.all(a[eligible]>=floor[eligible]-3e-5)and np.all(a[eligible]>0.) and np.all(a>=low-1e-10) and (decision["mode"]=="scalar" or np.all(a>=scalar_upper-3e-5)),"actual recovered source positive floor and pre-write Pareto bound")
  rows=[dict(source=k,row=self.probes[k]["row"],feature_sha=self.probes[k]["feature_sha"],target=self.probes[k]["target"],eligible=bool(eligible[i]),ever_nonpositive=bool(self.history.ever[i]),before=float(m[i]),floor=float(floor[i]),native=float(native[i]),predicted=float(pred[i]),after=float(a[i]))for i,k in enumerate(self.keys)]
  self.history.observe(self.keys,a)
  self.emit(dict(stage="probe_authority",lesson_id=c["lesson_id"],source=sid,checks=3,records=post,execution_permitted=False))
  self.emit(dict(stage="pareto_prewrite_guard",lesson_id=c["lesson_id"],role=role,source=sid,alpha=alpha,floor=FLOOR,weight_before=wb,weight_after=sha(W),score_before_sha=sh(before),score_after_sha=sh(af),records=rows,rounding_delta=delta,decision=decision,execution_permitted=False))
  self.emit(dict(stage="margin_guard",mode="protect",role=role,lesson_id=c["lesson_id"],target=target,ticks=list(c["ticks"]),teacher_w_before=c["w_before"],feature=tensor(x),projected=tensor(q),native_error_sha=sha(e),gain=float(gain),records=[],math=dict(active=int(eligible.sum()),sweeps=0,fallback=False,ratio=float(q.double().norm()/x.double().norm())),native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
  self.emit(dict(stage="norm_tracker",lesson_id=c["lesson_id"],role=role,weight_before=wb,weight_after=self.expected_sha,feature_sha=sha(q),error_sha=sha(e),gain=float(gain),upper_sha=sh(self.wn),execution_permitted=False))
  # Preserve original measured teacher input, not scaled projection.
  self.bank[sid]=(x.detach().clone(),target);req(len(self.bank)<=mg.CAP,"bounded original STOP witness bank")
  return out
