"""Prospective training-only native guard. No inference path or default hook."""
import math
import numpy as np
import torch
import margin_guard as mg
from read_guard import Guard as ReadGuard,full_scores,sh,req
from projector_guard import sha
from fresh_source_alias_capture import tensor
from recovery import Chronology,floor_cap,margins
FLOOR=.01
class Guard(ReadGuard):
 def __init__(self,mode,emit,writer,probes,phase):
  req(mode=="recovered_floor"and phase==2 and len(probes)==36,"prospective fixed recovered floor arm")
  super().__init__("stock",emit,writer,probes,phase)
  self.keys=sorted(self.probes);self.history=Chronology(self.keys)
 def __call__(self,W,x,e,gain,**kw):
  c=self.scope.current if self.scope else None;loop=self.loop
  req(c is not None and self.scope.active and W is loop.w_projector and W.device.type=="cpu"and W.dtype==torch.float32 and kw.get("optimizer")=="sgd"and kw.get("weight_decay")==0.,"actual local native CPU SGD")
  sid=c["lesson_id"].split("-",2)[2];role=c["role"];target=c["target"]
  req(sid in self.probes and role in("ONSET","STOP") and (role=="STOP")== (target==50256) and math.isfinite(gain)and gain>0 and x.dtype==torch.float32 and x.shape==(516,)and bool(torch.isfinite(x).all())and float(x.norm())>1e-8 and bool(torch.isfinite(e).all())and float(e[loop.token_to_col[target]])>0 and int((e>0).sum())==1,"actual scored native position")
  pt=self.probes[sid]["target"];authority=self.prior.check(sid,pt)
  Q=np.stack([self.probes[k]["x"]for k in self.keys]);y=np.array([loop.token_to_col[self.probes[k]["target"]]for k in self.keys])
  before=full_scores(W,Q);m=margins(before,y);self.history.observe(self.keys,m);eligible=self.history.eligible(self.keys,m)
  wb=sha(W);req(wb==c["w_before"],"actual local before-W receipt")
  # STOP remains exactly original stock guard; audit observed source transition.
  if role=="STOP":
   out=super().__call__(W,x,e,gain,**kw);af=full_scores(W,Q);a=margins(af,y);post=self.prior.check(sid,pt);req(authority==post,"actual unchanged source authority through original STOP")
   self.history.observe(self.keys,a)
   self.emit(dict(stage="recovery_observation",lesson_id=c["lesson_id"],role=role,source=sid,weight_before=wb,weight_after=sha(W),before_sha=sh(before),after_sha=sh(af),authority_checks=2,authority_records=post,ever_nonpositive=self.history.ever.tolist(),margins_before=m.tolist(),margins_after=a.tolist(),execution_permitted=False))
   return out
  req(target==pt,"actual native ONSET target")
  ed=e.detach().double().numpy();xd=x.detach().double().numpy();D=gain*np.outer(Q@xd,ed)
  alpha=floor_cap(before,D,y,eligible,FLOOR);q=(x*alpha).to(torch.float32)
  floor=np.minimum(m,FLOOR);native=margins(before+D,y);pred=margins(before+gain*np.outer(Q@q.double().numpy(),ed),y)
  req(np.all(pred[eligible]>=floor[eligible]-3e-7)and np.all(pred[eligible]>0.),"represented recovered floor before actual write")
  before_write=self.prior.check(sid,pt);req(authority==before_write,"source changed before recovery cap")
  out=self.original(W,q,e,gain,**kw);post=self.prior.check(sid,pt);req(before_write==post,"source changed during recovery cap")
  af=full_scores(W,Q);a=margins(af,y);delta=float(np.max(np.abs(a-pred)))
  req(delta<3e-5 and np.all(a[eligible]>=floor[eligible]-3e-5)and np.all(a[eligible]>0.),"actual recovered source positive floor")
  rows=[dict(source=k,row=self.probes[k]["row"],feature_sha=self.probes[k]["feature_sha"],target=self.probes[k]["target"],eligible=bool(eligible[i]),ever_nonpositive=bool(self.history.ever[i]),before=float(m[i]),floor=float(floor[i]),native=float(native[i]),predicted=float(pred[i]),after=float(a[i]))for i,k in enumerate(self.keys)]
  self.history.observe(self.keys,a)
  self.emit(dict(stage="probe_authority",lesson_id=c["lesson_id"],source=sid,checks=3,records=post,execution_permitted=False))
  self.emit(dict(stage="recovered_floor_guard",lesson_id=c["lesson_id"],role=role,source=sid,alpha=alpha,floor=FLOOR,weight_before=wb,weight_after=sha(W),score_before_sha=sh(before),score_after_sha=sh(af),records=rows,rounding_delta=delta,execution_permitted=False))
  self.emit(dict(stage="margin_guard",mode="protect",role=role,lesson_id=c["lesson_id"],target=target,ticks=list(c["ticks"]),teacher_w_before=c["w_before"],feature=tensor(x),projected=tensor(q),native_error_sha=sha(e),gain=float(gain),records=[],math=dict(active=int(eligible.sum()),sweeps=0,fallback=False,ratio=float(q.double().norm()/x.double().norm())),native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
  # Preserve original measured teacher input, not scaled projection.
  self.bank[sid]=(x.detach().clone(),target);req(len(self.bank)<=mg.CAP,"bounded original STOP witness bank")
  return out
