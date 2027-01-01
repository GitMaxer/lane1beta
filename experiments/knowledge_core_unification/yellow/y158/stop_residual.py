"""Experimental native quarter baseline plus protected orthogonal STOP residual."""
import math,base64,hashlib
import numpy as np
import torch
import margin_guard as mg
from read_guard import Guard as ReadGuard,full_scores,sh,req
from projector_guard import sha
from fresh_source_alias_capture import tensor
from slab import margins
from residual import candidate
DOSE=.25
def unpack(r):
 b=base64.b64decode(r["b64"],validate=True);req(hashlib.sha256(b).hexdigest()==r["sha256"],"actual typed source")
 return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).astype(np.float64)
class Guard(ReadGuard):
 def __init__(self,mode,emit,writer,probes,phase,paired):
  req(mode=="stop_residual"and phase==2 and set(probes)==set(paired) and len(probes)==36,"fixed prospective dose")
  super().__init__("stock",emit,writer,probes,phase);self.paired=paired
  self.stop_probes={}
  for k,r in paired.items():
   v=r["positions"]["1"]
   req(r["phase"]=="pre"and r["source"]==k and r["row"]==probes[k]["row"]and r["target"][0]==probes[k]["target"] and r["authority"],"actual paired original source binding")
   if v["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION":
    req(v["target"]==50256 and v["prefix"]==r["target"][:1] and r["decision_ids"][:1]==v["prefix"],"actual observed previous content")
    z=unpack(v["feature"]);z.setflags(write=False);self.stop_probes[k]=(z,v["feature"]["sha256"])
   else:req(v["status"]=="UNAVAILABLE_ACTUAL_SOURCE_POSITION"and v["feature"]is None,"no synthetic STOP")
 def __call__(self,W,x,e,gain,**kw):
  c=self.scope.current if self.scope else None;loop=self.loop
  req(c is not None and self.scope.active and W is loop.w_projector and kw.get("optimizer")=="sgd"and kw.get("weight_decay")==0.,"actual local native SGD")
  if c["role"]!="STOP":return super().__call__(W,x,e,gain,**kw)
  sid=c["lesson_id"].split("-",2)[2];eos=loop.token_to_col[50256];req(sid in self.probes and c["target"]==50256 and math.isfinite(gain)and gain>0 and x.dtype==torch.float32 and x.shape==(516,)and bool(torch.isfinite(x).all())and float(x.norm())>1e-8 and bool(torch.isfinite(e).all())and float(e[eos])>0 and int((e>0).sum())==1,"actual original STOP")
  pt=self.probes[sid]["target"];authority=self.prior.check(sid,pt)
  prev=list(self.bank.items());original=x;meta=dict(active=0,sweeps=0,fallback=False,ratio=1.)
  if prev:
   X=torch.stack([r[0]for k,r in prev]).double();cols=[loop.token_to_col[r[1]]for k,r in prev]
   def old_margin():return (X*(W[:,cols].double()-W[:,eos:eos+1].double()).T).sum(1)
   old=old_margin();floor=old.clamp(min=0.,max=mg.FLOOR);eligible=old>0.
   A=gain*(e[cols].double()-e[eos].double())[:,None]*X
   original,meta=mg.project(x,A[eligible],(floor-old)[eligible])
  qbase=original*DOSE;req(torch.equal(qbase,original*.25),"exact native quarter baseline")
  keys=sorted(self.probes);stopkeys=sorted(self.stop_probes)
  rows=[("ONSET",k,self.probes[k]["x"],loop.token_to_col[self.probes[k]["target"]],self.probes[k]["feature_sha"])for k in keys]+[("STOP",k,self.stop_probes[k][0],eos,self.stop_probes[k][1])for k in stopkeys]
  Q=np.stack([r[2]for r in rows]);y=np.array([r[3]for r in rows]);S=full_scores(W,Q);ed=e.detach().double().numpy()
  m=margins(S,y);f=np.clip(m,0.,.05);positive=m>0
  own=next((i for i,(role,k,_,_,_)in enumerate(rows)if role=="STOP"and k==sid),None)
  teacher=X.numpy() if prev else np.empty((0,516))
  fit=candidate(S,Q,y,original.double().numpy(),x.double().numpy(),teacher,ed,gain,own=own)
  q=torch.from_numpy(fit.pop("q").astype(np.float32));req(float(q.double().norm())<=float(original.double().norm())+2e-6,"bounded native residual direction")
  native=margins(S+gain*np.outer(Q@original.double().numpy(),ed),y);base=margins(S+gain*np.outer(Q@qbase.double().numpy(),ed),y);pred=margins(S+gain*np.outer(Q@q.double().numpy(),ed),y)
  positive_stop=(np.arange(len(base))>=36)&(base>0)
  req(np.max(np.abs(pred[:36]-base[:36]))<2e-6 and np.all(pred[positive_stop]>=np.minimum(.05,base[positive_stop])-2e-6)and (own is None or pred[own]>=base[own]-2e-6),"represented residual preserves native quarter content and terminal floor")
  wb=sha(W);again=self.prior.check(sid,pt);req(authority==again,"current original source before actual quarter STOP")
  out=self.original(W,q,e,gain,**kw);post=self.prior.check(sid,pt);req(again==post,"current original source after actual quarter STOP")
  a=full_scores(W,Q);ma=margins(a,y);delta=float(np.max(np.abs(ma-pred)));req(delta<3e-5,"actual represented fixed quarter margin")
  req(np.max(np.abs(ma[:36]-base[:36]))<3e-5 and np.all(ma[positive_stop]>=np.minimum(.05,base[positive_stop])-3e-5)and (own is None or ma[own]>=base[own]-3e-5),"actual FP32 residual write preserves quarter content and terminal floor")
  history=[]
  if prev:
   oa=old_margin();op=old+A@q.double();on=old+A@x.double()
   req(float((oa-op).abs().max())<3e-5 and (not bool(eligible.any())or float((floor[eligible]-oa[eligible]).max())<=3e-5),"original teacher floor after quarter dose")
   history=[dict(source=k,target=r[1],feature_sha=sha(r[0]),eligible=bool(eligible[i]),before=float(old[i]),floor=float(floor[i]),native=float(on[i]),predicted=float(op[i]),after=float(oa[i]))for i,(k,r)in enumerate(prev)]
  self.emit(dict(stage="terminal_dose",lesson_id=c["lesson_id"],source=sid,mode="quarter_orthogonal_residual",dose=DOSE,residual=fit,original_direction=tensor(original),source_authority=post,checks=3,weight_before=wb,weight_after=sha(W),score_before_sha=sh(S),score_after_sha=sh(a),rows=[dict(role=role,source=k,target=int(loop.token_ids[col]),feature_sha=h,before=float(m[i]),floor=float(f[i]),original=float(native[i]),quarter=float(base[i]),predicted=float(pred[i]),after=float(ma[i]),eligible=bool(positive[i]))for i,(role,k,_,col,h)in enumerate(rows)],rounding_delta=delta,execution_permitted=False))
  self.emit(dict(stage="margin_guard",mode="protect",role="STOP",lesson_id=c["lesson_id"],target=50256,ticks=list(c["ticks"]),teacher_w_before=c["w_before"],feature=tensor(x),projected=tensor(q),native_error_sha=sha(e),gain=float(gain),records=history,math=dict(active=meta["active"],sweeps=meta["sweeps"],fallback=meta["fallback"],ratio=float(q.double().norm()/x.double().norm())),native_update_norm=out[0],native_applied_norm=out[1],execution_permitted=False))
  self.emit(dict(stage="projector_chain",lesson_id=c["lesson_id"],role="STOP",before=wb,after=sha(W),execution_permitted=False))
  return out
