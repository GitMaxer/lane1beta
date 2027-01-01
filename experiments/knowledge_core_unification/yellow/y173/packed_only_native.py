"""Experimental native packed read comparison. No source authorization grant."""
import base64,hashlib,math,gc,weakref
import numpy as np
import torch
from fresh_source_alias_capture import tensor
import role_native_pilot as orig
from experiments.knowledge_core_unification.yellow.y159.packed_bank import Binding,pack,upper_norm
from experiments.knowledge_core_unification.yellow.y167.packed_only import Bank,build_record
from experiments.knowledge_core_unification.yellow.y172.tight import bounds
from inverse_read import dec
CODECS=("int4","int8","fp16","fp32")
def req(v,m):
 if not v:raise RuntimeError(m)
def epochs(w):
 return (w.registry.epoch,w.leaf_registry.epoch,w.fact_registry.epoch,w.fact_registry.sources.epoch)
def seal(w,s,row,feature):
 req(w.row_current(row)and w.leaf_current(s)and w.rows[row].receipt.source_id==s,"current original source cache identity")
 status,p=w.qualify_fact(s);req(status=="QUALIFIED" and p is not None,"current source fact required")
 try:
  req(w.current_fact(s,p),"current source fact")
  return Binding(row,s,feature,p.evidence_digest)
 finally:w.fact_registry.release(p)
def norms(W):
 n=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],4096):n[lo:lo+4096]=upper_norm(W.detach().numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 return n
def certificate(base,decoded,error,W,wn):
 # Assumes full IEEE FP32 CPU dot, not TF32/GPU.
 z=base+decoded.to(base);req(z.dtype==torch.float32 and bool(torch.isfinite(z).all()),"finite native corrected read")
 logits=(z@W).detach();w=int(logits.argmax());scores=logits.detach().double().numpy();top=float(scores[w]);scores[w]=-np.inf;margin=top-float(scores.max())
 b0=upper_norm(base.detach().double().numpy());dq=upper_norm(decoded.detach().double().numpy())
 eps=np.finfo(np.float32).eps;gamma=len(base)*eps/(1.-len(base)*eps)
 radius=float((error+eps*(2*b0+2*dq+error))*(1.+2048*np.finfo(np.float64).eps))
 nz=upper_norm(z.detach().double().numpy());bound=float((radius+gamma*(2*nz+radius))*(wn[w]+wn.max())+1e-8)
 return z,dict(certified=margin>bound,margin=margin,bound=bound,quantized_winner=w)
def construct(core,writer,nr,source_bank,post,emit):
 loop=core.spiking_language_loop;W=loop.w_projector;wn=norms(W);wsha=nr.data_sha256(W);ep=epochs(writer);entries=[];binding={};zero=set()
 for row,b in sorted(source_bank.items()):
  sid=b["source"];feature=b["post_feature_sha"];p=post[sid]["positions"]["0"]
  req(p["feature"]["sha256"]==feature,"actual current source read codec calibration")
  v=torch.from_numpy(dec(p["feature"]).astype(np.float32));original=b["delta"];bd=seal(writer,sid,row,feature);binding[row]=bd
  if int(torch.count_nonzero(original))==0:
   record=build_record(bd,original.numpy(),"fp32");entries.append(record);zero.add(row);size=len(record.zero_mask)if record.zero_mask is not None else 0
   emit(dict(stage="packed_calibration",row=row,source=sid,mode="signed_zero",payload_bytes=size,error_bound=0.,source_certified=True,original_sha=record.original_sha,exact=True,mask_sha=hashlib.sha256(record.zero_mask or b"").hexdigest(),execution_permitted=False));continue
  rows=[]
  for mode in CODECS:
   e=pack(bd,original.numpy(),mode);z=torch.from_numpy(e.decode().copy());_,c=certificate(v,z,e.error_bound,W,wn);rows.append((e,c))
  e,c=next(((e,c)for e,c in rows if c["certified"]),rows[-1]);record=build_record(bd,original.numpy(),e.mode);entries.append(record);req(record.packed==e,"same source-only global codec")
  emit(dict(stage="packed_calibration",row=row,source=sid,mode=e.mode,payload_bytes=e.body_bytes(),payload_sha=hashlib.sha256(e.payload).hexdigest(),error_bound=e.error_bound,source_certified=c["certified"],exact_fallback=record.exact,original_sha=record.original_sha,exact=record.exact,all_source_modes={a.mode:b for a,b in rows},execution_permitted=False))
 return Bank(core,wsha,ep,entries),binding,zero,wn,wsha,ep
def compare(core,writer,ctrl,nr,held,future,ids,Flat,observe,GenerationCase,score_raw,emit,limit,stock,source_bank,post):
 loop=core.spiking_language_loop;W=loop.w_projector;old=loop.decoder_input;component0=core._language_token_components
 bank,binding,zero,wn,wsha,ep=construct(core,writer,nr,source_bank,post,emit)
 owner=nr.digest(core);clock=core.chemistry.tick;sidecar=writer._digest_rows();results={};pos=[None];refs=[weakref.ref(b["delta"])for b in source_bank.values()]
 for mode in ("source_calibrated","packed","stock_repeat","future_stock","future_packed"):
  seen={};pos[0]=None;future_mode=mode.startswith("future")
  def component(q,prefix,p,*args,**kw):
   pos[0]=int(p);return component0(q,prefix,p,*args,**kw)
  def read(v):
   base=old(v)
   if mode in ("stock_repeat","future_stock") or pos[0]!=0 or tuple(base.shape)!=(516,)or not loop.last_spike_nonzero or float(base.norm())<=0.:return base
   if ctrl.event is None or ctrl.lease is None or ctrl.selected is None or not ctrl.selected.authority or ctrl.fact_permit is None:return base
   row=ctrl.selected.receipt.row;sid=ctrl.event.source_id;b=source_bank.get(row)
   if b is None:return base
   src=b["source"]
   if not (writer.row_current(row)and writer.leaf_current(src)and writer.leaf_current(sid)and writer.leaves[src][0].key==writer.leaves[sid][0].key and writer.current_fact(sid,ctrl.fact_permit)):return base
   req(not future_mode,"unsupported future query acquired source correction authority")
   key=(sid,row,nr.data_sha256(base),int(core.chemistry.tick))
   if key in seen:return seen[key].clone()
   if mode=="source_calibrated":
    out=base+b["delta"].to(base);cert=None;codec="fp32_original";allowed=True
   else:
    req("delta"not in b,"packed-only original raw delta retained")
    live=seal(writer,src,row,b["post_feature_sha"]);got=bank.lookup(core,wsha,epochs(writer),live)
    req(got is not None,"actual current packed cache binding expired")
    d,error,exact=got;decode=torch.from_numpy(d.copy());q=base+decode.to(base);s=(q@W).detach().numpy()
    info=bounds(base.detach().numpy(),decode.numpy(),error,q.detach().numpy(),s,W.detach().numpy(),wn);info.pop("bound")
    cert=info;allowed=cert["tight_cert"] or exact;out=q if allowed else base
    codec="signed_zero"if row in zero else "exact_packed"if exact else "certified_packed"if allowed else "uncertified_disabled"
   seen[key]=out.detach().clone()
   emit(dict(stage="packed_actual_read",mode=mode,source=sid,calibration_source=src,row=row,position=0,eventful=True,current_fact=True,tick=core.chemistry.tick,codec_status=codec,correction_allowed=allowed,certificate=cert,base=tensor(base),actual=tensor(out),execution_permitted=False))
   return out
  with orig.ar.hook(core,"_language_token_components",component),orig.ar.hook(loop,"decoder_input",read):
   p=orig.panel(core,Flat,future if future_mode else held,ids,nr,observe,GenerationCase,score_raw,mode,"fact",ctrl,emit,limit,max_tokens=2)
  req(nr.digest(core)==owner and core.chemistry.tick==clock and nr.data_sha256(loop.w_projector)==wsha and writer._digest_rows()==sidecar and ctrl.lease is None,"exact restored actual read-only owner")
  if future_mode:req(not any(e["stage"]=="relation_selected"and e["authority"]for d in p.values()for e in d["scoped"]),"future query acquired current learned row authority")
  results[mode]=p
  if mode=="source_calibrated":
   for b in source_bank.values():del b["delta"]
   gc.collect();remaining=sum(r()is not None for r in refs)
   req(remaining==0 and all("delta"not in b for b in source_bank.values()),"original correction vectors still live")
   emit(dict(stage="packed_only_release",original_rows=len(refs),live_original_vectors=remaining,payload_bytes=bank.payload_bytes,execution_permitted=False))
 F=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
 req(all(all(stock[k][f]==results["stock_repeat"][k][f]for f in F)for k in stock),"exact stock repeat")
 req(set(results["future_stock"])==set(results["future_packed"])and all(all(results["future_stock"][k][f]==results["future_packed"][k][f]for f in F)for k in results["future_stock"]),"unsupported actual future baseline unchanged")
 results["stock"]=stock
 summary={}
 for mode,p in results.items():
  summary[mode]=dict(n=len(p),exact=sum(bool(d["exact"])for d in p.values()),first=sum(bool(d["ranks"]and d["ranks"][0]["eventful"]and d["ranks"][0]["winner"]==d["ranks"][0]["target"])for d in p.values()),EOS=sum(bool(d["actual"]["learned_eos"])for d in p.values()),eval_ticks=sum(d["actual"]["physical_ticks"]for d in p.values()))
 emit(dict(stage="packed_native_result",modes=summary,payload_bytes=bank.payload_bytes,nonzero_rows=len(binding)-len(zero),original_vectors_released=True,exact_future_control=True,owner=owner,clock=clock,execution_permitted=False));bank.close()
 return summary
