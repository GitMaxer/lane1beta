"""Experimental, current-qualified source-only inverse read transport."""
import base64,hashlib
import numpy as np
import torch
from fresh_source_alias_capture import tensor
import role_native_pilot as orig
def req(v,m):
 if not v:raise RuntimeError(m)
def dec(d):
 b=base64.b64decode(d["b64"],validate=True);req(hashlib.sha256(b).hexdigest()==d["sha256"],"actual source feature")
 return np.frombuffer(b,dtype=np.float32).reshape(d["shape"]).astype(np.float64)
def calibrate(pre,post,W,emit):
 K=sorted(set(pre)&set(post));groups=[int(k.split("-")[1])for k in K];K=[k for k in K if groups.count(int(k.split("-")[1]))>=2];n=len(K);req(0<=n<=18,"explicit actual paired source count");
 if not n:return {}
 X=[];Y=[];targets=[];rows=[]
 for k in K:
  a,b=pre[k],post[k];req(a["authority"] and b["authority"]and a["row"]==b["row"]and a["target"]==b["target"] and a["positions"]["0"]["status"]==b["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION","current source row and trace")
  X.append(dec(a["positions"]["0"]["feature"]));Y.append(dec(b["positions"]["0"]["feature"]));targets.append(a["target"][0]);rows.append(a["row"])
 X=np.stack(X);Y=np.stack(Y);D=X-Y;y=np.array(targets);I=np.arange(len(K));alphas=np.array([0.,.25,.5,1.]);m=[]
 req(len(set(rows))==n and tuple(W.shape)==(516,50257),"complete unique actual source vocabulary")
 for a in alphas:
  Q=Y+a*D;S=np.empty((len(K),50257),np.float64)
  for lo in range(0,50257,4096):S[:,lo:lo+4096]=Q@W.detach()[:,lo:lo+4096].double().numpy()
  target=S[I,y].copy();S[I,y]=-np.inf;m.append(target-S.max(1))
 m=np.stack(m);ix=m.argmax(0);ix=np.where(m[ix,I]>m[0]+1e-4,ix,0);d=alphas[ix,None]*D;out={};groups=[int(k.split("-")[1])for k in K]
 for j,k in enumerate(K):
  g=[i for i,c in enumerate(groups)if c==groups[j]];wrong=g[(g.index(j)+1)%len(g)];v=D[wrong];norm=float(np.linalg.norm(d[j]));vn=float(np.linalg.norm(v));req(vn>0 or norm==0,"equal-norm wrong source")
  sham=v*(norm/vn)if vn else np.zeros_like(v)
  req(np.linalg.norm(d[j])<=np.linalg.norm(D[j])+1e-12 and abs(np.linalg.norm(sham)-norm)<1e-12,"bounded source correction")
  out[rows[j]]=dict(source=k,row=rows[j],alpha=float(alphas[ix[j]]),delta=torch.from_numpy(d[j].astype(np.float32)),wrong=torch.from_numpy(sham.astype(np.float32)),wrong_source=K[wrong],pre_feature_sha=pre[k]["positions"]["0"]["feature"]["sha256"],post_feature_sha=post[k]["positions"]["0"]["feature"]["sha256"],margins=m[:,j].tolist())
  emit(dict(stage="inverse_calibration",source=k,row=rows[j],target=int(y[j]),alpha=out[rows[j]]["alpha"],delta=tensor(out[rows[j]]["delta"]),wrong=tensor(out[rows[j]]["wrong"]),wrong_source=K[wrong],pre_feature_sha=out[rows[j]]["pre_feature_sha"],post_feature_sha=out[rows[j]]["post_feature_sha"],margins=m[:,j].tolist(),execution_permitted=False))
 return out

MODES=("source_calibrated","opposite","wrong_source","stock_repeat")
def compare(core,writer,ctrl,nr,held,ids,Flat,observe,GenerationCase,score_raw,emit,limit,stock,bank):
 loop=core.spiking_language_loop;old_read=loop.decoder_input;old_component=core._language_token_components
 owner=nr.digest(core);clock=core.chemistry.tick;W=nr.data_sha256(loop.w_projector);sidecar=writer._digest_rows()
 result={};pos=[None];seen={}
 for mode in MODES:
  seen.clear();pos[0]=None
  def component(q,prefix,p,*args,**kw):
   pos[0]=int(p)
   return old_component(q,prefix,p,*args,**kw)
  def read(vector):
   z=old_read(vector)
   if mode=="stock_repeat" or pos[0]!=0 or z.ndim!=1 or tuple(z.shape)!=(516,)or not loop.last_spike_nonzero or not bool(torch.isfinite(z).all())or float(z.norm())<=0.:return z
   if ctrl.event is None or ctrl.lease is None or ctrl.selected is None or not ctrl.selected.authority or ctrl.fact_permit is None:return z
   row=ctrl.selected.receipt.row;sid=ctrl.event.source_id;b=bank.get(row)
   if b is None:return z
   source=b["source"]
   if not (writer.row_current(row)and writer.leaf_current(source)and writer.leaf_current(sid)and writer.leaves[source][0].key==writer.leaves[sid][0].key and writer.current_fact(sid,ctrl.fact_permit)):return z
   delta=b["wrong"]if mode=="wrong_source"else b["delta"]*(-1. if mode=="opposite"else 1.)
   out=z+delta.to(z);req(torch.isfinite(out).all(),"actual finite corrected native read")
   key=(sid,row,nr.data_sha256(z),int(core.chemistry.tick))
   if key not in seen:
    seen[key]=nr.data_sha256(out)
    emit(dict(stage="inverse_actual_read",mode=mode,source=sid,calibration_source=source,row=row,position=pos[0],tick=core.chemistry.tick,base=tensor(z),delta=tensor(delta),actual=tensor(out),alpha=b["alpha"],current_fact=True,eventful=True,execution_permitted=False))
   else:req(seen[key]==nr.data_sha256(out),"bitwise repeat of actual native corrected read")
   return out
  with orig.ar.hook(core,"_language_token_components",component),orig.ar.hook(loop,"decoder_input",read):
   result[mode]=orig.panel(core,Flat,held,ids,nr,observe,GenerationCase,score_raw,mode,"fact",ctrl,emit,limit,max_tokens=2)
  req(nr.digest(core)==owner and core.chemistry.tick==clock and nr.data_sha256(loop.w_projector)==W and writer._digest_rows()==sidecar and ctrl.lease is None,"exact restored native owner after inverse read mode")
 fields=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
 req(all(all(stock[k][f]==result["stock_repeat"][k][f]for f in fields)for k in stock),"exact stock repeat")
 result["stock"]=stock
 summary={}
 for mode,r in result.items():
  summary[mode]=dict(exact=sum(bool(d["exact"])for d in r.values()),first=sum(bool(d["ranks"]and d["ranks"][0]["eventful"]and d["ranks"][0]["winner"]==d["ranks"][0]["target"])for d in r.values()),EOS=sum(bool(d["actual"]["learned_eos"])for d in r.values()),eval_ticks=sum(d["actual"]["physical_ticks"]for d in r.values()))
 emit(dict(stage="inverse_native_result",modes=summary,owner=owner,clock=clock,stock_repeat_exact=True,execution_permitted=False))
 return summary
