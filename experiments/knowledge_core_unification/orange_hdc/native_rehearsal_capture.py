"""Opt-in observer of actual local rounded native sparse credit; no new writer."""
from contextlib import contextmanager
from unittest.mock import patch
import math,base64,zlib,hashlib
import numpy as np
import torch
from ziwago.cortex import spiking_language as sl
from ziwago.organism.trainer_handoff import data_sha256
from local_margin_credit import CreditPolicy
from native_flat_scope import require,t_sha
from sparse_rehearsal import Candidate,choose,margins

class CaptureCredit(CreditPolicy):
 def __init__(self):super().__init__('waterfill',cap=256);self.capture_on=False;self.captured=[]
 @contextmanager
 def scope(self,loop,eos_id):
  mark=len(self.receipts);start=len(self.captured)
  with super().scope(loop,eos_id):
   if not self.capture_on:yield;return
   original=sl._update_projector
   @torch.no_grad()
   def observe(weights,features,error,gain,**kw):
    require(weights is loop.w_projector and weights.dtype==torch.float32 and len(loop.token_ids)==50257,'actual full-vocab local writer');before=weights.detach().clone();before_sha=t_sha(before);x=features.detach().cpu().contiguous().clone();result=original(weights,features,error,gain,**kw);changed=torch.where((weights!=before).any(dim=0))[0];delta=weights[:,changed].double()-before[:,changed].double();require(torch.isfinite(delta).all().item()and len(changed)<=4096 and sum(z['delta'].nbytes for z in self.captured)+delta.numel()*delta.element_size()<=64*1024**2,'bounded finite actual sparse rounded credit delta');self.captured.append(dict(columns=changed.detach().cpu().numpy().copy(),delta=delta.detach().cpu().numpy().copy(),feature=x,feature_sha=t_sha(x),before_W=before_sha,after_W=t_sha(weights),gain=float(gain)));return result
   try:
    with patch.object(sl,'_update_projector',observe):yield
    receipts=[r for r in self.receipts[mark:]if r.get('local')is not None];capt=self.captured[start:];require(len(receipts)==len(capt),'exact actual local scored observer count')
    for r,c in zip(receipts,capt,strict=True):
     p=r['local'];require(r['loss_status']=='scored'and r['native_updated']and c['feature_sha']==p['feature_sha']and c['gain']==p['gain']and len(c['columns'])==p['changed_columns']and abs(float(np.linalg.norm(c['delta']))-p['applied_norm'])<=2e-6,'exact actual rounded delta binding');c.update(target_col=int(p['target_col']),target=int(p['target']),applied_norm=float(p['applied_norm']),local_receipt_sha=data_sha256(p))
   except BaseException:del self.captured[start:];raise

def current_source(bridge,sid):
 q=bridge.declared[sid];cue,ctx=bridge.query[sid];require(q.split=='train'and cue.source_id==ctx.source_id==sid,'actual train source only');status,p=bridge.fact_registry.qualify(bridge.query_registry,cue,ctx,q.operation);require(status=='QUALIFIED'and p is not None,'independent current fact source');
 try:
  require(bridge.fact_registry.current(p,bridge.query_registry,cue,ctx,q.operation),'current fact permit');return data_sha256(dict(sid=sid,raw_sha=cue.raw_sha,revision=cue.revision,slot=p.slot,evidence=p.evidence_digest,epochs=[p.fact_epoch,p.fact_source_epoch,p.query_source_epoch]))
 finally:bridge.fact_registry.release(p)

def encode_array(x,dtype):
 a=np.ascontiguousarray(x,dtype=dtype);raw=a.tobytes();require(len(raw)<=64*1024**2,'bounded numeric evidence');return dict(dtype=a.dtype.str,shape=list(a.shape),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),zlib_b64=base64.b64encode(zlib.compress(raw,3)).decode('ascii'))

def decode_array(x,dtype):
 require(type(x)is dict and set(x)=={'dtype','shape','bytes','sha256','zlib_b64'} and x['dtype']==np.dtype(dtype).str and type(x['shape'])is list and 1<=len(x['shape'])<=2 and all(type(n)is int and 0<=n<=65536 for n in x['shape'])and type(x['bytes'])is int and 0<=x['bytes']<=64*1024**2,'bounded numeric evidence schema');n=math.prod(x['shape'])*np.dtype(dtype).itemsize;require(n==x['bytes']and type(x['zlib_b64'])is str and len(x['zlib_b64'])<=90*1024**2,'bounded encoded evidence');compressed=base64.b64decode(x['zlib_b64'],validate=True);z=zlib.decompressobj();raw=z.decompress(compressed,n+1);require(len(raw)==n and z.eof and not z.unused_data and not z.unconsumed_tail and hashlib.sha256(raw).hexdigest()==x['sha256'],'exact bounded numeric bytes');return np.frombuffer(raw,dtype=dtype).copy().reshape(x['shape'])

def freeze(weights,records,source_pins,contexts,seed):
 require(torch.is_tensor(weights)and weights.ndim==2 and weights.shape[1]==50257 and weights.dtype==torch.float32,'fixed actual W');sources=tuple(records);require(len(sources)==8 and set(sources)==set(source_pins)==set(contexts)and all(1<=len(records[s])<=2 and records[s][0]['target_col']!=50256 and (len(records[s])==1 or records[s][1]['target_col']==50256)for s in sources),'complete actual ONSET inventory; STOP optional');xs=[];ys=[];spans={};probe_records=[]
 for sid in sources:
  begin=len(xs)
  for p in records[sid]:
   x=p['feature'];require(t_sha(x)==p['feature_sha']and x.ndim==1 and x.numel()==weights.shape[0],'exact actual previous feature pin');xs.append(x.double().numpy());ys.append(p['target_col']);probe_records.append(dict(sid=sid,target_col=p['target_col'],feature_sha=p['feature_sha'],feature=encode_array(x.numpy(),'<f4')))
  spans[sid]=slice(begin,len(xs))
 eligible=[s for s in sources if len(records[s])==2];require(all(sum(contexts[s]==ctx for s in eligible)>=2 for ctx in (0,1)),'balanced eligible actual ONSET+STOP source quota')
 X=np.stack(xs);y=np.asarray(ys,dtype=np.int64);S=np.empty((len(X),weights.shape[1]),dtype=np.float64)
 for lo in range(0,weights.shape[1],4096):S[:,lo:lo+4096]=X@weights.detach().cpu()[:,lo:lo+4096].double().contiguous().numpy()
 candidates=[];meta=[]
 for sid in eligible:
  parts=records[sid];cols=np.unique(np.concatenate([p['columns']for p in parts]));d=np.zeros((X.shape[1],len(cols)),dtype=np.float64)
  for p in parts:d[:,np.searchsorted(cols,p['columns'])]+=p['delta']
  score_delta=X@d;candidates.append(Candidate(sid,contexts[sid],source_pins[sid],cols,score_delta));meta.append(dict(sid=sid,columns=cols.tolist(),delta_sha=data_sha256(torch.from_numpy(d)),positions=[dict(columns=p['columns'].tolist(),delta_sha=data_sha256(torch.from_numpy(p['delta'])),delta=encode_array(p['delta'],'<f8'),feature_sha=p['feature_sha'],target_col=p['target_col'],before_W=p['before_W'],after_W=p['after_W'],receipt_sha=p['local_receipt_sha'],applied_norm=p['applied_norm'])for p in parts]))
 a=choose(S,y,candidates,source_pins);oracle=choose(S,y,candidates,source_pins,mode='dense');require(a==oracle,'exact full-vocab frozen dense/sparse utility');short=choose(S,y,candidates,source_pins,mode='shortlist',shortlist=np.unique(y));m=margins(S,y);risk=[];random=[];rr=np.random.default_rng(seed+170)
 for ctx in (0,1):
  pool=[s for s in eligible if contexts[s]==ctx];risk.append(sorted(pool,key=lambda s:(float(m[spans[s]].min()),s))[:2]);random.append(list(rr.choice(pool,2,replace=False)))
 combine=lambda x:[str(s)for z in zip(*x,strict=True)for s in z]
 return dict(full=a,shortlist=short,risk=combine(risk),random=combine(random),source_pins=source_pins,source_order=sources,contexts=contexts,eligible_sources=eligible,probe_records=probe_records,frozen_scores=encode_array(S,'<f8'),missing_STOP=[s for s in sources if s not in eligible],probe_positions={s:[p['target_col']for p in records[s]]for s in sources},source_deltas=meta,score_sha=data_sha256(torch.from_numpy(S)),W_sha=t_sha(weights),model='frozen fp64 previous actual feature + rounded W delta; not future physical state',execution_permitted=False)
