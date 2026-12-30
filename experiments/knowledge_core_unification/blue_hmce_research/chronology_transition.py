"""Detached native-pole transition candidate, accepts only independently qualified observation pairs.
No native owner, token/role/response field. Stage-A actual physical receipts required in real use.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib,math
import numpy as np
import torch
from source_protocol_common import canonical,sha,require
from chronology_native_bridge import tensor
D=64;K=4;RANK=2;DOSE=.01;ANGLE=.10

def unit(a):
 a=np.asarray(a,dtype=np.float64);n=np.linalg.norm(a);require(a.shape==(D,)and np.isfinite(a).all()and n>1e-12,'finite native 64D nonzero');return a/n

def fsha(a):return sha(np.ascontiguousarray(a).tobytes())
@dataclass(frozen=True)
class Observation:
 source_id:str;source_sha:str;group:int;split:str;context:str;order:tuple;row_ids:tuple;first:np.ndarray;second:np.ndarray;receipt_sha:str;physical_receipt_sha:str
 def __post_init__(self):
  require(self.split in ('fit','cal','heldout')and self.context in ('Dawn','Night')and len(self.order)==2 and len(set(self.order))==2 and len(self.row_ids)==2 and self.row_ids[0]!=self.row_ids[1],'distinct witnessed source chronology');require(all(isinstance(x,str)and len(x)==64 and all(c in '0123456789abcdef'for c in x)for x in (self.source_sha,self.receipt_sha,self.physical_receipt_sha)),'exact raw/observation/physical receipts');unit(self.first);unit(self.second);require(not np.array_equal(self.first,self.second),'distinct actual poles')

class PoleBridge:
 def __init__(self,mode,seed=3607):
  require(mode in ('fixed','adaptive','dense','frozen','deranged'),'mode');self.mode=mode;g=np.random.default_rng(seed);self.support=np.stack([g.choice(D,K,replace=False)for _ in range(D)]);self.v=np.zeros((D,K));self.left=np.zeros((D,RANK));self.right=g.normal(size=(RANK,D))*.1;self.corr=np.zeros((D,D))
 def matrix(self):
  if self.mode=='dense':return self.left@self.right
  m=np.zeros((D,D));np.put_along_axis(m,self.support,self.v,axis=1);return m
 def predict(self,x):return self.matrix()@unit(x)
 def write(self,x,y):
  x,y=unit(x),unit(y);old=self.matrix();e=y-self.predict(x);outer=np.outer(e,x);self.corr+=outer
  if self.mode=='dense':
   dl=np.outer(e,self.right@x);dr=np.outer(self.left.T@e,x);make=lambda t:(self.left+t*dl)@(self.right+t*dr);lo,hi=0.,1.
   for _ in range(50):
    if np.linalg.norm(make(hi)-old)>=DOSE:break
    hi*=2
   else:raise RuntimeError('dense dose infeasible')
   for _ in range(50):
    t=(lo+hi)/2
    if np.linalg.norm(make(t)-old)<DOSE:lo=t
    else:hi=t
   t=(lo+hi)/2;self.left+=t*dl;self.right+=t*dr
  else:
   dv=np.take_along_axis(outer,self.support,axis=1);n=np.linalg.norm(dv);require(n>1e-12,'nonzero sparse update');self.v+=DOSE*dv/n
  dose=float(np.linalg.norm(self.matrix()-old));require(abs(dose-DOSE)<2e-10,'exact represented detached dose');return dose
 def adapt(self,phase):
  old=self.matrix();changes=[]
  if self.mode in ('adaptive','deranged')or(self.mode=='frozen'and phase==0):
   for i in range(D):
    k=int(np.argmin(np.abs(self.v[i])));used=set(self.support[i]);new=max((j for j in range(D)if j not in used),key=lambda j:abs(self.corr[i,j]));prev=int(self.support[i,k]);v=float(self.v[i,k]);
    if abs(v)<=.0125 and abs(self.corr[i,new])>1.15*abs(self.corr[i,prev]):self.support[i,k]=new;self.v[i,k]=0;changes.append((i,prev,new,v))
  self.corr.fill(0);return float(np.linalg.norm(self.matrix()-old)),changes
 def radial(self,dose):
  old=self.matrix();n=float(np.linalg.norm(old))
  if dose<=1e-14:return 0.
  require(n>dose,'matched structural path infeasible: abstain')
  if self.mode=='dense':self.left*=1-dose/n
  else:self.v*=1-dose/n
  actual=float(np.linalg.norm(self.matrix()-old));require(abs(actual-dose)<1e-12,'matched structural path') ;return actual

def qualify_and_fit(observations,emit,seed=3607):
 """Use FIT/CAL only. Any authority/capacity/dose insufficiency refuses all cues."""
 try:
  # Canonical semantic event order is source witness for deduplication only, no target in model.
  inv={}
  for o in observations:
   require(o.split!='heldout','fit/cal API refuses held source')
   key=(o.split,o.group,o.order)
   if key in inv:
    p=inv[key];require(np.array_equal(o.first,p.first)and np.array_equal(o.second,p.second)and o.row_ids==p.row_ids,'template/query invariance not qualified')
   else:inv[key]=o
  fit=[x for x in inv.values()if x.split=='fit'];cal=[x for x in inv.values()if x.split=='cal'];
  require(len(fit)>=4 and len(cal)>=4 and len({x.group for x in fit})>=2 and len({x.group for x in cal})>=2 and not{a.group for a in fit}&{a.group for a in cal},'independent source/chronology groups insufficient')
  for cohort in (fit,cal):
   for o in cohort:
    opp=[p for p in cohort if p.group==o.group and p.order==o.order[::-1]];require(len(opp)==1 and opp[0].row_ids==o.row_ids[::-1]and np.array_equal(opp[0].first,o.second)and np.array_equal(opp[0].second,o.first),'exact native reverse chronology pair missing')
  models={m:PoleBridge(m,seed)for m in ('adaptive','fixed','dense','frozen','deranged')};rng=np.random.default_rng(seed+99)
  for phase,ctx in enumerate(('Dawn','Night')):
   obs=[o for o in fit if o.context==ctx];require(len(obs)>=2,'context support');deranged={o.source_id:obs[(i+1)%len(obs)]for i,o in enumerate(obs)}
   for ep in range(8):
    for i in rng.permutation(len(obs)):
     o=obs[i]
     for m,b in models.items():
      target=deranged[o.source_id]if m=='deranged'else o;dose=b.write(o.first,target.second);emit(dict(kind='write',source=o.source_id,target_observation=target.source_id,mode=m,phase=phase,epoch=ep,dose=dose,matrix_sha=fsha(b.matrix())))
    struct={m:b.adapt(phase)for m,b in models.items()};d=max(x[0]for x in struct.values())
    for m,b in models.items():
     extra=b.radial(d-struct[m][0]);emit(dict(kind='structure',mode=m,phase=phase,epoch=ep,prune=struct[m][0],radial=extra,matched_path=d,changes=struct[m][1],matrix_sha=fsha(b.matrix())))
  scores={}
  for o in cal:
   true=unit(o.second);p={m:b.predict(o.first)for m,b in models.items()};q={m:float(unit(v)@true) if np.linalg.norm(v)>1e-12 else -1. for m,v in p.items()};q['stock']=float(unit(o.first)@true);scores[o.source_id]=q
  groups={}
  for g in sorted({o.group for o in cal}):
   z=[scores[o.source_id]for o in cal if o.group==g];groups[g]={m:float(np.mean([q[m]for q in z]))for m in z[0]}
  # Strict per-group gain against every comparator. Also check source-specific
  # direction: adaptive predicted second closer than same current in each pair.
  ok=all(q['adaptive']>=max(v for m,v in q.items()if m!='adaptive')+.05 for q in groups.values())and all(q['adaptive']>=q['stock']+.05 for q in scores.values())
  emit(dict(kind='cal_gate',qualified=ok,scores=scores,groups=groups,params=256,inference_multiplications=256,fit_ids=[o.source_id for o in fit],cal_ids=[o.source_id for o in cal],matrix_sha=fsha(models['adaptive'].matrix())))
  return models if ok else None
 except RuntimeError as err:
  emit(dict(kind='abstain',reason=str(err)));return None

def bounded_cue(model,base,first,mode='bridge',seed=3607):
 """Optional same native decoder vector; only caller with frozen CAL qualification invokes."""
 if model is None:return base
 require(mode in ('bridge','rotated')and base.shape==(64,)and first.shape==(64,)and base.dtype==torch.float32 and first.dtype==torch.float32,'native cue contract')
 x=first.detach().cpu().numpy();z=model.predict(x)
 if np.linalg.norm(z)<=1e-12:return base
 if mode=='rotated':
  rng=np.random.default_rng(seed+600);z=z[rng.permutation(D)]*rng.choice([-1.,1.],D)
 a=base.detach().cpu().numpy().astype(np.float64);q=unit(a);t=z-float(z@q)*q
 if np.linalg.norm(t)<=1e-10:return base
 y=(np.linalg.norm(a)*(math.cos(ANGLE)*q+math.sin(ANGLE)*unit(t))).astype(np.float32)
 require(abs(np.linalg.norm(y)-np.linalg.norm(a))<2e-6 and abs(float(np.arccos(np.clip(unit(y)@q,-1,1)))-ANGLE)<2e-6,'same native norm/angle')
 return torch.from_numpy(y).to(base.device)

def observation_from_receipts(source,scope_records,panel,owner_before,W_before):
 """Strict join with existing actual native cap.observe_source panel receipts.
 Caller must supply the independently recorded before-owner/W digests, not
 synthesize them. Returns None on unavailable authority. No teacher fields read.
 """
 import base64
 try:
  require(panel['owner_after']==owner_before and panel['W_after']==W_before,'exact read-only owner/W restoration')
  require(all(r['source']==source['source_id']and r['source_sha']==source['raw_sha']and r['mode']=='stock'for r in scope_records),'single exact stock source scope')
  def one(stage):
   a=[r for r in scope_records if r['stage']==stage];require(len(a)==1,'unique '+stage);return a[0]
  require(one('chronology_full_bpe')['exact']and one('chronology_canonical')['exact'],'exact source BPE/canonical')
  s=one('chronology_selected');p=one('chronology_prepared');d=one('chronology_decoder');require(s['qualified_source_evidence']and p['qualified']and p['order']==[0,1]and not d['modified'],'actual protected chronology stock')
  def arr(x):
   b=base64.b64decode(x['b64'],validate=True);require(sha(b)==x['sha256']and x['shape']==[64]and x['dtype']=='float32','exact physical q64 bytes');return np.frombuffer(b,dtype=np.float32).copy()
  q=[arr(x)for x in s['selected']];sha2=[x['sha256']for x in s['selected']];require(s['rows'][0]!=s['rows'][1]and not np.array_equal(*q),'distinct live event rows')
  cl=[x for x in scope_records if x['stage']=='chronology_clause_cleanup'and x['ordinal'] in (0,1)];require(len(cl)==2 and [x['ordinal']for x in cl]==[0,1]and all(x['object_authority']and x['protected']['overall']for x in cl)and [x['row']for x in cl]==s['rows']and [x['selected']['sha256']for x in cl]==sha2,'source exact selected native cleanup objects')
  e=panel['events'];prep=[r for r in e if r['stage']=='preparation'];require(len(prep)==1 and [x['sha256']for x in prep[0]['poles']]==sha2 and prep[0]['q']['sha256']==sha2[0],'actual independent cap preparation join')
  steps=[r for r in e if r['stage']=='physical'and r['prep']];require(len(steps)==3 and [r['tick']for r in steps]==list(range(steps[0]['tick'],steps[0]['tick']+3))and [r['input']['sha256']for r in steps]==p['input_sha'] and p['input_sha'][:2]==sha2,'three native physical prep events exact input/time')
  for sp in steps:arr(sp['input']);require('spikes'in sp and 'router'in sp and 'mesh'in sp,'actual physical state receipts')
  require(any(r['stage']=='decoder_component'for r in e)and any(x.get('eventful')for x in panel['actual']['raw_decisions']),'actual downstream score/read event witness')
  semantic=source['ordered_events'];order=tuple(v['label']for v in semantic);ctx=semantic[0]['context'];require(semantic[1]['context']==ctx,'same literal context')
  return Observation(source['source_id'],source['raw_sha'],source['group'],source['split'],ctx,order,tuple(s['rows']),q[0],q[1],sha(canonical(scope_records).encode()),sha(canonical(panel).encode()))
 except (RuntimeError,KeyError,TypeError,ValueError,IndexError):return None

def paired_physical_audit(certificate,observations,stock_panels,stock_scopes,reverse_panels=None,reverse_scopes=None):
 """Independent exact recorded pair qualification; no fit or score target use."""
 obs={o.source_id:o for o in observations};reverse_panels=reverse_panels or {};reverse_scopes=reverse_scopes or {};out=[]
 def dec(sc):
  x=[r for r in sc if r['stage']=='chronology_decoder'];require(len(x)==1,'unique decoder receipt');return x[0]['native']['sha256']
 def state(panel):
  steps=[r for r in panel['events']if r['stage']=='physical'and r['prep']];reads=[r for r in panel['events']if r['stage']=='decoder_component'and r['pos']==0];scores=[r for r in panel['ranks']if r['position']==0 and r['eventful']];require(len(steps)==3 and len(reads)>=1 and len(scores)>=1,'physical prep/read/full score')
  return dict(input=[x['input']['sha256']for x in steps],physical=[sha(canonical({k:x[k]for k in ('active','router','mesh','spikes','final','winner')}).encode())for x in steps],read=reads[0]['read']['sha256'],score=scores[0]['score_f32_sha256'],score_count=scores[0]['full_vocabulary_count'],ticks=panel['actual']['physical_ticks'])
 for r in certificate['pairs']:
  a,b=r['left'],r['right'];q=dict(**r,qualified=False)
  try:
   require(a in obs and b in obs,'missing exact physically qualified source pair');x,y=obs[a],obs[b];rev=r['axis']=='chronology';
   require(x.group==y.group and x.split==y.split and (x.order==y.order[::-1]if rev else x.order==y.order),'literal chronology pair')
   require(x.row_ids==(y.row_ids[::-1]if rev else y.row_ids)and np.array_equal(x.first,y.second if rev else y.first)and np.array_equal(x.second,y.first if rev else y.second),'same actual event row/vector multiset')
   dx,dy=dec(stock_scopes[a]),dec(stock_scopes[b]);require(dx==dy,'same actual decoder sum')
   u,v=state(stock_panels[a]),state(stock_panels[b]);require(u['score_count']==v['score_count']==50257,'actual full vocabulary');q.update(qualified=True,native_decoder_sum_sha=dx,left=u,right=v,physical_equal=u['physical']==v['physical'],first_read_equal=u['read']==v['read'],full_score_equal=u['score']==v['score'])
   if rev and a in reverse_panels and b in reverse_panels:
    ra,rb=state(reverse_panels[a]),state(reverse_panels[b]);require(dec(reverse_scopes[a])==dec(reverse_scopes[b])==dx,'reverse physical-only decoder unchanged')
    require(ra['input']==v['input'] and rb['input']==u['input'],'actual reverse physical prep matches opposite source selected order');q.update(reverse_qualified=True,reverse_left=ra,reverse_right=rb,reverse_physical_left_equals_opposite=ra['physical']==v['physical'],reverse_read_left_equals_opposite=ra['read']==v['read'],reverse_score_left_equals_opposite=ra['score']==v['score'])
  except (RuntimeError,KeyError,ValueError,TypeError,IndexError)as err:q['reason']=str(err)
  out.append(q)
 return out
