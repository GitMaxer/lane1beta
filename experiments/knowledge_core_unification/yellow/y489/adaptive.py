"""Owner/zone-local causal negative-envelope threshold learning.
Every forecast precedes its same-tick actual event; update once afterward.
No factual h, source/answer, or future labels in model state.
"""
from dataclasses import dataclass,asdict
from hashlib import sha256
import json,math
import numpy as np

def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def req(c,why):
 if not c:raise ValueError(why)

@dataclass(frozen=True)
class Config:
 warmup:int;guard:float;floor:float;ceiling:float;mode:str;bootstrap:float|None;identity:str

def config(warmup,guard,floor,ceiling,mode='adaptive',bootstrap=None):
 req(type(warmup) is int and warmup>=0 and all(math.isfinite(x) for x in (guard,floor,ceiling)) and guard>=0 and floor<=ceiling and mode in ('adaptive','frozen','shuffle') and (bootstrap is None or math.isfinite(bootstrap)),'fixed config')
 d=dict(warmup=warmup,guard=float(guard),floor=float(floor),ceiling=float(ceiling),mode=mode,bootstrap=None if bootstrap is None else float(bootstrap));return Config(**d,identity=digest(d))

@dataclass(frozen=True)
class State:
 count:int;positives:int;negatives:int;negative_max:float|None;next_tick:int;learned_changes:int;history:tuple;chain:str

def begin(cfg,owner,zone,start_tick):
 req(type(start_tick) is int and type(zone) is int and zone in (0,1),'clock/zone')
 return State(0,0,0,None,start_tick,0,(),digest([cfg.identity,owner,zone,start_tick]))

def cutoff(cfg,s):
 if s.count<cfg.warmup:return (None,'warmup_refusal') if cfg.bootstrap is None else (cfg.bootstrap,'frozen_bootstrap')
 if cfg.mode=='frozen':return cfg.floor,'ready'
 if s.negative_max is None or s.positives==0:return None,'missing_both_classes'
 value=max(cfg.floor,s.negative_max+cfg.guard)
 return (None,'local_bound_refusal') if value>cfg.ceiling else (value,'ready')

def predict(cfg,s,*,tick,voltage,safe):
 req(tick==s.next_tick and math.isfinite(voltage) and type(safe) is bool,'current pre state only')
 threshold,why=cutoff(cfg,s)
 if not safe:why='chemical_refusal'
 elif threshold is not None:why='opportunity' if voltage>=threshold else 'score_refusal'
 d=dict(config=cfg.identity,prior_chain=s.chain,tick=tick,voltage=float(voltage),safe=safe,threshold=threshold,status=why,accepted=bool(safe and threshold is not None and voltage>=threshold));return dict(d,sha=digest(d))

def observe(cfg,s,d,event,*,owner,zone):
 req(type(event) is bool and d==predict(cfg,s,tick=d['tick'],voltage=d['voltage'],safe=d['safe']),'authenticated prior forecast and actual event')
 hist=s.history+(event,);label=event
 if cfg.mode=='shuffle':
  # Past/current actual labels only: deterministic random resample with time
  # order preserved, misaligned from current voltage. No future permutation.
  key=int(sha256(f'{owner}:{zone}:{s.next_tick}:Y489-shuffle'.encode()).hexdigest()[:16],16);label=hist[key%len(hist)]
 neg=s.negative_max;pos=s.positives;n=s.negatives;changed=0
 if cfg.mode!='frozen' and d['safe']:
  if label:pos+=1
  else:
   n+=1;v=float(d['voltage']);new=v if neg is None else max(neg,v);changed=int(new!=neg);neg=new
 # Count physical observations (whether chemically safe), not forecasts.
 payload=dict(decision_sha=d['sha'],actual=event,learn_label=label,negative_before=s.negative_max,negative_after=neg,changed=bool(changed));chain=digest([s.chain,payload])
 return State(s.count+1,pos,n,neg,s.next_tick+1,s.learned_changes+changed,hist,chain),dict(payload,chain=chain)

def replay(panel,cfg,*,score='voltage'):
 records=[];out={};owner=panel['owner']
 for z in range(2):
  rows=[r for r in panel['rows'] if r['column']==z];req(rows and [r['tick'] for r in rows]==list(range(rows[0]['tick'],rows[0]['tick']+len(rows))),'actual chronological owner rows');s=begin(cfg,owner,z,rows[0]['tick']);tp=fp=0;tp64=fp64=0;thresholds=[];scores=[]
  for i,r in enumerate(rows):
   v=float(r['pre']['threshold'] if score=='voltage' else r['pre'][score+'_score']);safe=bool(r['pre']['safe'] and r['pre'].get(score+'_domain',True));d=predict(cfg,s,tick=r['tick'],voltage=v,safe=safe);ev=r['event'];s,receipt=observe(cfg,s,d,ev,owner=owner,zone=z);a=d['accepted'];tp+=int(a and ev);fp+=int(a and not ev);tp64+=int(i<64 and a and ev);fp64+=int(i<64 and a and not ev);thresholds.append(d['threshold']);records.append(dict(owner=owner,zone=z,index=i,decision=d,update=receipt))
  out[z]=dict(tp=tp,fp=fp,tp64=tp64,fp64=fp64,positive=sum(r['event'] for r in rows),negative=sum(not r['event'] for r in rows),changes=s.learned_changes,negative_max=s.negative_max,final_chain=s.chain,threshold_min=min((x for x in thresholds if x is not None),default=None),threshold_max=max((x for x in thresholds if x is not None),default=None))
 return dict(owner=owner,zones=out,tp=sum(q['tp'] for q in out.values()),fp=sum(q['fp'] for q in out.values()),tp64=sum(q['tp64'] for q in out.values()),fp64=sum(q['fp64'] for q in out.values()),both64=min(q['tp64'] for q in out.values()),learned_changes=sum(q['changes'] for q in out.values()),receipt_sha=digest(records)),records

def precompute(panel,score='voltage'):
 out=[]
 for z in range(2):
  rows=[r for r in panel['rows'] if r['column']==z];v=np.array([r['pre']['threshold'] if score=='voltage' else r['pre'][score+'_score'] for r in rows]);y=np.array([r['event'] for r in rows],bool);safe=np.array([r['pre']['safe'] and r['pre'].get(score+'_domain',True) for r in rows],bool);m=np.full(len(v),-np.inf);pos=np.zeros(len(v),int);neg=np.zeros(len(v),int)
  for i in range(1,len(v)):
   j=i-1;m[i]=max(m[i-1],v[j]) if safe[j] and not y[j] else m[i-1];pos[i]=pos[i-1]+int(safe[j] and y[j]);neg[i]=neg[i-1]+int(safe[j] and not y[j])
  out.append((v,y,safe,m,pos,neg))
 return out

def fast_counts(panel,cfg):
 zones=[]
 for v,y,safe,m,pos,neg in panel:
  threshold=np.maximum(cfg.floor,m+cfg.guard);ok=(np.arange(len(v))>=cfg.warmup)&(pos>0)&(neg>0)&(threshold<=cfg.ceiling)&safe&(v>=threshold)
  if cfg.bootstrap is not None:ok|=(np.arange(len(v))<cfg.warmup)&safe&(v>=cfg.bootstrap)
  tp=ok&y;fp=ok&~y;zones.append((int(tp.sum()),int(fp.sum()),int(tp[:64].sum()),int(fp[:64].sum())))
 return dict(tp=sum(q[0] for q in zones),fp=sum(q[1] for q in zones),tp64=sum(q[2] for q in zones),fp64=sum(q[3] for q in zones),both64=min(q[2] for q in zones))
