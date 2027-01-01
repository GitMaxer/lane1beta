"""Archived actual Y471 FIT/CAL/HELD event forecast; held diagnostic only.
Count physical slots by current qualified support; no future events in action.
No executed carrier and no native efficacy claim from this archive.
"""
import argparse,json,math,hashlib
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .forecast import fit,actions,choose,success,WINDOWS
from ..y471.capture import FIT,CAL,HELD
from ..y471.evaluate import load
from ..y451.event import opportunities
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from ..y427.authority import QualifiedPacket
THRESHOLDS=(0.,.05,.10,.15,.20,.25,.30,.40,.50,.60,.70,.80,.90,.95,.99)

def prepare(panel):
 s=panel['seed'];w=world(s+20000,12);m=Memory.acquire(w.body,('sense',),width=256,seed=s);rows=[]
 for r in panel['rows']:
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',f"held-{r['index']}",'patient'));p=q.validate(m);before=p.payload;positive=(p.h().reshape(2,128)>0).sum(1);assert q.validate(m).payload==before
  a=dict(r);a['events']=opportunities(r['frames'])[:,:,0].tolist();a['support_needs']=tuple(math.ceil(int(x)/7) for x in positive);a['support_count']=tuple(map(int,positive));rows.append(a)
 return dict(panel,rows=rows)

def needs(r,scope):return (3,3) if scope=='full' else r['support_needs']

def scored(panel,model,scope):return [dict(seed=panel['seed'],index=r['index'],source=r['source'],field_sha=r['field_sha'],actionset=actions(model,r,needs(r,scope)) if all(needs(r,scope)) else (),row=r) for r in panel['rows']]

def choose_threshold(rows):
 # Empirical CAL zero-false gate. Three independent groups only: not a
 # finite-sample confidence guarantee. Favor coverage then physical cost.
 candidates=[]
 for t in THRESHOLDS:
  pairs=[(r,choose(r['actionset'],t)) for r in rows];accepted=[(r,a) for r,a in pairs if a is not None];false=sum(not success(r['row'],a) for r,a in accepted);cost=sum(a['horizon'] for r,a in accepted)
  if accepted and false==0:candidates.append((len(accepted),cost,t))
 if not candidates:return None
 return min(candidates,key=lambda x:(-x[0],x[1],x[2]))[2]

def baseline(row,k):
 if not all(k):return None
 # Predeclared recurrence from observed previous eight physical events only.
 h=np.asarray(row['history']);p=row['pre'];safe=p['phase']=='awake' and min(p['atp'])>=.25 and max(*p['ado'],p['global_ado'])<=.75
 if not safe:return None
 for horizon in WINDOWS:
  slots=tuple(tuple(int(i+8*j) for j in range(horizon//8) for i in np.flatnonzero(h[:,z]))[:k[z]] for z in range(2))
  if all(len(slots[z])==k[z] for z in range(2)):return dict(horizon=horizon,slots=slots)
 return None

def oracle(row,k):
 if not all(k):return None
 op=np.asarray(row['events']);p=row['pre'];safe=p['phase']=='awake' and min(p['atp'])>=.25 and max(*p['ado'],p['global_ado'])<=.75
 if not safe:return None
 for horizon in WINDOWS:
  s=tuple(tuple(map(int,np.flatnonzero(op[:horizon,z])[:k[z]])) for z in range(2))
  if all(len(s[z])==k[z] for z in range(2)):return dict(horizon=horizon,slots=s)
 return None

def report(rows):
 n=len(rows);acc=[r for r in rows if r['choice'] is not None];good=[r for r in acc if r['actual_success']];return dict(attempts=n,accepted=len(acc),success=len(good),false=len(acc)-len(good),physical_prefix_cost=sum(r['choice']['horizon'] for r in acc),cost_per_success=None if not good else sum(r['choice']['horizon'] for r in acc)/len(good))

def main():
 p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('out',type=Path);a=p.parse_args();panels={};raw={}
 for s in FIT+CAL+HELD:d,sha=load(a.directory/f'{s}.json');panels[s]=prepare(d);raw[str(s)]=sha
 models={v:fit([panels[s] for s in FIT],[panels[s] for s in CAL],v) for v in ('recurrent','chem_phase')};res={}
 for scope in ('full','support'):
  per={}
  for mode,m in models.items():
   cal=[r for s in CAL for r in scored(panels[s],m,scope)];th=choose_threshold(cal);held=[r for s in HELD for r in scored(panels[s],m,scope)];rows=[]
   for r in held:
    choice=None if th is None else choose(r['actionset'],th);rows.append(dict(seed=r['seed'],index=r['index'],source=r['source'],field_sha=r['field_sha'],choice=choice,actual_success=success(r['row'],choice),candidate_probabilities=[a['lower_joint'] for a in r['actionset']]))
   # Also report prereg fixed threshold .25 without CAL selection: diagnostic.
   fixed=[]
   for r in held:
    x=choose(r['actionset'],.25);fixed.append(dict(choice=x,actual_success=success(r['row'],x)))
   per[mode]=dict(CAL_threshold=th,held=rows,summary=report(rows),fixed025=report(fixed))
  for name,fn in [('persistence',baseline),('oracle_future_upper_bound',oracle)]:
   rows=[]
   for s in HELD:
    for r in panels[s]['rows']:
     x=fn(r,needs(r,scope));rows.append(dict(seed=s,index=r['index'],choice=x,actual_success=success(r,x)))
   per[name]=dict(summary=report(rows),held=rows)
  res[scope]=per
 result=dict(raw_manifest=raw,models={k:asdict(v) for k,v in models.items()},scope='archived actual physical event forecast; no physical sidecar or native response, retrospective held diagnostic',result=res)
 a.out.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n');print({scope:{n:{k:v[k] for k in ('summary','CAL_threshold','fixed025') if k in v} for n,v in per.items()} for scope,per in res.items()})
if __name__=='__main__':main()
