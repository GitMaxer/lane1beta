import itertools,json,time
from dataclasses import asdict
import numpy as np
from factor import Theta,Policy,fit,score,sha,_prepared,GRID,FACTORS
from panel import create,dataset,verifyrow,full_source,SPLITS
from world import descriptor_key
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke

def baseline():
 x=json.loads((Path(__file__).parent.parent/'purple-hkb-factor-access-jan01/policy.json').read_bytes())['locked'];return Theta(**x['theta']),{f:Policy(**x['policies']['learned'][f]['policy']) for f in FACTORS}
def subsets(data,domain):return [([r for r in rows if r['domain']==domain],bank) for rows,bank in data]
def best_policy(tr,ca,factor,weights):
 arr={cov:tuple(_prepared(subsets(d,domain),factor,weights,cov) for d in (tr,ca) for domain in ('old','drift')) for cov in GRID[2]};best=None
 for args in itertools.product(*GRID):
  p=Policy(*args);counts=[];safe=True
  for seeds,valid,good,d,m,known in arr[p.min_coverage]:
   accept=valid&(d<=p.max_distance)&(m>=p.min_margin);safe &= not (accept&~good).any();counts.append(int((accept&good).sum()))
  if not safe:continue
  merit=(min(counts),sum(counts),min(counts[2:]),-p.max_distance,p.min_margin,p.min_coverage)
  if best is None or merit>best[0]:best=(merit,p,counts)
 return best if best is not None else ((0,0,0,0,0,0),Policy(0.,1.,1.,False),[0]*4)

def train_lineage(worlds):
 out=[]
 for w in worlds:
  source=w['interface'];desc=[(f,k,p,sha(v.rows)) for f,bank in w['banks'].items() for k,(v,p) in bank.items()];examples=[(r['key'],r['pins'],r['supervision'],r['supervision_pins'],r['label'],sha(r['field'].rows)) for r in w['rows'] if r['label'] is not None];out.append(dict(seed=w['seed'],owner=source._namespace(),state=source._state(),descriptors=desc,examples=examples))
 return out

def lineage_live(worlds,original):
 try:
  dataset(worlds,('old','drift'),training=True)
  return sha(train_lineage(worlds))==sha(original)
 except (ValueError,TypeError,KeyError,AssertionError):return False

def calibration():
 t0=time.perf_counter();worlds=[create(s,'train') for s in SPLITS['train']];cal=[create(s,'cal') for s in SPLITS['cal']];snap=train_lineage(worlds);before=[w['interface']._state() for w in worlds+cal];tr=dataset(worlds,('old','drift'),True);ca=dataset(cal,('old','drift'),True);old,pold=baseline();new=fit(subsets(tr,'drift'));combined=fit(tr);modes={'frozen':{},'uniform':{},'full_drift':{},'full_pooled':{},'local':{}}
 for f in FACTORS:
  modes['frozen'][f]=dict(weights=old.weights[f],policy=asdict(pold[f]),alpha=0)
  for n,w in [('uniform',(1/8,)*8),('full_drift',new.weights[f]),('full_pooled',combined.weights[f])]:
   merit,p,count=best_policy(tr,ca,f,w);modes[n][f]=dict(weights=w,policy=asdict(p),counts=count,merit=merit)
  best=None
  for alpha in (0.,.125,.25,.5,.75,1.):
   w=tuple((1-alpha)*a+alpha*b for a,b in zip(old.weights[f],new.weights[f]));merit,p,count=best_policy(tr,ca,f,w);rank=(merit[:3],-alpha,merit[3:]);print(f,alpha,count,flush=True)
   if best is None or rank>best[0]:best=(rank,dict(weights=w,policy=asdict(p),counts=count,merit=merit,alpha=alpha))
  modes['local'][f]=best[1]
 assert before==[w['interface']._state() for w in worlds+cal] and lineage_live(worlds,snap)
 data=dict(modes=modes,lineage_sha=sha(snap),calibration_states=[w['interface']._state() for w in cal],fit_states=before[:len(worlds)],fit_seconds=time.perf_counter()-t0,calibration_lineage_sha=sha(train_lineage(cal)))
 Path('train-lineage.json').write_bytes(encode(snap));Path('cal-lineage.json').write_bytes(encode(train_lineage(cal)));Path('locked.json').write_bytes(encode(dict(locked=data,sha256=sha(data))))
 # Actual revoke after policy lock; source M unchanged, fail closed. No held data.
 w=worlds[0];r=next(r for r in w['rows'] if r['domain']=='drift' and r['factor']=='context' and r['label'] is not None);before=w['interface']._state();op=w['interface'].write((Revoke(r['supervision_pins'][0]),));after=w['interface']._state();assert before[1:]==after[1:] and before[0]!=after[0] and not lineage_live(worlds,snap)
 Path('revoke.json').write_bytes(encode(dict(seed=w['seed'],before=before,after=after,operation=asdict(op),revoked=r['supervision_pins'][0],source_status=full_source(w['interface'].owner,r['supervision']).evidence.status,adaptation_valid=False,fallback_theta=old.pin)))

def query(w,mode,r):
 spec=mode[r['factor']];z=score(w['banks'][r['factor']],r['field'],spec['weights'],Policy(**spec['policy']));return dict(winner=z.winner,score=z.score,margin=z.margin,coverage=z.coverage,status=z.status)

def held():
 lock=json.loads(Path('locked.json').read_bytes());d=lock['locked'];assert sha(d)==lock['sha256'];assert sha(json.loads(Path('train-lineage.json').read_bytes()))==d['lineage_sha'];modes=d['modes'];summary=[]
 for seed in SPLITS['held']:
  w=create(seed,'held');dataset([w],('old','drift'));b=w['interface'];start=b._state();out=[];times={n:0 for n in modes};receipts={};rs=w['rows'];index={id(r):i for i,r in enumerate(rs)}
  for r in rs:
   t=dict(index=index[id(r)],factor=r['factor'],domain=r['domain'],kind=r['kind'],expected=r['label'],field=r['field'].rows,key=r['key'],pins=r['pins'],methods={})
   for n,m in modes.items():
    timer=time.perf_counter_ns();t['methods'][n]=query(w,m,r);times[n]+=time.perf_counter_ns()-timer
   out.append(t)
  # Novel independent cross combinations: every context and role pair, including negatives.
  pairs=[]
  for domain in ('old','drift'):
   cs=[r for r in rs if r['factor']=='context' and r['domain']==domain and r['kind']=='clean'];zs=[r for r in rs if r['factor']=='role' and r['domain']==domain and r['kind']=='clean'];negc=[r for r in rs if r['factor']=='context' and r['domain']==domain and r['label'] is None][:4];negr=[r for r in rs if r['factor']=='role' and r['domain']==domain and r['label'] is None][:4]
   for c,r in [(c,r) for c in cs[::2] for r in zs[::2]]+list(zip(negc,zs))+list(zip(cs,negr)):
    expected=w['content'].get((c['label'],r['label']));pm={}
    for n in modes:
     cv=out[index[id(c)]]['methods'][n]['winner'];rv=out[index[id(r)]]['methods'][n]['winner'];k=w['content'].get((cv,rv));proof=None
     if k is not None:
      if k not in receipts:
       f=full_source(b.owner,k);frame=b.read(_probe(k).wire());assert f.evidence.status=='observed' and frame.factual['pins']==f.evidence.pins and frame.geometry['status']=='recovered' and tuple(frame.geometry['address'])==k and b.verify_read(frame,_probe(k).wire());receipts[k]=dict(address=k,target=f.evidence.identity,pins=f.evidence.pins,proof=frame.geometry['proof'],state=b._state())
      proof=sha(receipts[k]);assert proof
     pm[n]=dict(route=(cv,rv) if k is not None else None,flat=k,hkb=k,receipt=proof)
    pairs.append(dict(domain=domain,context=index[id(c)],role=index[id(r)],expected=expected,methods=pm))
  assert start==b._state();stats={}
  for n in modes:
   stats[n]={}
   for dom in ('old','drift'):
    facs={}
    for fac in FACTORS:
     subset=[r for r in out if r['factor']==fac and r['domain']==dom];acc=[r for r in subset if r['methods'][n]['winner'] is not None];right=sum(r['methods'][n]['winner']==r['expected'] for r in acc);facs[fac]=dict(correct=right,wrong=len(acc)-right,known=sum(r['expected'] is not None for r in subset))
    pp=[r for r in pairs if r['domain']==dom];accept=[r for r in pp if r['methods'][n]['hkb'] is not None];right=sum(r['methods'][n]['hkb']==r['expected'] for r in accept);stats[n][dom]=dict(factors=facs,route_correct=right,route_wrong=len(accept)-right,route_known=sum(r['expected'] is not None for r in pp),flat_hkb_parity=len(pp))
  data=dict(seed=seed,width=w['width'],state=start,lock=lock['sha256'],descriptor_fields={f:[(k,v.rows,p) for k,(v,p) in bank.items()] for f,bank in w['banks'].items()},inputs=out,compositions=pairs,receipts=list(receipts.values()),stats=stats,timing_ns=times);raw=encode(data);assert len(raw)<500000,len(raw);Path(f'held-{seed}.json').write_bytes(raw);summary.append(dict(seed=seed,width=w['width'],stats=stats,receipt_count=len(receipts),timing_ns=times));print(seed,stats,flush=True)
 Path('summary.json').write_bytes(encode(summary))
if __name__=='__main__':
 import sys
 (calibration if sys.argv[1]=='calibrate' else held)()
