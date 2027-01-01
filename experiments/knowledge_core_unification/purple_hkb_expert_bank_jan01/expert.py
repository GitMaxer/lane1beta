import itertools,json,time,tracemalloc
from pathlib import Path
from dataclasses import asdict
import numpy as np
from factor import Theta,Policy,fit,score,sha,GRID,FACTORS
from panel import create,dataset,full_source,SPLITS
from world import descriptor_key,FACETS
from experiments.knowledge_core_unification.hkb.contract import encode
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke
from hashlib import sha256
# Import Wave13 utilities by explicit named file so current panel is used.
import importlib.util
spec=importlib.util.spec_from_file_location('adaptive_util',Path(__file__).parent.parent/'purple-hkb-adaptive-theta-jan01/adaptive.py');util=importlib.util.module_from_spec(spec);spec.loader.exec_module(util)

def baseline():
 x=json.loads((Path(__file__).parent.parent/'purple-hkb-factor-access-jan01/policy.json').read_bytes())['locked'];return Theta(**x['theta']),{f:Policy(**x['policies']['learned'][f]['policy']) for f in FACTORS}
def prepare(d,f,w,cov):
 out=[]
 for rows,bank in d:
  for r in rows:
   if r['factor']!=f:continue
   z=score(bank[f],r['field'],w,Policy(1e9,0,cov));out.append((z.winner or '',z.score if z.score is not None else 1e9,z.margin if z.margin is not None else -1.,r['label'] or '',r['kind']))
 return np.array([x[0] for x in out]),np.array([x[1] for x in out]),np.array([x[2] for x in out]),np.array([x[3] for x in out])
def calibrate_bank(tr,ca,f,weights):
 domains=[util.subsets(d,dom) for d in (tr,ca) for dom in ('old','drift')];ready={cov:[[prepare(d,f,w,cov) for w in weights] for d in domains] for cov in GRID[2]};best=None
 for args in itertools.product(*GRID):
  p=Policy(*args);counts=[];safe=True
  for domain in ready[p.min_coverage]:
   candidates=[]
   for identity,distance,margin,label in domain:
    candidates.append(np.where((identity!='')&(distance<=p.max_distance)&(margin>=p.min_margin),identity,''))
   c=candidates[0]
   if len(candidates)>1:
    r=candidates[1];c=np.where((c!='')&(r!='')&(c!=r),'',np.where(c!='',c,r))
   safe &= not ((c!='')&(c!=label)).any();counts.append(int(((c!='')&(c==label)).sum()))
  if not safe:continue
  merit=(min(counts),sum(counts),min(counts[2:]),-p.max_distance,p.min_margin,p.min_coverage)
  if best is None or merit>best[0]:best=(merit,p,counts)
 return dict(weights=weights,policy=asdict(best[1]) if best else asdict(Policy(0.,1.,1.,False)),counts=best[2] if best else [0]*4,merit=best[0] if best else None)

def score_bank(bank,field,spec):
 p=Policy(**spec['policy']);res=[score(bank,field,w,p) for w in spec['weights']];ids={r.winner for r in res if r.winner is not None};winner=next(iter(ids)) if len(ids)==1 else None
 return dict(winner=winner,status='candidate_only' if winner else 'expert_disagreement' if len(ids)>1 else 'no_qualified_expert',experts=[dict(winner=z.winner,score=z.score,margin=z.margin,coverage=z.coverage,status=z.status) for z in res])

def calibrate():
 t=time.perf_counter();trw=[create(s,'train') for s in SPLITS['train']];caw=[create(s,'cal') for s in SPLITS['cal']];snap=util.train_lineage(trw);cal_snap=util.train_lineage(caw);before=[w['interface']._state() for w in trw+caw];tr=dataset(trw,('old','drift'),True);ca=dataset(caw,('old','drift'),True);prior,pold=baseline();old=fit(util.subsets(tr,'old'));new=fit(util.subsets(tr,'drift'));combined=fit(tr);modes={k:{} for k in ('frozen','uniform','common_oracle','single_old','single_drift','pooled','dual')}
 for f in FACTORS:
  common=tuple(1/2 if i in (2,3) else 0. for i in range(8)) if f=='context' else tuple(1/4 if i>=4 else 0. for i in range(8));modes['frozen'][f]=dict(weights=(prior.weights[f],),policy=asdict(pold[f]))
  for n,weights in [('uniform',((1/8,)*8,)),('common_oracle',(common,)),('single_old',(old.weights[f],)),('single_drift',(new.weights[f],)),('pooled',(combined.weights[f],)),('dual',(old.weights[f],new.weights[f]))]:
   modes[n][f]=calibrate_bank(tr,ca,f,weights);print(n,f,modes[n][f]['counts'],flush=True)
 assert all(util.lineage_live(w,s) for w,s in [(trw,snap),(caw,cal_snap)]) and before==[w['interface']._state() for w in trw+caw]
 d=dict(modes=modes,train_lineage_sha=sha(snap),cal_lineage_sha=sha(cal_snap),fit_seconds=time.perf_counter()-t,state=before);Path('train-lineage.json').write_bytes(encode(snap));Path('cal-lineage.json').write_bytes(encode(cal_snap));Path('locked.json').write_bytes(encode(dict(locked=d,sha256=sha(d))))
 w=trw[0];r=next(r for r in w['rows'] if r['domain']=='drift' and r['factor']=='context' and r['label'] is not None);st=w['interface']._state();op=w['interface'].write((Revoke(r['supervision_pins'][0]),));after=w['interface']._state();assert st[1:]==after[1:] and st[0]!=after[0] and not util.lineage_live(trw,snap) and util.lineage_live(caw,cal_snap)
 Path('revoke.json').write_bytes(encode(dict(before=st,after=after,revocation=asdict(op),supervision_status=full_source(w['interface'].owner,r['supervision']).evidence.status,bank_valid=False,safe_fallback=prior.pin)))

def held():
 lock=json.loads(Path('locked.json').read_bytes());d=lock['locked'];assert sha(d)==lock['sha256'];modes=d['modes'];summary=[]
 for seed in SPLITS['held']:
  w=create(seed,'held');dataset([w],('old','drift'));b=w['interface'];st=b._state();rs=w['rows'];index={id(r):i for i,r in enumerate(rs)};out=[];times={};heaps={};all_results={}
  # identical exact exhaustive marker scorer, independent windows, same source bank.
  for n,m in modes.items():
   t=time.perf_counter_ns();all_results[n]=[score_bank(w['banks'][r['factor']],r['field'],m[r['factor']]) for r in rs];times[n]=time.perf_counter_ns()-t
   tracemalloc.start();probe=[score_bank(w['banks'][r['factor']],r['field'],m[r['factor']]) for r in rs[:32]];_,heaps[n]=tracemalloc.get_traced_memory();tracemalloc.stop();assert probe==all_results[n][:32]
  for i,r in enumerate(rs):out.append(dict(index=i,factor=r['factor'],domain=r['domain'],kind=r['kind'],expected=r['label'],field=r['field'].rows,pins=r['pins'],key=r['key'],methods={n:results[i] for n,results in all_results.items()}))
  pairs=[];receipts={}
  for dom in ('old','drift'):
   cs=[r for r in rs if r['domain']==dom and r['factor']=='context' and r['kind']=='clean'];roles=[r for r in rs if r['domain']==dom and r['factor']=='role' and r['kind']=='clean'];negc=[r for r in rs if r['domain']==dom and r['factor']=='context' and r['label'] is None];negr=[r for r in rs if r['domain']==dom and r['factor']=='role' and r['label'] is None][:4];comb=[(c,r) for c in cs[::2] for r in roles[::2]]+[(c,roles[i%len(roles)]) for i,c in enumerate(negc)]+list(zip(cs,negr))
   for c,r in comb:
    expected=w['content'].get((c['label'],r['label']));pm={}
    for n in modes:
     cv=out[index[id(c)]]['methods'][n]['winner'];rv=out[index[id(r)]]['methods'][n]['winner'];key=w['content'].get((cv,rv));proof=None
     if key is not None:
      if key not in receipts:
       f=full_source(b.owner,key);frame=b.read(_probe(key).wire());assert f.evidence.status=='observed' and frame.factual['pins']==f.evidence.pins and frame.geometry['status']=='recovered' and tuple(frame.geometry['address'])==key and b.verify_read(frame,_probe(key).wire());receipts[key]=dict(address=key,target=f.evidence.identity,pins=f.evidence.pins,proof=frame.geometry['proof'],state=b._state())
      proof=sha(receipts[key]);assert proof
     pm[n]=dict(route=(cv,rv) if key else None,flat=key,hkb=key,receipt=proof)
    pairs.append(dict(domain=dom,context=index[id(c)],role=index[id(r)],expected=expected,methods=pm))
  stats={}
  for n in modes:
   stats[n]={}
   for dom in ('old','drift'):
    fstats={}
    for f in FACTORS:
     subset=[r for r in out if r['factor']==f and r['domain']==dom];accept=[r for r in subset if r['methods'][n]['winner'] is not None];right=sum(r['methods'][n]['winner']==r['expected'] for r in accept);sp=[r for r in subset if r['kind']=='cross_expert_splice'];fstats[f]=dict(correct=right,wrong=len(accept)-right,known=sum(r['expected'] is not None for r in subset),disagreement=sum(r['methods'][n]['status']=='expert_disagreement' for r in subset),splice_cases=len(sp),splice_wrong=sum(r['methods'][n]['winner'] is not None for r in sp),splice_disagreement=sum(r['methods'][n]['status']=='expert_disagreement' for r in sp))
    p=[r for r in pairs if r['domain']==dom];a=[r for r in p if r['methods'][n]['hkb'] is not None];right=sum(r['methods'][n]['hkb']==r['expected'] for r in a);stats[n][dom]=dict(factors=fstats,route_correct=right,route_wrong=len(a)-right,route_known=sum(r['expected'] is not None for r in p),parity=len(p))
  assert st==b._state();base=dict(seed=seed,width=w['width'],state=st,lock=lock['sha256'],descriptor_fields={f:[(k,v.rows,p) for k,(v,p) in bank.items()] for f,bank in w['banks'].items()},receipts=list(receipts.values()),stats=stats,timing_ns=times,score32_peak_heap=heaps)
  base_raw=encode(base);Path(f'held-{seed}-base.json').write_bytes(base_raw)
  for dom in ('old','drift'):
   raw=encode(dict(seed=seed,base_sha=sha256(base_raw).hexdigest(),domain=dom,inputs=[r for r in out if r['domain']==dom],compositions=[r for r in pairs if r['domain']==dom]));assert len(raw)<500000,len(raw);Path(f'held-{seed}-{dom}.json').write_bytes(raw)
  summary.append(dict(seed=seed,width=w['width'],stats=stats,receipt_count=len(receipts),timing_ns=times,score32_peak_heap=heaps));print(seed,stats['dual'],flush=True)
 Path('summary.json').write_bytes(encode(summary))
if __name__=='__main__':
 import sys
 (calibrate if sys.argv[1]=='calibrate' else held)()
