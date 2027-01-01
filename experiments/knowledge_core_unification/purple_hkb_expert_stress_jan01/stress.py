import json,itertools,time,tracemalloc
from pathlib import Path
from dataclasses import asdict
import numpy as np
from factor import Theta,Policy,fit,score,sha,GRID,FACTORS
from panel import create,dataset,full_source,SPLITS
from world import descriptor_key,FACETS
from experiments.knowledge_core_unification.hkb.contract import encode,decode,LABELS
from experiments.knowledge_core_unification.hkb.superposition import _probe
from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.interface import Revoke,Write
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.lattice import Field
from hashlib import sha256
import importlib.util
spec=importlib.util.spec_from_file_location('adaptive_util',Path(__file__).parent.parent/'purple-hkb-adaptive-theta-jan01/adaptive.py');util=importlib.util.module_from_spec(spec);spec.loader.exec_module(util)
DEV=('old','drift','mid');HELD=('old','drift','mix25','mix75','third')
def prepare(d,f,w,cov):
 out=[]
 for rows,bank in d:
  for r in rows:
   if r['factor']!=f:continue
   z=score(bank[f],r['field'],w,Policy(1e9,0,cov));out.append((z.winner or '',z.score if z.score is not None else 1e9,z.margin if z.margin is not None else -1.,r['label'] or ''))
 return tuple(np.array([r[i] for r in out]) for i in range(4))
def calibrate_bank(tr,ca,f,weights):
 ds=[util.subsets(d,dom) for d in (tr,ca) for dom in DEV];ready={cov:[[prepare(d,f,w,cov) for w in weights] for d in ds] for cov in GRID[2]};best=None
 for args in itertools.product(*GRID):
  p=Policy(*args);counts=[];safe=True
  for domain in ready[p.min_coverage]:
   candidates=[np.where((identity!='')&(distance<=p.max_distance)&(margin>=p.min_margin),identity,'') for identity,distance,margin,label in domain];c=candidates[0].copy();label=domain[0][3];conf=np.zeros(len(c),bool)
   for r in candidates[1:]:conf|=(c!='')&(r!='')&(c!=r);c=np.where(c!='',c,r)
   c=np.where(conf,'',c);safe &= not ((c!='')&(c!=label)).any();counts.append(int(((c!='')&(c==label)).sum()))
  if safe:
   rank=(min(counts),sum(counts),min(counts[3:]),-p.max_distance,p.min_margin,p.min_coverage)
   if best is None or rank>best[0]:best=(rank,p,counts)
 return dict(weights=weights,policy=asdict(best[1]) if best else asdict(Policy(0.,1.,1.,False)),counts=best[2] if best else [0]*6,merit=best[0] if best else None)
def lineage_live(worlds,original):
 try:
  dataset(worlds,DEV,True);return sha(util.train_lineage(worlds))==sha(original)
 except (ValueError,TypeError,KeyError,AssertionError):return False

def calibrate():
 t=time.perf_counter();trw=[create(s,'train') for s in SPLITS['train']];caw=[create(s,'cal') for s in SPLITS['cal']];snap=util.train_lineage(trw);cs=util.train_lineage(caw);tr=dataset(trw,DEV,True);ca=dataset(caw,DEV,True);old,shift,mid=[fit(util.subsets(tr,d)) for d in DEV];pooled=fit(tr);prior=json.loads((Path(__file__).parent.parent/'purple-hkb-expert-bank-jan01/locked.json').read_bytes())['locked']['modes']['dual'];modes={k:{} for k in ('prior_dual','pooled','common_oracle','dual','triple','selected')}
 for f in FACTORS:
  common=tuple(1/2 if i in (2,3) else 0. for i in range(8)) if f=='context' else tuple(1/4 if i>=4 else 0. for i in range(8));modes['prior_dual'][f]=prior[f]
  for n,weights in [('pooled',(pooled.weights[f],)),('common_oracle',(common,)),('dual',(old.weights[f],shift.weights[f])),('triple',(old.weights[f],shift.weights[f],mid.weights[f]))]:
   modes[n][f]=calibrate_bank(tr,ca,f,weights);print(n,f,modes[n][f]['counts'],flush=True)
  modes['selected'][f]=max((modes[n][f] for n in ('dual','triple')),key=lambda s:(min(s['counts']),sum(s['counts']),-len(s['weights'])))
 assert lineage_live(trw,snap) and lineage_live(caw,cs)
 d=dict(modes=modes,train_lineage_sha=sha(snap),cal_lineage_sha=sha(cs),fit_seconds=time.perf_counter()-t,capacity={f:len(modes['selected'][f]['weights']) for f in FACTORS});Path('locked.json').write_bytes(encode(dict(locked=d,sha256=sha(d))))
 for label,s in [('train',snap),('cal',cs)]:
  for w in s:
   raw=encode(w);assert len(raw)<500000;Path(f'{label}-{w["seed"]}-lineage.json').write_bytes(raw)
 # actual source revocation of a midpoint training observation; local model now unavailable.
 w=trw[0];r=next(r for r in w['rows'] if r['domain']=='mid' and r['factor']=='context' and r['label'] is not None);before=w['interface']._state();op=w['interface'].write((Revoke(r['supervision_pins'][0]),));after=w['interface']._state();assert before[1:]==after[1:] and before[0]!=after[0] and not lineage_live(trw,snap);Path('training-revoke.json').write_bytes(encode(dict(before=before,after=after,op=asdict(op),status=full_source(w['interface'].owner,r['supervision']).evidence.status,selected_bank_valid=False)))

def bank(world):
 b=world['interface'];b._source_ready();st=b._state();out={};roster={};veto={};metadata={}
 for f,known in world['banks'].items():
  out[f]={};veto[f]={};metadata[f]={};raw={}
  for pin,row in b.owner._active.values():
   assert b.owner._atlas.current(b.owner._owner,pin)
   if row.chart_key==(*world['registry'],f'{f}-descriptor') and row.present:raw.setdefault(row.left,[]).append((pin,row))
  # complete roster from actual typed content routes, not trusted input dict.
  roles=set(r for c,r in world['content']);contexts=set(c for c,r in world['content']);roster[f]=sorted(contexts if f=='context' else roles);assert raw.keys()<=set(roster[f])
  for ident in roster[f]:
   k=descriptor_key(world['registry'],f,ident);a=full_source(b.owner,k);complete=a.paired.mask==sum(1<<j for j in FACETS) and not a.conflict_mask and not a.insufficient_mask and a.evidence.status=='observed';metadata[f][ident]=dict(status=a.evidence.status,pins=a.evidence.pins,paired=a.paired.rows,qualified=complete)
   if complete:out[f][ident]=(a.paired,a.evidence.pins)
   else:
    vals=[]
    for pin,row in raw.get(ident,[]):
     levels=dict(row.after_levels or ());vals.append((Field(tuple((i,levels[i],w) for i,w in row.after if i in levels)),_receipt(pin)))
    veto[f][ident]=tuple(vals)
 assert b._state()==st;return st,out,veto,metadata

def result(bank,blocked,marker,spec):
 p=Policy(**spec['policy']);res=[score(bank,marker,w,p,blocked) for w in spec['weights']];ids={r.winner for r in res if r.winner is not None};veto=any(r.veto for r in res);missing=any(not v for v in blocked.values());winner=next(iter(ids)) if len(ids)==1 and not veto and not missing else None
 return dict(winner=winner,status='candidate_only' if winner else 'unbounded_missing_descriptor' if missing else 'unqualified_competitor' if veto else 'expert_disagreement' if len(ids)>1 else 'no_qualified_expert',experts=[dict(winner=z.winner,score=z.score,margin=z.margin,coverage=z.coverage,status=z.status,veto_count=len(z.veto)) for z in res])

def mutations(w):
 b=w['interface'];c=list(w['banks']['context']);r=list(w['banks']['role']);old=w['banks']['context'][c[0]][1][0];o=next(decode(raw) for op,raw in reversed(b.owner._journal) if op=='write' and decode(raw)['source']==old[0]);o['revision']=1;o['after']={LABELS[i]:list(v) for i,l,v in w['banks']['context'][c[1]][0].rows};o['after_levels']={LABELS[i]:l for i,l,v in w['banks']['context'][c[1]][0].rows};yield 'context_conflict',(Write(encode(o),0),)
 yield 'role_partial',(Revoke(w['banks']['role'][r[0]][1][0]),)
 yield 'context_missing',tuple(Revoke(p) for p in w['banks']['context'][c[2]][1])

def held():
 lock=json.loads(Path('locked.json').read_bytes());d=lock['locked'];assert sha(d)==lock['sha256'];modes=d['modes'];summary=[]
 for seed in SPLITS['held']:
  w=create(seed,'held');dataset([w],HELD);rs=w['rows'];index={id(r):i for i,r in enumerate(rs)};b=w['interface'];first=b._state();allstats=[];receipts={};base_sha={}
  for dom in HELD:
   base=dict(seed=seed,width=w['width'],lock=lock['sha256'],domain=dom,inputs=[dict(index=i,factor=r['factor'],domain=r['domain'],kind=r['kind'],label=r['label'],field=r['field'].rows,pins=r['pins'],key=r['key']) for i,r in enumerate(rs) if r['domain']==dom]);raw=encode(base);assert len(raw)<500000;Path(f'held-{seed}-base-{dom}.json').write_bytes(raw);base_sha[dom]=sha256(raw).hexdigest()
  for phase,ops in [('initial',())]+list(mutations(w)):
   op=None if not ops else b.write(ops);st,qs,vs,meta=bank(w);assert st[1:]==first[1:];outputs={};times={};heaps={}
   for n,m in modes.items():
    start=time.perf_counter_ns();outputs[n]=[result(qs[r['factor']],vs[r['factor']],r['field'],m[r['factor']]) for r in rs];times[n]=time.perf_counter_ns()-start
    tracemalloc.start();probe=[result(qs[r['factor']],vs[r['factor']],r['field'],m[r['factor']]) for r in rs[:32]];_,heaps[n]=tracemalloc.get_traced_memory();tracemalloc.stop();assert probe==outputs[n][:32]
   stats={n:{} for n in modes};phase_receipts={}
   for dom in HELD:
    ri=[i for i,r in enumerate(rs) if r['domain']==dom];cs=[r for r in rs if r['domain']==dom and r['factor']=='context' and r['kind']=='clean'];roles=[r for r in rs if r['domain']==dom and r['factor']=='role' and r['kind']=='clean'];nc=[r for r in rs if r['domain']==dom and r['factor']=='context' and r['label'] is None];nr=[r for r in rs if r['domain']==dom and r['factor']=='role' and r['label'] is None][:4];pairs=[]
    for c,r in [(c,r) for c in cs[::2] for r in roles[::2]]+[(c,roles[i%len(roles)]) for i,c in enumerate(nc)]+list(zip(cs,nr)):
     expected=w['content'].get((c['label'],r['label'])) if c['label'] in qs['context'] and r['label'] in qs['role'] else None;pm={}
     for n in modes:
      cv=outputs[n][index[id(c)]]['winner'];rv=outputs[n][index[id(r)]]['winner'];k=w['content'].get((cv,rv));proof=None
      if k is not None:
       if k not in phase_receipts:
        f=full_source(b.owner,k);fr=b.read(_probe(k).wire());assert f.evidence.status=='observed' and fr.factual['pins']==f.evidence.pins and fr.geometry['status']=='recovered' and tuple(fr.geometry['address'])==k and b.verify_read(fr,_probe(k).wire());phase_receipts[k]=dict(address=k,target=f.evidence.identity,pins=f.evidence.pins,proof=fr.geometry['proof'],state=st)
       proof=sha(phase_receipts[k]);assert proof
      pm[n]=dict(route=(cv,rv) if k else None,flat=k,hkb=k,receipt=proof)
     pairs.append(dict(context=index[id(c)],role=index[id(r)],expected=expected,methods=pm))
    for n in modes:
     facs={}
     for f in FACTORS:
      inds=[i for i in ri if rs[i]['factor']==f];a=[i for i in inds if outputs[n][i]['winner'] is not None];right=sum(outputs[n][i]['winner']==rs[i]['label'] and rs[i]['label'] in qs[f] for i in a);facs[f]=dict(correct=right,wrong=len(a)-right,known=sum(rs[i]['label'] in qs[f] for i in inds),disagree=sum(outputs[n][i]['status']=='expert_disagreement' for i in inds),veto=sum(outputs[n][i]['status']=='unqualified_competitor' for i in inds),missing=sum(outputs[n][i]['status']=='unbounded_missing_descriptor' for i in inds),splice_wrong=sum(outputs[n][i]['winner'] is not None and rs[i]['kind']=='cross_expert_splice' for i in inds))
     a=[p for p in pairs if p['methods'][n]['hkb'] is not None];right=sum(p['methods'][n]['hkb']==p['expected'] for p in a);stats[n][dom]=dict(factors=facs,route_correct=right,route_wrong=len(a)-right,route_known=sum(p['expected'] is not None for p in pairs),parity=len(pairs))
    # Compact evidence: only aggregate decision + all per-expert scores, phase shared source proof detached.
    raw=encode(dict(seed=seed,base_sha=base_sha[dom],phase=phase,domain=dom,results=[dict(index=i,methods={n:dict(winner=outputs[n][i]['winner'],status=outputs[n][i]['status'],exact_score_sha=sha(outputs[n][i]),**({'experts':outputs[n][i]['experts']} if n=='selected' else {})) for n in modes}) for i in ri],pairs=pairs));assert len(raw)<500000,len(raw);Path(f'held-{seed}-{phase}-{dom}.json').write_bytes(raw)
   rec=dict(seed=seed,phase=phase,state=st,change=None if op is None else asdict(op),descriptors=meta,receipts=list(phase_receipts.values()),stats=stats,timing_ns=times,score32_peak_heap=heaps);Path(f'held-{seed}-{phase}-source.json').write_bytes(encode(rec));allstats.append(rec|{'descriptors':None,'receipts':None});print(seed,phase,'selected',stats['selected'],flush=True)
  summary.append(dict(seed=seed,width=w['width'],phases=allstats))
 Path('summary.json').write_bytes(encode(summary))
if __name__=='__main__':
 import sys
 (calibrate if sys.argv[1]=='calibrate' else held)()
