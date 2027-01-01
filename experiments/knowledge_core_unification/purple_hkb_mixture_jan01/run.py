"""Collect only named split; calibrate independently; held requires locked hashes."""
import hashlib,itertools,json,sys,time
from pathlib import Path
import numpy as np
from panel import make,SPLITS,width
from mixture import flat,features
from experiments.knowledge_core_unification.hkb.content_scalar import SearchGeometry
from experiments.knowledge_core_unification.hkb.content_bound import bounded_search

METHODS={'scalar':(), 'absolute':('abs',), 'relative':('rel',), 'joint_context':('rel','joint','ctx_gap'), 'flat_joint_context':('rel','joint','ctx_gap')}
GRIDS={'score':(.0003,.0008,.0015,.0025,.004,.006,.010,.018,.03,.05,.08,.15),'margin':(.001,.003,.006,.01,.02,.035,.06,.10),'coverage':(.5,.75,1.),'abs':(.0003,.001,.002,.004,.008,.015,.03,1.),'rel':(.05,.12,.20,.35,.50,.70,.90,1.),'joint':(.05,.12,.25,.40,.65,1.),'ctx_gap':(.002,.005,.01,.02,.04,.06)}
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def sha(x):return hashlib.sha256(x).hexdigest()
def collect(split):
 rows=[];stats=[]
 for seed in SPLITS[split]:
  t=time.perf_counter_ns();owner,s,banks,cases,places=make(split,seed);hkb_create=time.perf_counter_ns()-t
  t=time.perf_counter_ns();flat_sets={(p,r):flat(owner,p,r) for p in places for r in ('agent','patient')};flat_build=time.perf_counter_ns()-t
  assert all(b.status=='ready' and set(b.storage)==set(flat_sets[k][0]) for k,b in banks.items())
  g=SearchGeometry(s)
  for n,(p,r,mode,cue,truth) in enumerate(cases):
   rival=places[1-places.index(p)];bank=banks[p,r];rbank=banks[rival,r];fs,support=flat_sets[p,r];fr,_=flat_sets[rival,r]
   assert bank._live() is None and rbank._live() is None
   t=time.perf_counter_ns();f=features(cue,bank.storage,rbank.storage,support);hkb_ns=time.perf_counter_ns()-t
   t=time.perf_counter_ns();direct=features(cue,fs,fr,support);flat_ns=time.perf_counter_ns()-t
   # Scores from independently recovered fields must match direct exact source,
   # not use direct flat to calculate page-geometry features.
   assert f['status']==direct['status']
   if f['status']=='scored':
    # Exact duplicate/tie ranking may vary by roundoff. Canonical tied best is not
    # an accepted result; compare numeric evidence and non-tied candidate only.
    assert f['margin']<=1e-8 or f['best']==direct['best']
    assert all(abs(f[k]-direct[k])<=1e-8 for k in ('score','margin','coverage','abs','rel','joint','ctx_gap')),(seed,n,f,direct)
   res=bounded_search(s,p,'sense',r,'patient' if r=='agent' else 'agent',cue,geometry=g,top_k=16).result
   if f['status']=='scored':assert f['eligible']==res.eligible and abs(f['score']-res.hits[0].distance)<1e-8
   assert not res.execution_permitted
   rows.append(dict(seed=seed,width=width(split,seed),case=n,mode=mode,truth=truth,hkb=f,flat=direct,baseline=res.candidate,hkb_ns=hkb_ns,flat_ns=flat_ns))
  stats.append(dict(seed=seed,width=width(split,seed),hkb_create_ns=hkb_create,flat_build_ns=flat_build,allocation=s.memory.allocation(),source_fields=sum(len(x[0]) for x in flat_sets.values())))
  print(split,seed,len(cases),'PASS',flush=True)
 return dict(rows=rows,stats=stats)
def arrays(rows,method):
 fs=[r['flat' if method.startswith('flat') else 'hkb'] for r in rows]
 valid=np.array([f['status']=='scored' and f.get('margin',0)>1e-8 for f in fs]);good=np.array([f.get('best') is not None and r['truth'] is not None and tuple(f['best'])==tuple(r['truth']) for f,r in zip(fs,rows)])
 vals={k:np.array([f.get(k,-1.) for f in fs]) for k in GRIDS}
 return valid,good,vals,np.array([r['seed'] for r in rows])
def selection(a,p):
 valid,good,vals,seeds=a;acc=valid.copy()
 if not p.get('enabled',True):return np.zeros(len(valid),dtype=bool)
 for k,v in p.items():
  if k=='enabled':continue
  acc &= vals[k]>=v if k in ('margin','coverage','ctx_gap') else vals[k]<=v
 return acc
def metrics(a,p):
 acc=selection(a,p);_,good,_,seeds=a;n=int(acc.sum());right=int((acc&good).sum())
 per={str(seed):dict(accepted=int((acc&(seeds==seed)).sum()),correct=int((acc&good&(seeds==seed)).sum()),wrong=int((acc&~good&(seeds==seed)).sum())) for seed in np.unique(seeds)}
 return dict(accepted=n,correct=right,wrong=n-right,risk=(n-right)/n if n else 0.,worlds=per)
def fit(train,cal,method):
 a,b=arrays(train,method),arrays(cal,method);keys=('score','margin','coverage')+METHODS[method];best=None;admitted=0;checked=0
 # First filter scalar score/margin/coverage; only zero-eligible masks after
 # all constraints qualify. Use vectorized bit tests in the final constraint.
 for values in itertools.product(*(GRIDS[k] for k in keys)):
  p=dict(zip(keys,values));checked+=1
  aa=selection(a,p);bb=selection(b,p)
  if (aa&~a[1]).any() or (bb&~b[1]).any():continue
  an=int(aa.sum());bn=int(bb.sum())
  if min(an,bn)<12 or len(set(a[3][aa]))<len(set(a[3])) or len(set(b[3][bb]))<len(set(b[3])):continue
  admitted+=1
  # Maximize cal correct coverage, then train; stable conservative tie.
  rank=(bn,an,*[p[k] if k in ('margin','coverage','ctx_gap') else -p[k] for k in keys])
  if best is None or rank>best[0]:best=(rank,p)
 p=best[1] if best else {'enabled':False}
 return dict(policy=p,train=metrics(a,p),cal=metrics(b,p),eligible_policies=admitted,checked=checked)
def write(path,obj):Path(path).write_bytes(canonical(obj))
if __name__=='__main__':
 stage=sys.argv[1]
 if stage=='calibrate':
  train=collect('train');write('train.json',train);cal=collect('cal');write('cal.json',cal)
  pp={}
  for m in METHODS:
   pp[m]=fit(train['rows'],cal['rows'],m);print(m,pp[m],flush=True)
  lock=dict(methods=METHODS,grids=GRIDS,split_seeds=SPLITS,policies=pp,train_sha=sha(Path('train.json').read_bytes()),cal_sha=sha(Path('cal.json').read_bytes()),code_manifest=sha(Path('CODE_SHA256').read_bytes()))
  write('policy.json',dict(locked=lock,sha256=sha(canonical(lock))));print('LOCKED',sha(canonical(lock)),flush=True)
 elif stage=='held':
  wrapper=json.loads(Path('policy.json').read_bytes());lock=wrapper['locked'];assert sha(canonical(lock))==wrapper['sha256']
  for filename,key in [('train.json','train_sha'),('cal.json','cal_sha'),('CODE_SHA256','code_manifest')]:assert sha(Path(filename).read_bytes())==lock[key]
  for line in Path('CODE_SHA256').read_text().splitlines():h,f=line.split();assert sha(Path(f).read_bytes())==h
  data=collect('held');write('held.json',data);rows=data['rows'];summ={}
  for method,entry in lock['policies'].items():
   a=arrays(rows,method);p=entry['policy'];ms=metrics(a,p);acc=selection(a,p)
   ms['categories']={kind:dict(total=sum(r['mode']==kind for r in rows),positive=sum(r['mode']==kind and r['truth'] is not None for r in rows),accepted=sum(bool(sel) and r['mode']==kind for r,sel in zip(rows,acc)),wrong=sum(bool(sel) and r['mode']==kind and not bool(g) for r,sel,g in zip(rows,acc,a[1]))) for kind in sorted(set(r['mode'] for r in rows))};ms['errors']=[dict(seed=r['seed'],case=r['case'],mode=r['mode'],features=r['flat' if method.startswith('flat') else 'hkb']) for r,sel,good in zip(rows,acc,a[1]) if sel and not good];summ[method]=ms
  baseline=[r for r in rows if r['baseline'] is not None];right=sum(r['truth'] is not None and r['baseline']==r['truth'] for r in baseline)
  total=dict(rows=len(rows),positive=sum(r['truth'] is not None for r in rows),baseline=dict(accepted=len(baseline),correct=right,wrong=len(baseline)-right),methods=summ,timings={k:float(np.median([r[k] for r in rows])) for k in ('hkb_ns','flat_ns')},stats=data['stats']);write('summary.json',total);print(json.dumps(total,indent=2),flush=True)
 else:raise SystemExit('calibrate or held')
