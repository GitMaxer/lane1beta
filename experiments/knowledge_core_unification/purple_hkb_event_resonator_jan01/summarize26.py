import json,pathlib,statistics,collections
P=pathlib.Path('.')
def load(p):return json.loads(P.joinpath(p).read_bytes())
def med(xs):return statistics.median(xs) if xs else None
R=[r|dict(seed=w['meta']['seed']) for p in sorted(P.glob('world-*.json')) for w in [load(p)] for r in w['rows']]
S=load('strong-original.json');pg=load('pages.json');fr=[load(p) for p in sorted(P.glob('strong-fresh-*.json'))]
methods=[]
for name in sorted(set(x['method'] for r in R for x in r['methods'])):
 x=[(r,y) for r in R for y in r['methods'] if y['method']==name]
 z=dict(method=name,n=len(x),top=sum(y['exact_top'] for r,y in x),cert=sum(y['certified'] for r,y in x),correct=sum(y['correct'] for r,y in x),false=sum(y['false'] for r,y in x),unsafe=sum(y['unsafe_local_unique'] for r,y in x),median_ns=med([y['ns'] for r,y in x]),median_work_ratio=med([y['cost']['comparisons']/r['flat_cost']['comparisons'] for r,y in x]),cycles=sum(y['cost'].get('cycles',0) for r,y in x),caps=sum(y['cost'].get('capped',0) for r,y in x),converged=sum(y['cost'].get('converged',0) for r,y in x),starts=sum(y['cost'].get('starts',0) for r,y in x),per_world={str(seed):dict(cert=sum(y['certified'] for r,y in x if r['seed']==seed),unsafe=sum(y['unsafe_local_unique'] for r,y in x if r['seed']==seed)) for seed in sorted(set(r['seed'] for r,y in x))})
 methods.append(z)
meta=[load(p) for p in sorted(P.glob('meta-*.json'))]
orig=dict(n=len(R),exact_correct=sum(r['exact_correct'] for r in R),exact_false=sum(r['exact_false'] for r in R),exact_top2_parity=len(S),flat_median_ns=med([r['flat_ns'] for r in R]),bound_median_ns=med([r['bound_ns'] for r in R]),factored_median_ns=med([r['ns'] for r in S]),prepare_median_ns=med([r['prepare_ns'] for r in R]),proof_median_ns=med([r['proof_ns'] for r in R if r['proof_ns'] is not None]),bound_coord_ratio=med([r['bound_cost']['coords']/r['flat_cost']['coords'] for r in R if r['flat_cost']['coords']]),heaps={k:med([r['heap'][k] for r in R if r['heap'] is not None]) for k in ('flat','bound','event4','beam4')}|{'factored':med([r['heap'] for r in S if r['heap'] is not None])},per_kind={k:dict(n=sum(r['kind']==k for r in R),correct=sum(r['exact_correct'] for r in R if r['kind']==k),false=sum(r['exact_false'] for r in R if r['kind']==k),status=dict(collections.Counter(r['flat']['status'] for r in R if r['kind']==k))) for k in sorted(set(r['kind'] for r in R))},metas=meta,methods=methods)
fresh=[]
for w in fr:
 r=w['rows'];z=dict(meta=w['meta'],n=len(r),exact_correct=sum(x['flat']['status']=='candidate_only' and len(x['truth'])==1 and x['flat']['top']==x['truth'][0] for x in r),exact_false=sum(x['flat']['status']=='candidate_only' and not(len(x['truth'])==1 and x['flat']['top']==x['truth'][0]) for x in r),flat_median_ns=med([x['flat_ns'] for x in r]),factored_median_ns=med([x['factored_ns'] for x in r]),bound_median_ns=med([x['bound_ns'] for x in r]),prep_median_ns=med([x['prep_ns'] for x in r]),methods={name:dict(cert=sum(m['candidate'] for x in r for m in x['methods'] if m['method']==name),top=sum(m['exact_top'] for x in r for m in x['methods'] if m['method']==name),unsafe=sum(m['unsafe'] for x in r for m in x['methods'] if m['method']==name),median_ns=med([m['ns'] for x in r for m in x['methods'] if m['method']==name])) for name in ('event-2','event-4','beam-2','beam-4')})
 fresh.append(z)
pages=[]
for name in ('event','omp','lstsq','cached_dual'):
 for l in ('cold_actual','revision_1','revision_2','detached_noise'):
  x=[a for w in pg for a in w['arms'] if a['arm']==name and a['label']==l]
  pages.append(dict(arm=name,label=l,verified=sum(a['verified'] for a in x),n=len(x),median_ns=med([a['ns'] for a in x]),median_peak=med([a['peak'] for a in x]),median_verify_ns=med([a['verify_ns'] for a in x]),median_events=med([a['result']['events'] for a in x]),statuses=dict(collections.Counter(a['result']['status'] for a in x))))
P.joinpath('aggregate.json').write_text(json.dumps(dict(original=orig,fresh=fresh,pages=pages),sort_keys=True,indent=2)+'\n')
for k in ('flat_median_ns','bound_median_ns','factored_median_ns','prepare_median_ns','proof_median_ns','bound_coord_ratio','heaps'): print(k,orig[k])
for a in methods:print(a)
for a in fresh:print('fresh',a)
for a in pages:print('page',a)
