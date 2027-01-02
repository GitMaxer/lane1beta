import os,itertools,time,json,random,tracemalloc,gc,statistics
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import (PatternVariable,PatternAtom,PatternIntent,PatternBudget,PatternCost,_Meter,_slots)
from .compact_observed_slots import _slots_compact
from .observed_treewidth import TreewidthIntent,read_treewidth_count
from .observed_factorized import FactorizedIntent,read_factorized_patterns
from .observed_cutset import CutsetIntent,read_cutset_count
from .observed_distinct_sources import DistinctSourceIntent
from .observed_source_capacity import qualify_source_capacity
from .test_compact_observed_slots import same_result

CAPS=(512,2048,8192,32768,131072,10000000)
MODE=('generic','compact_depth_one')

def make(c,seed,n,d,regime):
 rng=random.Random(seed);dnames=[tuple(f'{v}{i:03d}' for i in range(n)) for v in ('a','b','c')];kinds=('A','B','C');entities={x:kinds[j] for j,ds in enumerate(dnames) for x in ds};roles=tuple(c.Role(x,kinds[j],kinds[(j+1)%3],(d==1 or regime=='conflict' and j==0)) for j,x in enumerate(('p','q','r')));facts=[]
 for j,role in enumerate(roles):
  left,right=dnames[j],dnames[(j+1)%3]
  for i,x in enumerate(left):
   ys={right[i]}
   while len(ys)<d:ys.add(rng.choice(right))
   if regime=='conflict' and j==1 and i%7==1:ys=set()
   if regime=='conflict' and j==0 and i%5==1:ys.add(right[(i+1)%n])
   for k,y in enumerate(sorted(ys)):
    g=f'g{j}' if i==0 and x[-3:]=='000' and y[-3:]=='000' else f'g{(j+i+k)%7}'
    for scope in ('scope','outside'):
     facts.append(c.Fact(f'{scope}-{j}-{i}-{k}',scope,x,role.name,y,g))
     if regime=='source_rich' and scope=='scope':
      for h in range(3):facts.append(c.Fact(f'{scope}-{j}-{i}-{k}-d{h}',scope,x,role.name,y,f'g{(j+i+k+h+1)%7}'))
 w=c.Map(entities,roles,tuple(facts));i=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],tuple(PatternVariable('x'+str(j),kind,dom) for j,(kind,dom) in enumerate(zip(kinds,dnames))),tuple(PatternAtom('x'+str(j),role.name,'x'+str((j+1)%3),'g0' if regime=='conflict' and j==0 else None) for j,role in enumerate(roles)));return w,i

def oracle(w,i,selected=None):
 # Independent actual isolated typed raw slot inventory + exact triangle
 # compatibility and selected-group matching, no projection/edge producer.
 variables={v.name:v for v in i.variables};chosen=dict(zip(variables,selected)) if selected is not None else None
 slots=[];edges=[];tables=[];groups=[]
 for j,a in enumerate(i.atoms):
  slot_map={};right={chosen[a.right]} if chosen is not None else set(variables[a.right].subjects)
  for x in (chosen[a.left],) if chosen is not None else variables[a.left].subjects:
   raw=w.lookup(i.context,x,a.role);r=w.schema[a.role];objects={f.obj for f in raw};multi=not r.functional and len(objects)>1
   matching=[f for f in raw if a.source_group is None or f.source==a.source_group];eligible=[f for f in matching if f.obj in right]
   if r.functional and len(objects)>1:status='functional_conflict';eligible=[]
   elif not raw:status='open_world_missing'
   elif i.strict_singleton and multi:status='ambiguous_nonfunctional_slot';eligible=[]
   elif not matching:status='requested_source_absent'
   elif not eligible:status='observed_outside_declared_pair_domain'
   else:status='observed_multi_branch' if multi else 'observed'
   slots.append((j,x,status,tuple(f.key for f in raw),tuple(f.key for f in eligible),multi))
   edges.extend((f.key,f.subject,f.role,f.obj,f.scope,f.source,w.version,1,'observation',r.functional,i.scope_version) for f in raw)
   slot_map[x]=set(f.obj for f in eligible)
   if selected is not None:groups.append(set(f.source for f in eligible))
  tables.append(slot_map)
 if selected is None:
  count=sum(1 for x,ys in tables[0].items() for y in ys for z in tables[1].get(y,()) if x in tables[2].get(z,()))
  return count,tuple(slots),tuple(edges)
 if not all(groups):cap=None
 else:
  cap=max(len([x for x in combo if x is not None]) for combo in itertools.product(*(tuple(g)+(None,) for g in groups)) if len(set(x for x in combo if x is not None))==len([x for x in combo if x is not None]))
 return cap,tuple(slots),tuple(edges)

def clean(x):return getattr(x,'count_independently_verified',False) or getattr(x,'count_verified',False) or getattr(x,'complete_count',False) or getattr(x,'qualified',False) or getattr(x,'current_edges',())!=()

def compare_oracle(r,want,source):
 # All successful count statuses expose exact count and complete slots/edges.
 count,slots,edges=want
 if source:
  if not r.qualified:return False
  assert r.capacity==count,(r.capacity,count,r.status)
 else:
  if r.pattern_count is None:return False
  assert r.pattern_count==count,(r.pattern_count,count,r.status)
 assert tuple(tuple(vars(x).values()) for x in r.slots)==slots
 assert tuple(tuple(vars(x).values()) for x in r.current_edges)==edges
 return True if source else r.selection_independently_verified

def peak(fn):
 gc.collect();tracemalloc.start();base=tracemalloc.get_traced_memory()[0];x=fn();_,p=tracemalloc.get_traced_memory();tracemalloc.stop();return p-base

def measure(fn):
 t=time.perf_counter_ns();value=fn();return value,(time.perf_counter_ns()-t)/1e6

def run(c,b):
 records=[]
 for cohort,prefix in (('CAL',881000),('HELD',951000)):
  for nidx,(n,d,regime) in enumerate(itertools.product((8,32,64,128),(1,4,8),('clean','source_rich','conflict'))):
   w,i=make(c,prefix+nidx,n,d,regime);names=tuple(v.name for v in i.variables);sel=tuple(v.subjects[0] for v in i.variables);q=DistinctSourceIntent(i,sel)
   requests=(('width2',read_treewidth_count,TreewidthIntent(i,names,selected_assignments=(sel,)),dict(method='bucket'),False),('factorized',read_factorized_patterns,FactorizedIntent(i,('x0','x1'),selected_assignments=(sel,)),dict(method='separator_adaptive',qualification='support_keys'),False),('grouped',read_cutset_count,CutsetIntent(i,('x0',),('x1','x2'),selected_assignments=(sel,)),dict(method='condition_grouped'),False),('source_capacity',qualify_source_capacity,q,dict(method='kuhn_free_first'),True))
   want_full=oracle(w,i);want_source=oracle(w,i,sel)
   intake={}
   for m,fn in zip(MODE,(_slots,_slots_compact)):
    budget=PatternBudget(max_rows=32768,max_rows_per_slot=1024)
    def run_intake():
     meter=_Meter(10000000);z=fn(b,w,i,budget,meter);return z,meter.work
    x,ms=measure(run_intake);intake[m]=dict(work=x[1],ms=ms,edges=sum(len(v.edges) for v in x[0][0]),slots=sum(len(v.slots) for v in x[0][0]))
    if cohort=='HELD' and n>=64:intake[m]['peak_bytes']=peak(run_intake)
   for label,fn,request,options,source in requests:
    row=dict(cohort=cohort,n=n,degree=d,regime=regime,owner_records=len(w.facts),label=label,intake=intake,oracle=want_source[0] if source else want_full[0],methods={});full=[]
    for mode in MODE:
     arms=[]
     for cap in CAPS:
      x,ms=measure(lambda:fn(b,w,request,budget=cap,slot_intake=mode,**options));assert x.work_units<=cap
      ok=compare_oracle(x,want_source if source else want_full,source)
      if not ok and (source or x.pattern_count is None):assert not x.current_edges and not x.slots,(label,x.status)
      arms.append(dict(cap=cap,status=x.status,qualified=bool(ok),work=x.work_units,ms=ms))
     row['methods'][mode]=arms;full.append(x)
     if cohort=='HELD' and n>=64 and label=='width2':
      row[mode+'_peak_bytes']=peak(lambda:fn(b,w,request,budget=10000000,slot_intake=mode,**options))
    if all(row['methods'][m][-1]['qualified'] for m in MODE):assert same_result(*full),(label,regime,n,d)
    if cohort=='HELD' and n>=64:
     elapsed={m:[] for m in MODE}
     for rep in range(3):
      for mode in MODE if rep%2==0 else MODE[::-1]:
       _,ms=measure(lambda:fn(b,w,request,budget=10000000,slot_intake=mode,**options));elapsed[mode].append(ms)
     row['median_full_ms']={m:statistics.median(v) for m,v in elapsed.items()}
    records.append(row)
   if nidx%6==5:print(cohort,nidx+1,flush=True)
 return records
if __name__=='__main__':
 c=load_core(os.environ['GOA_HKB_ULTIMATE_CORE']);b=bind_hkb_read(c.read);r=run(c,b);open(os.environ['COMPACT_SLOT_METRICS'],'w').write(json.dumps(r,indent=2));print('panels',len(r))
