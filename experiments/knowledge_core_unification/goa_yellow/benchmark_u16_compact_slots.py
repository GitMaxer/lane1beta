"""Pinned original U16 typed observed scope transfer, no new geometry."""
import argparse,json,itertools
from .benchmark_u16_context_transfer import load_reference,collect_reference
from .benchmark_u16_local_scale import LocalProbe
from .benchmark_compact_observed_slots import MODE,CAPS
from .hkb_direct import bind_hkb_read
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget,_Meter,_slots
from .observed_treewidth import TreewidthIntent,read_treewidth_count
from .observed_distinct_sources import DistinctSourceIntent
from .observed_source_capacity import qualify_source_capacity
from .compact_observed_slots import _slots_compact
from .extraction import EdgeRef
from .test_compact_observed_slots import same_result

class IntakeProbe(LocalProbe):
 def profile(self,frame,event,arg):
  super().profile(frame,event,arg)
  if event=='call' and frame.f_code is EdgeRef.__init__.__code__:self.calls['EdgeRef_init']+=1

def oracle(w,i,selected=None):
 vs={v.name:v for v in i.variables};idx={v.name:j for j,v in enumerate(i.variables)};fixed=dict(zip(vs,selected)) if selected is not None else None;tables=[];slots=[];edges=[];groups=[]
 for n,a in enumerate(i.atoms):
  pairs=set();right={fixed[a.right]} if fixed is not None else set(vs[a.right].subjects)
  for x in (fixed[a.left],) if fixed is not None else vs[a.left].subjects:
   raw=w.lookup(i.context,x,a.role);r=w.schema[a.role];objs={f.obj for f in raw};multi=not r.functional and len(objs)>1
   source=[f for f in raw if a.source_group is None or f.source==a.source_group];eligible=[f for f in source if f.obj in right]
   if len(objs)>1 and r.functional:status='functional_conflict';eligible=[]
   elif not raw:status='open_world_missing'
   elif multi and i.strict_singleton:status='ambiguous_nonfunctional_slot';eligible=[]
   elif not source:status='requested_source_absent'
   elif not eligible:status='observed_outside_declared_pair_domain'
   else:status='observed_multi_branch' if multi else 'observed'
   pairs.update((x,f.obj) for f in eligible);slots.append((n,x,status,tuple(f.key for f in raw),tuple(f.key for f in eligible),multi))
   edges.extend((f.key,f.subject,f.role,f.obj,f.scope,f.source,w.version,1,'observation',r.functional,i.scope_version) for f in raw)
   if selected is not None:groups.append(set(f.source for f in eligible))
  tables.append(pairs)
 if selected is not None:
  count=None if not all(groups) else max(len([x for x in t if x is not None]) for t in itertools.product(*(tuple(g)+(None,) for g in groups)) if len(set(x for x in t if x is not None))==len([x for x in t if x is not None]))
 else:
  count=sum(1 for t in itertools.product(*(v.subjects for v in i.variables)) if all((t[idx[a.left]],t[idx[a.right]]) in pairs for a,pairs in zip(i.atoms,tables)))
 return count,tuple(slots),tuple(edges)

def check(r,truth,source):
 if source:
  if not r.qualified:return False
  assert r.capacity==truth[0]
 else:
  if not r.count_independently_verified:return False
  assert r.pattern_count==truth[0]
 assert tuple(tuple(vars(s).values()) for s in r.slots)==truth[1]
 assert tuple(tuple(vars(e).values()) for e in r.current_edges)==truth[2]
 return True

def run(root,manifest):
 c,t,bench,w,pins=load_reference(root,manifest);b=bind_hkb_read(c.read);maps,inv,visible,audit,vocab=collect_reference(c,t,bench);records=[];probes=[];profile_families=set()
 for entry in maps.values():
  world=entry['world'];family=entry['family']
  for scope in world.scope_versions:
   if family=='chess':
    ds=tuple(tuple(x for x,k in world.entities.items() if k==kind) for kind in ('роль','предмет','материал'));variables=tuple(PatternVariable('x'+str(i),kind,x) for i,(kind,x) in enumerate(zip(('роль','предмет','материал'),ds)));atoms=(PatternAtom('x0','замена','x1'),PatternAtom('x1','состав','x2'),PatternAtom('x0','материал_фигуры','x2'))
   else:
    ds=tuple(vocab[scope]);variables=tuple(PatternVariable('x'+str(i),'node',ds) for i in range(3));atoms=(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x0','h','x2'))
   i=PatternIntent('caller',world.version,scope,world.scope_versions[scope],variables,atoms);sel=tuple(v.subjects[0] for v in i.variables)
   if family not in profile_families:
    profile_families.add(family);pair={}
    for m,fn in zip(MODE,(_slots,_slots_compact)):
     meter=_Meter(10000000)
     with IntakeProbe(world,c) as probe:z=fn(b,world,i,PatternBudget(),meter)
     summary=probe.summary();edges=sum(len(v.edges) for v in z[0]);slots=sum(len(v.slots) for v in z[0]);assert probe.calls['lookup']==2*slots;assert summary['mapping_gets']['records']==2*edges;assert summary['rows_returned']==2*edges;assert not summary['global_fact_loads'] and not summary['global_mapping_non_get_calls'] and not summary['Map_dump_calls'] and not summary['Map_construction_calls'];assert probe.calls['EdgeRef_init']==edges*(2 if m=='generic' else 1)
     pair[m]=dict(summary,EdgeRef_init=probe.calls['EdgeRef_init'],work=meter.work,edge_count=edges,slot_count=slots)
    probes.append(dict(family=family,scope=scope,methods=pair))
   for source in (False,True):
    req=DistinctSourceIntent(i,sel) if source else TreewidthIntent(i,tuple(v.name for v in i.variables));fn=qualify_source_capacity if source else read_treewidth_count;method='kuhn_free_first' if source else 'bucket';truth=oracle(world,i,sel if source else None);row=dict(family=family,scope=scope,labels=entry['labels'],generation=world.version,owner_records=len(world.facts),source=source,oracle=truth[0],methods={});full=[]
    for m in MODE:
     outcomes=[]
     for cap in CAPS:
      z=fn(b,world,req,budget=cap,method=method,slot_intake=m);assert z.work_units<=cap;ok=check(z,truth,source)
      if not ok:assert not z.current_edges and not z.slots
      outcomes.append(dict(cap=cap,status=z.status,qualified=ok,work=z.work_units))
     full.append(z);row['methods'][m]=outcomes
    if all(row['methods'][m][-1]['qualified'] for m in MODE):assert same_result(*full)
    records.append(row)
 return dict(source_pins=pins,authored_maps=len(maps),panels=records,actual_profile_probes=probes)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);a=p.parse_args();rows=run(a.root,a.manifest);open(a.output,'w').write(json.dumps(rows,ensure_ascii=False,indent=2));print('panels',len(rows['panels']))
