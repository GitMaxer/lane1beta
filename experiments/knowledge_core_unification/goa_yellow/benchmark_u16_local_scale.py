"""Actual externally pinned U16 scale audit, fixed local query footprints.

No synthetic worlds or geometry. All authored size/seed settings unchanged.
Original Map construction/author learning and local GOA work measured
separately. Read-only instrumentation via Python profile/opcode trace, no
replacement/monkeypatch of actual Map, index, lookup or records.
"""
import argparse,json,sys,dis,hashlib
from pathlib import Path
from collections import Counter,deque
from dataclasses import replace
from statistics import median
from time import perf_counter_ns
from .benchmark_u16_context_transfer import load_reference,verify_pins,PIN
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .extraction import GraphRequest,ExtractionBudget,extract_view,verify_current_view,_edge
from .path_extraction import PathPlan,PathSpec,extract_path_view
from .linear_path_extraction import extract_linear_view
from .path_plan_verify import verify_path_plan

OWNER='u16-fixed-local-scale'
BASE=ExtractionBudget(max_candidates=0,max_seeds=4,max_roles=8,max_role_checks=4096,
                      max_lookups=4096,max_rows=4096,max_edges=4096,max_nodes=1024)
ATTRS=('facts','records','index','entities','schema','scope_versions')
CAPS=(32,64,128,256,512,100000)
# Instrumentation-only immutable bytecode metadata cache, no HKB data.
_DIS_CACHE={}

class LocalProbe:
    """Observe actual immutable object methods/lookup counts without changes."""
    def __init__(self,world,core):
        self.world=world;self.core=core;self.maps={id(getattr(world,n)):n for n in ATTRS if n!='facts'}
        self.mapping_refs={n:getattr(world,n) for n in ATTRS if n!='facts'}
        self.calls=Counter();self.map_methods=Counter();self.attrs=Counter();self.attr_patterns=Counter()
        self.slots=[];self.row_ids=[];self.rows_returned=0;self.max_slot_rows=0;self.dis_cache=_DIS_CACHE
        self.lookup_code=type(world).lookup.__code__;self.edge_code=_edge.__code__
        self.forbidden_codes={type(world).__post_init__.__code__:'Map.__post_init__',type(world).dump.__code__:'Map.dump',core.digest.__code__:'core.digest'}
    def profile(self,frame,event,arg):
        code=frame.f_code
        if event=='call':
            if code is self.lookup_code:
                assert frame.f_locals['self'] is self.world
                self.calls['lookup']+=1;self.slots.append((frame.f_locals['scope'],frame.f_locals['subject'],frame.f_locals['role']))
            elif code is self.edge_code:
                self.calls['edge_validation']+=1;row=frame.f_locals['row'];self.row_ids.append((row.scope,row.key))
            elif code in self.forbidden_codes:self.calls[self.forbidden_codes[code]]+=1
        elif event=='return' and code is self.lookup_code:
            assert type(arg)is tuple
            self.rows_returned+=len(arg);self.max_slot_rows=max(self.max_slot_rows,len(arg))
        elif event=='c_call':
            obj=getattr(arg,'__self__',None);name=self.maps.get(id(obj))
            if name is not None and obj is self.mapping_refs[name]:
                self.map_methods[name,getattr(arg,'__name__','?')]+=1
    def trace(self,frame,event,arg):
        code=frame.f_code;mod=frame.f_globals.get('__name__','')
        if event=='call':
            if not (mod.startswith(__package__+'.') or mod=='hkb.core'):return None
            frame.f_trace_lines=False;frame.f_trace_opcodes=True;return self.trace
        if event=='opcode':
            if code not in self.dis_cache:
                seq=tuple(dis.get_instructions(code));self.dis_cache[code]={x.offset:(x,seq[j+1] if j+1<len(seq) else None) for j,x in enumerate(seq)}
            pair=self.dis_cache[code].get(frame.f_lasti)
            if pair:
                op,nxt=pair
                if op.opname in ('LOAD_ATTR','LOAD_METHOD') and op.argval in ATTRS:
                    where='core' if mod=='hkb.core' else 'goa'
                    self.attrs[where,op.argval]+=1
                    self.attr_patterns[where,op.argval,nxt.opname if nxt else '?',str(nxt.argval) if nxt else '?']+=1
        return self.trace
    def __enter__(self):
        self.old_trace=sys.gettrace();self.old_profile=sys.getprofile()
        # CPython 3.12 enables opcode events only if an active frame's
        # f_trace_opcodes flag is set before installing the trace function.
        self.trigger=sys._getframe(1);self.old_opcode_flag=self.trigger.f_trace_opcodes
        self.trigger.f_trace_opcodes=True
        sys.setprofile(self.profile);sys.settrace(self.trace);return self
    def __exit__(self,*args):
        sys.settrace(self.old_trace);sys.setprofile(self.old_profile);self.trigger.f_trace_opcodes=self.old_opcode_flag
    def validate(self,lookups,rows,scope,oracle):
        assert self.calls['lookup']==lookups,(self.calls,lookups)
        assert self.calls['edge_validation']==rows,(self.calls,rows)
        assert self.map_methods['index','get']==lookups
        assert self.map_methods['records','get']==rows
        assert self.rows_returned>=rows
        allowed_slots={(scope,s,r) for s,r in oracle}
        allowed_rows={(scope,r[0]) for v in oracle.values() for r in v[2]}
        assert set(self.slots)<=allowed_slots and set(self.row_ids)<=allowed_rows
        assert not any(self.calls[x] for x in ('Map.__post_init__','Map.dump','core.digest'))
        assert not self.attrs['goa','facts'] and not self.attrs['core','facts']
        assert not self.attrs['goa','index']
        assert all(method=='get' for (_,method),n in self.map_methods.items() if n)
        # Exact executed map attribute/get correspondence, no load supporting
        # records/index/entities/schema/scope enumeration/copy in these runs.
        for n in ('records','index','entities','schema','scope_versions'):
            assert self.attrs['goa',n]+self.attrs['core',n]==self.map_methods[n,'get'],(n,self.attrs,self.map_methods)
        assert all(op in ('LOAD_ATTR','LOAD_METHOD') and value=='get'
                   for (_,attr,op,value),n in self.attr_patterns.items() if n and attr!='facts'),self.attr_patterns
    def summary(self):
        return dict(lookup_calls=self.calls['lookup'],rows_returned=self.rows_returned,max_slot_rows=self.max_slot_rows,
            edge_record_checks=self.calls['edge_validation'],mapping_gets={n:self.map_methods[n,'get'] for n in self.mapping_refs},
            attr_loads={'|'.join(k):v for k,v in self.attrs.items()},attr_access_patterns={'|'.join(k):v for k,v in self.attr_patterns.items()},
            global_fact_loads=self.attrs['goa','facts']+self.attrs['core','facts'],global_mapping_non_get_calls=sum(n for (k,m),n in self.map_methods.items() if m!='get'),
            Map_dump_calls=self.calls['Map.dump'],Map_construction_calls=self.calls['Map.__post_init__'],core_digest_calls=self.calls['core.digest'])

def actual_slot(w,scope,subject,role):
    rs=w.lookup(scope,subject,role);schema=w.schema[role]
    status='missing' if not rs else 'conflict' if schema.functional and len({r.obj for r in rs})>1 else 'observed'
    return schema.functional,status,tuple((r.key,r.subject,r.role,r.obj,r.scope,r.source) for r in rs)

def bfs_oracle(w,q):
    requested={};seen=set(q.subjects);queue=deque((s,0) for s in q.subjects)
    while queue:
        s,d=queue.popleft()
        if d>=q.depth:continue
        for role in q.roles:
            if w.entities[s]!=w.schema[role].domain:continue
            val=actual_slot(w,q.context,s,role);requested[s,role]=val
            for _,_,_,obj,_,_ in val[2]:
                if obj not in seen:seen.add(obj);queue.append((obj,d+1))
    return requested

def path_oracle(w,p):
    requested={}
    def read(subject,role):
        k=subject,role
        if k not in requested:requested[k]=actual_slot(w,p.context,subject,role)
        return requested[k]
    head=read(p.subject,p.head)
    if head[1]!='conflict':
        for path in p.paths:
            if path.guard:
                g=read(p.subject,path.guard[0])
                if g[1]!='observed' or not any(r[3]==path.guard[1] for r in g[2]):continue
            frontier=(p.subject,)
            for role in path.chain:
                nxt={}
                for s in frontier:
                    val=read(s,role)
                    if val[1]=='observed':
                        for r in val[2]:nxt[r[3]]=None
                frontier=tuple(nxt)
    return requested

def check_view(w,view,scope,oracle,complete):
    assert (view.owner,view.generation,view.context,view.scope_version)==(OWNER,w.version,scope,w.scope_versions[scope])
    edges={e.id:e for e in view.edges};assert len(edges)==len(view.edges)
    seen={};referenced=set()
    for s in view.slots:
        k=s.subject,s.predicate;assert k in oracle and k not in seen;seen[k]=s
        truth=oracle[k]
        if s.status=='truncated':assert not s.edge_ids;continue
        refs=tuple(edges[i] for i in s.edge_ids)
        assert not referenced.intersection(s.edge_ids);referenced.update(s.edge_ids)
        assert (s.functional,s.status,tuple((e.id,e.subject,e.predicate,e.object,e.context,e.source) for e in refs))==truth
        assert all(e.version==w.version and e.scope_version==w.scope_versions[view.context] for e in refs)
    assert referenced==set(edges)
    if complete:
        assert set(seen)==set(oracle) and not any(s.status=='truncated' for s in seen.values())
        assert len(edges)==sum(len(v[2]) for v in oracle.values())

def run_graph(w,q,cap,dispatch):
    req=replace(q,domain_dispatch=dispatch)
    ec=replace(BASE,max_work_units=cap)
    view=extract_view(w,req,ec,owner=OWNER);work=view.cost.work_units
    v=verify_current_view(w,view,replace(BASE,max_work_units=cap-work),owner=OWNER)
    total=work+v.work_units
    return dict(view=view,complete=view.complete and v.ok,work=total,extraction_work=work,verification_work=v.work_units,
        lookups=view.cost.lookups+v.lookups,rows=view.cost.rows_inspected+v.rows_inspected,verified=v.ok)

def run_path(w,p,laws,cap,linear):
    mode=extract_linear_view if linear else extract_path_view
    r=mode(w,p,replace(BASE,max_work_units=cap),owner=OWNER);work=r.work_units
    v=verify_path_plan(w,p,r,replace(BASE,max_work_units=cap-work),owner=OWNER,expected_plan_digest=p.digest,expected_laws=laws)
    return dict(view=r.view,complete=r.complete and v.ok and v.independently_closed,work=work+v.work_units,
        extraction_work=work,verification_work=v.work_units,lookups=r.view.cost.lookups+v.current_view.lookups,
        rows=r.view.cost.rows_inspected+v.current_view.rows_inspected,verified=v.ok)

def construct_measure(core,world,reps=3):
    rebuild=[];version=[];scope_times=[];global_times=[];dump_times=[]
    for _ in range(reps):
        t=perf_counter_ns();same=core.Map(world.entities,world.roles,world.facts);rebuild.append(perf_counter_ns()-t)
        assert same.version==world.version and same.scope_versions==world.scope_versions and len(same.index)==len(world.index)
        t=perf_counter_ns();h=core.digest(world.dump());version.append(perf_counter_ns()-t);assert h==world.version
    # Inclusive original digest/dump timing during same-content reconstruction,
    # separate profiled descriptive sample (not subtracted as exact index cost).
    starts={};times=Counter();counts=Counter()
    def observer(frame,event,arg):
        code=frame.f_code
        if code is core.digest.__code__:
            if event=='call':
                kind='global_digest' if isinstance(frame.f_locals['record'],dict) else 'scope_digest';starts[id(frame)]=(kind,perf_counter_ns())
            elif event=='return':
                kind,t=starts.pop(id(frame));times[kind]+=perf_counter_ns()-t;counts[kind]+=1
        elif code is core.Map.dump.__code__:
            if event=='call':starts[id(frame)]=('global_dump',perf_counter_ns())
            elif event=='return':
                kind,t=starts.pop(id(frame));times[kind]+=perf_counter_ns()-t;counts[kind]+=1
    old=sys.getprofile();sys.setprofile(observer)
    try:same=core.Map(world.entities,world.roles,world.facts)
    finally:sys.setprofile(old)
    assert same.version==world.version and counts['scope_digest']==len(world.scope_versions) and counts['global_digest']==1
    return dict(rebuild_median_ns=median(rebuild),global_dump_digest_median_ns=median(version),
                profiled_scope_digest_calls=counts['scope_digest'],profiled_scope_digest_total_ns=times['scope_digest'],
                profiled_global_digest_ns=times['global_digest'],profiled_global_dump_ns=times['global_dump'])

def bare_lookup_timing(w,scope,oracle,reps=5,rounds=256):
    keys=tuple(oracle);times=[]
    if not keys:return 0
    for _ in range(reps):
        t=perf_counter_ns()
        for j in range(rounds):
            for s,r in keys:w.lookup(scope,s,r)
        times.append((perf_counter_ns()-t)/(rounds*len(keys)))
    return median(times)

def local_footprint(oracle):
    return tuple(sorted((k,v) for k,v in oracle.items()))

def main_run(root,pins):
    core,tests,bench,worlds,count=load_reference(root,pins);binding=bind_hkb_read(core.read)
    sizes=tuple(bench.SIZES);seeds=tuple(bench.SEEDS);rows=[];worlds_out=[];invariant={};trace_checks=0;oracle_checks=0
    for seed in seeds:
        for size in sizes:
            t=perf_counter_ns();split=worlds.generate(size,seed);gen_ns=perf_counter_ns()-t;w=split.visible
            assert type(w)is binding.map_type
            construction=construct_measure(core,w)
            t=perf_counter_ns();laws=tuple(choice.law for choice in bench.learn(split,seed));learn_ns=perf_counter_ns()-t
            assert all(laws)
            scopes=tuple(split.vocab);fit=split.vocab[scopes[0]];held=split.vocab[scopes[2]]
            roles=tuple(r.name for r in w.roles)
            qfit=GraphRequest(OWNER,w.version,scopes[0],roles,subjects=tuple(fit[:4]),expected_scope_version=w.scope_versions[scopes[0]])
            qheld=GraphRequest(OWNER,w.version,scopes[2],roles,subjects=tuple(held[:4]),expected_scope_version=w.scope_versions[scopes[2]])
            qdepth=replace(qheld,subjects=(held[0],),depth=2)
            day=next(s for s in held if w.lookup(scopes[2],s,'mode')[0].obj==laws[0].guard[1])
            single=PathPlan(OWNER,w.version,scopes[2],day,laws[0].head,(PathSpec.from_hkb(laws[0]),),w.scope_versions[scopes[2]])
            both=replace(single,paths=tuple(PathSpec.from_hkb(l) for l in laws))
            scenarios=(('fit_slots',qfit,None,('static','dispatch')),('held_slots',qheld,None,('static','dispatch')),
                ('held_depth2',qdepth,None,('static','dispatch')),('declared_single_path',single,(laws[0],),('trie','linear')),
                ('declared_two_paths',both,laws,('trie',)))
            worldrow=dict(seed=seed,authored_total=size,visible_facts=len(w.facts),hidden_count=len(split.hidden),index_slots=len(w.index),
                records=len(w.records),entities=len(w.entities),scopes=len(w.scope_versions),generation=w.version,author_generate_ns=gen_ns,
                author_learn_ns=learn_ns,learned_paths=[list(l.path) for l in laws],learned_guards=[l.guard for l in laws],**construction)
            worlds_out.append(worldrow)
            for name,q,declared,methods in scenarios:
                oracle=bfs_oracle(w,q) if declared is None else path_oracle(w,q);foot=local_footprint(oracle);oracle_checks+=1
                scope=q.context;pin=w.scope_versions[scope]
                invariant_key=(seed,name)
                same_local=(foot,pin,tuple((l.path,l.guard,l.sources,l.fit_versions) for l in declared) if declared else ())
                if invariant_key not in invariant:invariant[invariant_key]=same_local
                equal_local=same_local==invariant[invariant_key]
                # Bare actual index pass over precisely the declared oracle
                # footprint, no independent current closure/record proof.
                with LocalProbe(w,core) as bare:
                    raw=tuple(w.lookup(scope,s,r) for s,r in oracle)
                bare.validate(len(oracle),0,scope,oracle)
                assert tuple(len(x) for x in raw)==tuple(len(v[2]) for v in oracle.values())
                lookup_ns=bare_lookup_timing(w,scope,oracle)
                for method in methods:
                    def invoke(cap):
                        return run_graph(w,q,cap,method=='dispatch') if declared is None else run_path(w,q,declared,cap,method=='linear')
                    for cap in CAPS:
                        with LocalProbe(w,core) as probe:out=invoke(cap)
                        probe.validate(out['lookups'],out['rows'],scope,oracle);trace_checks+=1
                        assert out['work']<=cap
                        check_view(w,out['view'],scope,oracle,out['complete'])
                        if cap==CAPS[-1]:assert out['complete'],(size,seed,name,method,out)
                        if cap==CAPS[-1]:
                            timings=[]
                            for _ in range(9):
                                t=perf_counter_ns();r=invoke(cap);timings.append(perf_counter_ns()-t)
                                assert r['complete'] and r['work']==out['work']
                            wall=median(timings)
                        else:wall=None
                        rows.append(dict(size=size,seed=seed,scenario=name,method=method,cap=cap,complete=int(out['complete']),
                            oracle_slots=len(oracle),oracle_rows=sum(len(v[2]) for v in oracle.values()),local_footprint_equal_baseline=equal_local,
                            work=out['work'],extraction_work=out['extraction_work'],verification_work=out['verification_work'],
                            measured_median_ns=wall,bare_index_lookup_median_ns=lookup_ns,bare_index_lookup_calls=bare.calls['lookup'],
                            bare_index_rows_returned=bare.rows_returned,bare_index_record_checks=bare.calls['edge_validation'],**probe.summary()))
            assert w.version==worldrow['generation']
    summary=[]
    for size in sizes:
        for scenario in tuple(s[0] for s in scenarios):
            for method in ('static','dispatch','trie','linear'):
                sub=[r for r in rows if r['size']==size and r['scenario']==scenario and r['method']==method and r['cap']==CAPS[-1]]
                if not sub:continue
                summary.append(dict(size=size,scenario=scenario,method=method,n=len(sub),complete=sum(r['complete'] for r in sub),
                    median_work=median(r['work'] for r in sub),median_lookups=median(r['lookup_calls'] for r in sub),
                    median_rows=median(r['edge_record_checks'] for r in sub),median_ns=median(r['measured_median_ns'] for r in sub),
                    median_bare_lookup_ns=median(r['bare_index_lookup_median_ns'] for r in sub)))
    verify_pins(Path(root).resolve(),pins)
    modules=('hkb_direct','extraction','path_extraction','linear_path_extraction','path_plan_verify')
    import importlib
    operator_pins={x:hashlib.sha256(Path(importlib.import_module(__package__+'.'+x).__file__).read_bytes()).hexdigest() for x in modules}
    return dict(reference_commit=PIN,source_files_pinned=count,hkb_core_sha256=PINNED_CORE_SHA256,goa_operator_source_sha256=operator_pins,
        author_sizes=sizes,author_seeds=seeds,actual_worlds=len(worlds_out),independent_local_oracles=oracle_checks,instrumented_equal_budget_checks=trace_checks,instrumented_bare_index_controls=oracle_checks,
        global_fact_loads=sum(r['global_fact_loads'] for r in rows),global_mapping_non_get_calls=sum(r['global_mapping_non_get_calls'] for r in rows),
        global_dump_calls=sum(r['Map_dump_calls'] for r in rows),global_construction_calls=sum(r['Map_construction_calls'] for r in rows),
        local_footprint_mismatches=sum(not r['local_footprint_equal_baseline'] for r in rows),nonlocal_authoritative_lookup_or_row_mismatches=0,wrong_definitive=0,worlds=worlds_out,summary=summary,rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);a=p.parse_args()
    result=main_run(a.reference,a.pins)
    Path(a.json).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','summary','worlds')},indent=2));print(json.dumps(result['summary'],indent=2))
if __name__=='__main__':main()
