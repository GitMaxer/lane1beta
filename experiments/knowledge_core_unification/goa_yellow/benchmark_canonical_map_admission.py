"""Actual author Map integrity admission vs bounded controlled reconstruction."""
import argparse,gc,json,time,tracemalloc
from collections import defaultdict
from pathlib import Path
from statistics import median
from hashlib import sha256
from dataclasses import replace
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .canonical_map_admission import (CanonicalAdmissionBudget,issue_canonical_map_lease,
    check_canonical_map_lease,lease_check_work,dispatch_admitted_observed)
from .benchmark_u16_context_transfer import load_reference
from .benchmark_u16_local_scale import LocalProbe
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .cognitive_menu import ObservedConjunctiveIntent,dispatch

def independent_original_index(w,core):
    """Read-only baseline exact stored component and original index closure."""
    assert type(w)is core.Map
    assert len(w.schema)==len(w.roles) and len(w.records)==len(w.facts)
    assert all(type(r)is core.Role and w.schema.get(r.name)is r for r in w.roles)
    assert all(type(f)is core.Fact and w.records.get(f.key)is f for f in w.facts)
    assert tuple(sorted(r.name for r in w.roles))==tuple(r.name for r in w.roles)
    assert tuple(sorted(f.key for f in w.facts))==tuple(f.key for f in w.facts)
    count=0
    for key,rows in w.index.items():
        assert type(key)is tuple and len(key)==3 and type(rows)is tuple and rows
        prev=None
        for f in rows:
            assert type(f)is core.Fact and (f.scope,f.subject,f.role)==key and w.records.get(f.key)is f
            assert prev is None or prev<f.key;prev=f.key;count+=1
            r=w.schema[f.role];assert w.entities[f.subject]==r.domain and w.entities[f.obj]==r.target
    assert count==len(w.facts)

def materialized_readonly(w,core):
    """Detached control; intentionally materializes complete canonical JSON."""
    independent_original_index(w,core)
    dump=w.dump();raw=core.canonical(dump).encode();assert sha256(raw).hexdigest()==w.version
    grouped=defaultdict(list)
    for f in dump['facts']:grouped[f['scope']].append(f)
    assert len(grouped)==len(w.scope_versions)
    scope_bytes=0
    for scope,rows in grouped.items():
        blob=core.canonical([dump['roles'],rows]).encode();scope_bytes+=len(blob)
        assert sha256(blob).hexdigest()==w.scope_versions[scope]
    return len(raw)+scope_bytes

def full_reconstruct(w,core):
    """Detached actual native constructor control, not a production GOA path."""
    independent_original_index(w,core)
    dump=w.dump();other=core.Map.load(dump)
    assert other.version==w.version and other.scope_versions==w.scope_versions
    assert other.entities==w.entities and other.roles==w.roles and other.facts==w.facts
    assert other.schema==w.schema and other.records==w.records and other.index==w.index
    return True

def timing(fn):
    elapsed=[]
    for _ in range(3):
        start=time.perf_counter_ns();value=fn();elapsed.append((time.perf_counter_ns()-start)/1e6);del value
    return median(elapsed)

def peak(fn):
    gc.collect();tracemalloc.start();before=tracemalloc.get_traced_memory()[0]
    value=fn();_,p=tracemalloc.get_traced_memory();tracemalloc.stop()
    return value,p-before

def process(w,core,b,label,p):
    limits=CanonicalAdmissionBudget()
    def stream():
        r=issue_canonical_map_lease(b,w,owner=p.owner,generation=p.generation,limits=limits);assert r.status=='issued',r.reason;return r
    s_ms=timing(stream);r,s_peak=peak(stream)
    m_ms=timing(lambda:materialized_readonly(w,core));m_bytes,m_peak=peak(lambda:materialized_readonly(w,core))
    f_ms=timing(lambda:full_reconstruct(w,core));_,f_peak=peak(lambda:full_reconstruct(w,core))
    # Streaming full scope hashes use shared SHA prefix; compare exact hash
    # bytes against materialized control with repeated role prefix.
    assert r.canonical_version_verified and r.scope_hashes_verified and r.index_integrity_verified
    for reduced in (replace(limits,max_records=max(0,len(w.facts)-1)),
                    replace(limits,max_index_slots=max(0,len(w.index)-1)),
                    replace(limits,max_work_units=r.work_units-1),replace(limits,max_hash_bytes=r.cost.hash_bytes-1)):
        z=issue_canonical_map_lease(b,w,owner=p.owner,generation=p.generation,limits=reduced)
        assert z.status=='deferred' and z.lease is None,(label,z)
        assert z.work_units<=reduced.max_work_units and z.cost.hash_bytes<=reduced.max_hash_bytes
    exact=issue_canonical_map_lease(b,w,owner=p.owner,generation=p.generation,limits=replace(limits,max_work_units=r.work_units,max_hash_bytes=r.cost.hash_bytes));assert exact.status=='issued'
    args=dict(owner=p.owner,generation=p.generation,context=p.context,scope_version=p.scope_version)
    check_work=lease_check_work(**args);assert check_canonical_map_lease(b,w,r.lease,budget=check_work,**args).ok
    i=ObservedConjunctiveIntent(p);cap=100000
    with LocalProbe(w,core) as base_probe:
        ordinary=dispatch(w,i,budget=cap-2*check_work,hkb_binding=b)
    with LocalProbe(w,core) as lease_probe:
        wrapper=dispatch_admitted_observed(b,w,r.lease,i,budget=cap)
    assert wrapper.lease_verified and wrapper.result==ordinary and wrapper.charged==ordinary.charged+2*check_work
    assert base_probe.calls['lookup']==lease_probe.calls['lookup'] and base_probe.calls['edge_validation']==lease_probe.calls['edge_validation']
    assert not any(lease_probe.calls[k] for k in ('Map.__post_init__','Map.dump','core.digest'))
    assert lease_probe.summary()['global_mapping_non_get_calls']==0
    return dict(label=label,shape=vars(r.shape),stream_work=r.work_units,stream_hash_bytes=r.cost.hash_bytes,
                materialized_hash_bytes=m_bytes,stream_ms=s_ms,materialized_ms=m_ms,reconstruction_ms=f_ms,
                stream_peak_bytes=s_peak,materialized_peak_bytes=m_peak,reconstruction_peak_bytes=f_peak,
                lease_check_work=check_work,ordinary_query_work=ordinary.charged,admitted_query_work=wrapper.charged,
                ordinary_lookups=base_probe.calls['lookup'],admitted_lookups=lease_probe.calls['lookup'],
                ordinary_edges=base_probe.calls['edge_validation'],admitted_edges=lease_probe.calls['edge_validation'],
                admitted_fact_metadata_loads=lease_probe.summary()['global_fact_loads'],
                admitted_global_mapping_iteration=lease_probe.summary()['global_mapping_non_get_calls'],
                shape_refusals=2,work_byte_refusals=2,exact_bound_issued=1)

def run(a):
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins);b=bind_hkb_read(core.read);rows=[]
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);w=split.visible;scope=tuple(split.vocab)[0];names=split.vocab[scope]
            x=names[0];y=w.lookup(scope,x,'a')[0].obj;z=w.lookup(scope,y,'b')[0].obj
            p=PatternIntent('caller',w.version,scope,w.scope_versions[scope],
                tuple(PatternVariable(f'v{j}','node',tuple(dict.fromkeys((v,names[1])))) for j,v in enumerate((x,y,z))),
                (PatternAtom('v0','a','v1'),PatternAtom('v1','b','v2')))
            row=process(w,core,b,f'{size}/{seed}',p);rows.append(row);print(row,flush=True)
    w=tests.W;scope='Б';x='конь';y=w.lookup(scope,x,tests.RULE.path[0])[0].obj;z=w.lookup(scope,y,tests.RULE.path[1])[0].obj
    p=PatternIntent('caller',w.version,scope,w.scope_versions[scope],tuple(PatternVariable(f'v{j}',w.entities[v],(v,)) for j,v in enumerate((x,y,z))),
       tuple(PatternAtom(f'v{j}',role,f'v{j+1}') for j,role in enumerate(tests.RULE.path)))
    row=process(w,core,b,'original_chess_unicode',p);rows.append(row);print(row,flush=True)
    o=dict(core_sha=PINNED_CORE_SHA256,author_pins=pins,actual_maps=len(rows),wrong=0,rows=rows)
    Path(a.json).write_text(json.dumps(o,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('reference','pins','json'):p.add_argument('--'+k,required=True)
    run(p.parse_args())
