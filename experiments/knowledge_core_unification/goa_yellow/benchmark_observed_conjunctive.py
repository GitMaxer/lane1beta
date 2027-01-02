"""Preregistered observed conjunctive pattern comparisons on actual current HKB Maps."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternBudget,read_observed_patterns
from .test_observed_conjunctive import fixture,raw_oracle
from .benchmark_u16_context_transfer import load_reference,collect_reference
from .benchmark_u16_local_scale import LocalProbe,actual_slot

def relation_sizes(w,i,slots):
    groups=[set() for a in i.atoms]
    for s in slots:
        for eid in s.eligible_edge_ids:
            e=w.records[eid];groups[s.atom].add((e.subject,e.obj))
    return tuple(map(len,groups))

def agm(kind,sizes):
    if not all(sizes):return 0.
    if kind in ('triangle','skew_triangle','filtered','missing','conflict','functional','repeated','author_triangle') and len(sizes)==3:
        return math.sqrt(math.prod(sizes))
    if kind in ('square','skew_square','author_square') and len(sizes)==4:
        return min(sizes[0]*sizes[2],sizes[1]*sizes[3])
    return None

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('path','triangle','square','skew_triangle','skew_square','repeated','self','functional','filtered','missing','conflict')
    caps=(1024,2048,4096,8192,16384,32768,65536,262144,1000000);methods=('hash','leapfrog')
    rows=[];status_counts=Counter();oracle_patterns=oracle_slots=agm_checks=probe_lookups=probe_rows=probe_runs=0;map_versions=set();external_versions=set()
    def process(w,i,kind,fold,binding,c,probe=False):
        nonlocal oracle_patterns,oracle_slots,agm_checks,probe_lookups,probe_rows,probe_runs
        truth,slots=raw_oracle(w,i);oracle_patterns+=len(truth);oracle_slots+=len(slots)
        status_counts.update(s.status for s in slots)
        sizes=relation_sizes(w,i,slots);bound=agm(kind,sizes)
        if bound is not None:assert len(truth)<=bound+1e-8;agm_checks+=1
        limit=PatternBudget()
        for cap in caps:
            for m in methods:
                if probe and cap==1000000:
                    oracle={(s.subject,i.atoms[s.atom].role):actual_slot(w,i.context,s.subject,i.atoms[s.atom].role) for s in slots}
                    with LocalProbe(w,c) as trace:r=read_observed_patterns(binding,w,i,budget=cap,method=m,limits=limit)
                    expected_lookups=2*len(oracle);expected_rows=2*sum(len(v[2]) for v in oracle.values())
                    trace.validate(expected_lookups,expected_rows,i.context,oracle)
                    probe_lookups+=expected_lookups;probe_rows+=expected_rows;probe_runs+=1
                else:r=read_observed_patterns(binding,w,i,budget=cap,method=m,limits=limit)
                assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.identity_verified or r.execution_permitted or r.write_permitted)
                if r.complete_observed_enumeration:
                    assert (r.patterns,r.slots)==(truth,slots),(kind,m,r.reason)
                    expected_ids={eid for s in slots for eid in s.all_edge_ids}
                    assert {e.id for e in r.current_edges}==expected_ids
                    for e in r.current_edges:
                        f=w.records[e.id];assert (e.subject,e.predicate,e.object,e.context,e.source,e.version,e.scope_version)==(f.subject,f.role,f.obj,f.scope,f.source,w.version,i.scope_version)
                else:assert not(r.patterns or r.slots or r.current_edges)
                if cap==1000000 and len(truth)<=limit.max_patterns:assert r.complete_observed_enumeration,(kind,m,r.reason,len(truth),r.work_units)
                rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),strict=i.strict_singleton,cap=cap,method=m,complete=int(r.complete_observed_enumeration),work=r.work_units,
                    patterns=len(truth),slots=len(slots),relation_sizes=sizes,agm_bound=bound,unresolved=sum(s.status not in ('observed','observed_multi_branch') for s in slots),**vars(r.cost)))
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            for j in range(6):
                seed=813000+family*100+j+(90000 if fold=='HELD' else 0)
                n=(4,8,12,16,24,8)[j];strict=j==5
                w,i=fixture(c,seed,n,kind,strict);map_versions.add(w.version)
                process(w,i,kind,fold,binding,c)
            print('generated',fold,kind,flush=True)
    # Unchanged original author tests and audit maps, explicit named
    # vocabulary in each current scope. No author hidden facts consumed.
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins)
    maps,calls,visible,audit,vocab=collect_reference(core,tests,bench);external_binding=bind_hkb_read(core.read)
    for v,row in maps.items():
        w=row['world']
        if row['family'] not in ('geometry','audit'):continue
        external_versions.add(v)
        for ctx in (tuple(vocab)[0],tuple(vocab)[2]):
            for kind,atoms in (
                ('author_path',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'))),
                ('author_triangle',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x2','d','x0'))),
                ('author_square',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x2','d','x3'),PatternAtom('x3','h','x0')))):
                count=4 if kind=='author_square' else 3
                names=tuple(vocab[ctx][:12]) if count==4 else tuple(vocab[ctx])
                vs=tuple(PatternVariable(f'x{j}','node',names) for j in range(count));i=PatternIntent('caller',w.version,ctx,w.scope_versions[ctx],vs,atoms)
                process(w,i,kind,'EXTERNAL',external_binding,core,kind=='author_triangle' and ctx==tuple(vocab)[0])
        print('external',row['family'],v[:8],flush=True)
    summary=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        families=('ALL',*kinds) if fold!='EXTERNAL' else ('ALL','author_path','author_triangle','author_square')
        for fam in families:
            for cap in caps:
                for m in methods:
                    s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and (fam=='ALL' or r['kind']==fam)];v=[r for r in s if r['complete']]
                    summary.append(dict(fold=fold,kind=fam,cap=cap,method=m,attempts=len(s),complete=len(v),patterns=sum(r['patterns'] for r in v),
                        median_work=median(r['work'] for r in s) if s else None,median_complete_work=median(r['work'] for r in v) if v else None,
                        **{f'median_{k}':median(r[k] for r in v) if v else None for k in ('index','join','semijoin','independent_join','extraction','verification','projection','independent_projection','witness')}))
    out=dict(core_sha256=PINNED_CORE_SHA256,generated_actual_maps=len(map_versions),authored_source_pins=pins,external_actual_maps=len(external_versions),
             trials=len(rows),oracle_patterns=oracle_patterns,oracle_slots=oracle_slots,agm_checks=agm_checks,wrong=0,
             slot_statuses=dict(status_counts),instrumented=dict(runs=probe_runs,lookups=probe_lookups,row_validations=probe_rows,global_iteration=0),summary=summary)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='summary'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
