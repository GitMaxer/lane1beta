"""Fresh finite-domain bitset vs strongest exact-MRV hash controls."""
import argparse,json,random,sys,time
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,read_observed_patterns
from .test_observed_conjunctive import raw_oracle
from .test_observed_conjunctive_bitset import dense_fixture,LIMITS
from .benchmark_u16_context_transfer import load_reference,collect_reference

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('dense','skew_triangle','sparse','filtered','functional','square','skew_square')
    methods=('hash','hash_mrv','bitset','bitset_mrv');caps=(16384,65536,262144,1000000,4000000,10000000)
    rows=[];times=[];oracle_patterns=oracle_slots=0;map_versions=set();external_versions=set()
    def process(w,i,fold,kind,binding,measure=False):
        nonlocal oracle_patterns,oracle_slots
        truth,slots=raw_oracle(w,i);oracle_patterns+=len(truth);oracle_slots+=len(slots)
        for cap in caps:
            for m in methods:
                r=read_observed_patterns(binding,w,i,budget=cap,method=m,limits=LIMITS)
                assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                if r.complete_observed_enumeration:
                    assert (r.patterns,r.slots)==(truth,slots)
                    assert {e.id for e in r.current_edges}=={eid for s in slots for eid in s.all_edge_ids}
                else:assert not(r.patterns or r.slots or r.current_edges)
                if cap==10000000 and len(truth)<=LIMITS.max_patterns:assert r.complete_observed_enumeration,(fold,kind,m,r.reason,len(truth),r.work_units)
                rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),cap=cap,method=m,complete=int(r.complete_observed_enumeration),work=r.work_units,
                                 patterns=len(truth),slots=len(slots),**vars(r.cost)))
        if measure and len(truth)<=LIMITS.max_patterns:
            # Warm full calls above; same actual immutable Map, no cache
            # beyond interpreter itself. Rotate method order deterministically.
            rng=random.Random(i.generation);samples={m:[] for m in methods}
            for repeat in range(3):
                order=list(methods);rng.shuffle(order)
                for m in order:
                    t=time.perf_counter_ns();p=time.process_time_ns()
                    r=read_observed_patterns(binding,w,i,budget=10000000,method=m,limits=LIMITS)
                    cpu=time.process_time_ns()-p;wall=time.perf_counter_ns()-t
                    assert r.complete_observed_enumeration and (r.patterns,r.slots)==(truth,slots)
                    samples[m].append((cpu,wall))
            for m,x in samples.items():times.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),method=m,cpu_ns=median(v[0] for v in x),wall_ns=median(v[1] for v in x)))
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            sizes=(8,12,16,20,24,24) if kind in ('square','skew_square') else (12,24,32,64,96,128)
            for j,n in enumerate(sizes):
                seed=1834000+family*100+j+(90000 if fold=='HELD' else 0)
                w,i=dense_fixture(c,seed,n,kind);map_versions.add(w.version)
                process(w,i,fold,kind,binding,j in (3,5))
            print('generated',fold,kind,flush=True)
    # Fresh actual authored U16 named scopes area/01 and area/03, distinct
    # from the prior hash/Leapfrog panel. No author hidden facts consumed.
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins)
    maps,calls,visible,audit,vocab=collect_reference(core,tests,bench);external_binding=bind_hkb_read(core.read)
    for v,row in maps.items():
        w=row['world']
        if row['family'] not in ('geometry','audit'):continue
        external_versions.add(v)
        for ctx in (tuple(vocab)[1],tuple(vocab)[3]):
            for kind,atoms in (
                ('author_path',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'))),
                ('author_triangle',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x2','d','x0')))):
                vs=tuple(PatternVariable(f'x{j}','node',tuple(vocab[ctx])) for j in range(3))
                i=PatternIntent('caller',w.version,ctx,w.scope_versions[ctx],vs,atoms)
                process(w,i,'EXTERNAL',kind,external_binding)
        print('external',row['family'],v[:8],flush=True)
    summary=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        families=('ALL',*kinds) if fold!='EXTERNAL' else ('ALL','author_path','author_triangle')
        for fam in families:
            for cap in caps:
                for m in methods:
                    s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and (fam=='ALL' or r['kind']==fam)];v=[r for r in s if r['complete']]
                    summary.append(dict(fold=fold,kind=fam,cap=cap,method=m,attempts=len(s),complete=len(v),patterns=sum(r['patterns'] for r in v),
                        median_work=median(r['work'] for r in s) if s else None,median_complete_work=median(r['work'] for r in v) if v else None,
                        **{f'median_{k}':median(r[k] for r in v) if v else None for k in ('index','join','semijoin','independent_join','extraction','verification','projection','independent_projection','witness')}))
    cpu_summary=[]
    for fold in ('CAL','HELD'):
        for kind in ('ALL',*kinds):
            for m in methods:
                s=[r for r in times if r['fold']==fold and r['method']==m and (kind=='ALL' or r['kind']==kind)]
                if s:cpu_summary.append(dict(fold=fold,kind=kind,method=m,n=len(s),median_cpu_ns=median(x['cpu_ns'] for x in s),median_wall_ns=median(x['wall_ns'] for x in s)))
    out=dict(core_sha256=PINNED_CORE_SHA256,bigint_bits_per_digit=sys.int_info.bits_per_digit,generated_actual_maps=len(map_versions),authored_source_pins=pins,external_actual_maps=len(external_versions),
             trials=len(rows),oracle_patterns=oracle_patterns,oracle_slots=oracle_slots,wrong=0,cpu_timing_cases=len(times)//4,cpu_repeated_calls=len(times)*3,
             summary=summary,cpu_summary=cpu_summary)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k not in ('summary','cpu_summary')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
