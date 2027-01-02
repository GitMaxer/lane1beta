"""Fresh exact independent separator support-key replay vs full and streaming."""
import argparse,json,math
from collections import Counter
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_factorized import FactorizedIntent,FactorizedBudget,read_factorized_patterns
from .test_observed_factorized import fanout_fixture
from .benchmark_observed_factorized import raw_factor_oracle
from .benchmark_u16_context_transfer import load_reference
from .benchmark_u16_local_scale import LocalProbe,actual_slot

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('triangle_sparse','triangle_close_sparse','triangle_filtered','triangle','square_sparse','square_separator_sparse','square','square_skew','path3','path4')
    controls=(('adaptive_full','separator_adaptive','full_cartesian'),('adaptive_support','separator_adaptive','support_keys'),
              ('enumerate_full','enumerate','full_cartesian'),('enumerate_support','enumerate','support_keys'),
              ('stream_count','enumerate_independent','full_cartesian'))
    caps=(8192,16384,65536,262144,1000000,10000000);rows=[];status_counts=Counter()
    oracle_count=oracle_blocks=oracle_slots=selected_checks=probe_runs=probe_lookups=probe_rows=small_cartesian=0
    map_versions=set();external_versions=set();limits=FactorizedBudget()
    def process(w,i,sep,fold,kind,binding,core=None,trace=False):
        nonlocal oracle_count,oracle_blocks,oracle_slots,selected_checks,probe_runs,probe_lookups,probe_rows,small_cartesian
        count,blocks,slots,chosen,truth_selected,_=raw_factor_oracle(w,i,sep)
        oracle_count+=count;oracle_blocks+=len(blocks);oracle_slots+=len(slots)
        small_cartesian+=int(math.prod(len(v.subjects) for v in i.variables)<=20736)
        for obj in ('count','blocks_selected'):
            intent=FactorizedIntent(i,sep,obj!='count',chosen if obj=='blocks_selected' else ())
            for cap in caps:
                for control,method,qualification in controls:
                    if control=='stream_count' and obj!='count':continue
                    if trace and obj=='count' and cap==10000000 and control=='adaptive_support':
                        oracle={(s.subject,i.atoms[s.atom].role):actual_slot(w,i.context,s.subject,i.atoms[s.atom].role) for s in slots}
                        with LocalProbe(w,core) as probe:r=read_factorized_patterns(binding,w,intent,budget=cap,method=method,qualification=qualification,limits=limits)
                        expected_lookups=2*len(oracle);expected_rows=2*sum(len(v[2]) for v in oracle.values())
                        probe.validate(expected_lookups,expected_rows,i.context,oracle)
                        probe_runs+=1;probe_lookups+=expected_lookups;probe_rows+=expected_rows
                    else:r=read_factorized_patterns(binding,w,intent,budget=cap,method=method,qualification=qualification,limits=limits)
                    assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                    if r.count_independently_verified:
                        assert (r.pattern_count,r.slots)==(count,slots)
                        if r.verification_mode!='independent_hash':
                            assert 0<=r.verified_separator_keys<=r.separator_universe
                            if qualification=='full_cartesian':assert r.verified_separator_keys==r.separator_universe
                        assert {e.id for e in r.current_edges}=={eid for s in slots for eid in s.all_edge_ids}
                        if r.blocks_independently_verified:assert r.blocks==blocks
                        else:assert not r.blocks
                        if r.selection_independently_verified:assert r.selected==truth_selected;selected_checks+=len(r.selected)
                        else:assert not r.selected
                    else:assert r.pattern_count is None and not(r.blocks or r.current_edges or r.selected or r.expanded_patterns)
                    complete=r.count_independently_verified and (obj=='count' or r.blocks_independently_verified and r.selection_independently_verified)
                    if cap==10000000 and control in ('adaptive_support','adaptive_full') and r.count_independently_verified:
                        status_counts[fold,obj,control,r.verification_mode]+=1
                    rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),objective=obj,cap=cap,method=control,complete=int(complete),work=r.work_units,
                        count=count,blocks=len(blocks),mode=r.verification_mode,keys=r.verified_separator_keys,universe=r.separator_universe,**vars(r.cost)))
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            if kind in ('triangle_sparse','triangle_close_sparse','triangle_filtered','square_sparse','square_separator_sparse'):sizes=(8,24,64,96)
            elif kind in ('square','square_skew','path4'):sizes=(8,12,24,48)
            else:sizes=(8,24,48,72)
            for j,n in enumerate(sizes):
                seed=4834000+family*100+j+(90000 if fold=='HELD' else 0)
                w,i=fanout_fixture(c,seed,n,kind);map_versions.add(w.version)
                if kind=='triangle_filtered' and j==1:i=PatternIntent(i.owner,i.generation,i.context,i.scope_version,i.variables,i.atoms,True)
                sep=('x1',) if kind=='path3' else ('x1','x2') if kind=='path4' else ('x0','x1') if len(i.variables)==3 else ('x0','x2')
                process(w,i,sep,fold,kind,binding)
            print('generated',fold,kind,flush=True)
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins)
    external_binding=bind_hkb_read(core.read)
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);w=split.visible;external_versions.add(w.version)
            for ctx in (tuple(split.vocab)[0],tuple(split.vocab)[2]):
                for kind,atoms,sep,n in (
                    ('author_path',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2')),('x1',),3),
                    ('author_triangle',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x2','d','x0')),('x0','x1'),3),
                    ('author_square',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x2','d','x3'),PatternAtom('x3','h','x0')),('x0','x2'),4)):
                    named=tuple(split.vocab[ctx]);vs=tuple(PatternVariable(f'x{j}','node',named) for j in range(n))
                    i=PatternIntent('caller',w.version,ctx,w.scope_versions[ctx],vs,atoms)
                    process(w,i,sep,'EXTERNAL',kind,external_binding,core,kind=='author_triangle' and ctx==tuple(split.vocab)[0])
            print('external',size,seed,flush=True)
    summary=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        families=('ALL',*kinds) if fold!='EXTERNAL' else ('ALL','author_path','author_triangle','author_square')
        for fam in families:
            for obj in ('count','blocks_selected'):
                for cap in caps:
                    for m,_,_ in controls:
                        s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and r['objective']==obj and (fam=='ALL' or r['kind']==fam)]
                        if not s:continue
                        v=[r for r in s if r['complete']]
                        summary.append(dict(fold=fold,kind=fam,objective=obj,cap=cap,method=m,attempts=len(s),complete=len(v),patterns=sum(r['count'] for r in v),
                            median_work=median(r['work'] for r in s),median_complete_work=median(r['work'] for r in v) if v else None,
                            verified_keys=sum(r['keys'] for r in v),separator_universe=sum(r['universe'] for r in v),
                            **{f'median_{k}':median(r[k] for r in v) if v else None for k in ('index','join','independent_index','independent_join','extraction','verification','witness')}))
    out=dict(core_sha256=PINNED_CORE_SHA256,generated_actual_maps=len(map_versions),authored_source_pins=pins,external_actual_maps=len(external_versions),authored_sizes=bench.SIZES,authored_seeds=bench.SEEDS,
             trials=len(rows),oracle_count=oracle_count,oracle_blocks=oracle_blocks,oracle_slots=oracle_slots,small_cartesian_crosschecks=small_cartesian,selected_checks=selected_checks,wrong=0,
             instrumented=dict(runs=probe_runs,lookups=probe_lookups,row_validations=probe_rows,global_iteration=0),verification_modes={'|'.join(k):v for k,v in status_counts.items()},summary=summary)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='summary'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
