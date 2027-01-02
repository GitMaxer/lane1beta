"""Fresh explicit count/factorized/selected/all output objectives on actual HKB."""
import argparse,json,itertools,random,math
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternSlot,ObservedPattern,read_observed_patterns
from .observed_factorized import FactorizedIntent,FactorizedBudget,FactorBlock,SelectedPattern,AtomIssue,read_factorized_patterns
from .test_observed_factorized import fanout_fixture,factor_truth
from .test_observed_conjunctive import raw_oracle
from .benchmark_u16_context_transfer import load_reference,collect_reference

def raw_factor_oracle(w,i,sep):
    """Independent raw current HKB oracle: test each free domain member at
    every explicit separator assignment by direct relation pair membership.
    No producer adjacency/index or support projection. Small cases also
    independently exhaustive Cartesian assignment enumeration.
    """
    names=tuple(v.name for v in i.variables);free=tuple(x for x in names if x not in sep);domains={v.name:tuple(sorted(v.subjects)) for v in i.variables}
    tables=[];slots=[]
    for j,a in enumerate(i.atoms):
        role=w.schema[a.role];rel={}
        for x in i.variables[names.index(a.left)].subjects:
            raw=w.lookup(i.context,x,a.role);values={f.obj for f in raw};multi=not role.functional and len(values)>1
            matching=tuple(f for f in raw if a.source_group is None or f.source==a.source_group)
            allowed=tuple(f for f in matching if f.obj in domains[a.right])
            if role.functional and len(values)>1:status='functional_conflict';allowed=()
            elif not raw:status='open_world_missing'
            elif i.strict_singleton and multi:status='ambiguous_nonfunctional_slot';allowed=()
            elif not matching:status='requested_source_absent'
            elif not allowed:status='observed_outside_declared_pair_domain'
            else:status='observed_multi_branch' if multi else 'observed'
            for f in allowed:rel.setdefault((x,f.obj),[]).append(f.key)
            slots.append(PatternSlot(j,x,status,tuple(f.key for f in raw),tuple(f.key for f in allowed),multi))
        tables.append({k:tuple(v) for k,v in rel.items()})
    out=[];count=0
    for sep_values in itertools.product(*(domains[x] for x in sep)):
        fixed=dict(zip(sep,sep_values));ok=True
        for a,t in zip(i.atoms,tables):
            if a.left in fixed and a.right in fixed and (fixed[a.left],fixed[a.right]) not in t:ok=False;break
        if not ok:continue
        choice=[]
        for f in free:
            good=[]
            for x in domains[f]:
                v=dict(fixed);v[f]=x
                if all((v[a.left],v[a.right]) in t for a,t in zip(i.atoms,tables) if f in (a.left,a.right)):
                    good.append(x)
            choice.append(tuple(good))
        n=math.prod(map(len,choice))
        if n:out.append(FactorBlock(sep_values,tuple(choice)));count+=n
    blocks=tuple(out);slots=tuple(slots);by={(s.atom,s.subject):s for s in slots}
    def selection(assignment):
        v=dict(zip(names,assignment));refs=[];issues=[];multi=False
        for j,(a,t) in enumerate(zip(i.atoms,tables)):
            x,y=v[a.left],v[a.right];s=by[j,x]
            if (x,y) in t:refs.append(t[x,y]);multi=multi or s.observed_multivalued
            else:
                status='requested_pair_not_observed' if s.status in ('observed','observed_multi_branch') else s.status
                issues.append(AtomIssue(j,x,y,status))
        if issues:return SelectedPattern(assignment,'not_observed_compatible_in_declared_domain',None,tuple(issues))
        return SelectedPattern(assignment,'observed_compatible',ObservedPattern(assignment,tuple(refs),multi),())
    def expand():
        observed=[]
        for block in blocks:
            fixed=dict(zip(sep,block.separator_values))
            for vals in itertools.product(*block.free_choices):
                v=dict(fixed);v.update(zip(free,vals));t=tuple(v[x] for x in names);s=selection(t)
                assert s.observed is not None;observed.append(s.observed)
        return tuple(sorted(observed,key=lambda p:p.subjects))
    if math.prod(len(v) for v in domains.values())<=20736:
        truth,raw_slots=raw_oracle(w,i)
        assert count==len(truth) and slots==raw_slots and blocks==factor_truth(i,sep,truth) and expand()==truth
    chosen=[]
    if blocks:
        for block in (blocks[0],blocks[-1]):
            v=dict(zip(sep,block.separator_values));v.update((x,vals[0]) for x,vals in zip(free,block.free_choices))
            chosen.append(tuple(v[x] for x in names))
    chosen.extend((tuple(domains[x][0] for x in names),tuple(domains[x][-1] for x in names)))
    chosen=tuple(dict.fromkeys(chosen))
    return count,blocks,slots,chosen,tuple(selection(t) for t in chosen),expand

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('triangle','triangle_close_sparse','triangle_skew','square','square_separator_sparse','square_skew','triangle_sparse','square_sparse','path3','path4','triangle_filtered')
    methods=('separator','separator_adaptive','enumerate','enumerate_independent');caps=(16384,65536,262144,1000000,4000000,10000000)
    rows=[];oracle_count=oracle_blocks=oracle_slots=oracle_choices=selected_checks=expansion_checks=small_cartesian=0;map_versions=set();external_versions=set()
    limits=FactorizedBudget()
    def process(w,i,sep,fold,kind,binding,all_modes=True):
        nonlocal oracle_count,oracle_blocks,oracle_slots,oracle_choices,selected_checks,expansion_checks,small_cartesian
        count,blocks,slots,chosen,selected_truth,expand=raw_factor_oracle(w,i,sep)
        oracle_count+=count;oracle_blocks+=len(blocks);oracle_choices+=sum(sum(map(len,b.free_choices)) for b in blocks);oracle_slots+=len(slots)
        small_cartesian+=int(math.prod(len(v.subjects) for v in i.variables)<=20736)
        explicit=expand() if count<=limits.pattern.max_patterns else None
        objectives=('count','blocks_selected','blocks_all') if all_modes else ('count','blocks_selected')
        for obj in objectives:
            intent=FactorizedIntent(i,sep,obj!='count',chosen if obj=='blocks_selected' else (),obj=='blocks_all')
            for cap in caps if obj=='count' else (65536,262144,1000000,10000000):
                for m in methods if obj=='count' else methods[:3]:
                    r=read_factorized_patterns(binding,w,intent,budget=cap,method=m,limits=limits)
                    assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                    if r.count_independently_verified:
                        assert (r.pattern_count,r.slots)==(count,slots)
                        assert {e.id for e in r.current_edges}=={eid for s in slots for eid in s.all_edge_ids}
                        if r.blocks_independently_verified:assert r.blocks==blocks
                        else:assert not r.blocks
                        if r.selection_independently_verified:
                            assert r.selected==selected_truth;selected_checks+=len(r.selected)
                        else:assert not r.selected
                        if r.expansion_independently_verified:
                            assert explicit is not None and r.expanded_patterns==explicit;expansion_checks+=len(r.expanded_patterns)
                        else:assert not r.expanded_patterns
                    else:assert r.pattern_count is None and not(r.blocks or r.slots or r.current_edges or r.selected or r.expanded_patterns)
                    complete=r.count_independently_verified and (obj=='count' or r.blocks_independently_verified and (r.selection_independently_verified if obj=='blocks_selected' else r.expansion_independently_verified))
                    rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),objective=obj,cap=cap,method=m,complete=int(complete),count_verified=int(r.count_independently_verified),blocks=int(r.blocks_independently_verified),expanded=int(r.expansion_independently_verified),work=r.work_units,
                        count=count,oracle_blocks=len(blocks),choice_entries=sum(sum(map(len,b.free_choices)) for b in blocks),**vars(r.cost)))
        # Explicit all-assignment objective is separately measured, not
        # compared as same output with count/blocks only.
        if all_modes:
            for cap in (262144,1000000,10000000):
                r=read_observed_patterns(binding,w,i,budget=cap,method='hash_mrv',limits=limits.pattern)
                if r.complete_observed_enumeration:assert explicit is not None and r.patterns==explicit
                rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),objective='explicit_all_only',cap=cap,method='hash_mrv',complete=int(r.complete_observed_enumeration),count_verified=0,blocks=0,expanded=int(r.complete_observed_enumeration),work=r.work_units,
                    count=count,oracle_blocks=len(blocks),choice_entries=sum(sum(map(len,b.free_choices)) for b in blocks),**vars(r.cost)))
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            if kind in ('triangle_sparse','square_sparse','triangle_close_sparse','square_separator_sparse','triangle_filtered'):sizes=(8,24,48,96)
            elif kind in ('square','square_skew','path4'):sizes=(6,12,24,48)
            else:sizes=(8,24,48,72)
            for j,n in enumerate(sizes):
                seed=2834000+family*100+j+(90000 if fold=='HELD' else 0)
                w,i=fanout_fixture(c,seed,n,kind);map_versions.add(w.version)
                if kind=='triangle_filtered' and j==1:i=PatternIntent(i.owner,i.generation,i.context,i.scope_version,i.variables,i.atoms,True)
                sep=('x1',) if kind=='path3' else ('x1','x2') if kind=='path4' else ('x0','x1') if len(i.variables)==3 else ('x0','x2')
                process(w,i,sep,fold,kind,binding)
            print('generated',fold,kind,flush=True)
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins)
    maps,calls,visible,audit,vocab=collect_reference(core,tests,bench);external_binding=bind_hkb_read(core.read)
    for v,row in maps.items():
        w=row['world']
        if row['family'] not in ('geometry','audit'):continue
        external_versions.add(v)
        for ctx in (tuple(vocab)[1],tuple(vocab)[3]):
            for kind,atoms,sep,n in (
                ('author_path',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2')),('x1',),3),
                ('author_triangle',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x2','d','x0')),('x0','x1'),3),
                ('author_square',(PatternAtom('x0','a','x1'),PatternAtom('x1','b','x2'),PatternAtom('x2','d','x3'),PatternAtom('x3','h','x0')),('x0','x2'),4)):
                named=tuple(vocab[ctx][:12]) if n==4 else tuple(vocab[ctx]);vs=tuple(PatternVariable(f'x{j}','node',named) for j in range(n))
                i=PatternIntent('caller',w.version,ctx,w.scope_versions[ctx],vs,atoms)
                process(w,i,sep,'EXTERNAL',kind,external_binding,False)
        print('external',row['family'],v[:8],flush=True)
    summary=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        families=('ALL',*kinds) if fold!='EXTERNAL' else ('ALL','author_path','author_triangle','author_square')
        for fam in families:
            for obj in ('count','blocks_selected','blocks_all','explicit_all_only'):
                for cap in caps:
                    for m in methods+('hash_mrv',):
                        s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and r['objective']==obj and (fam=='ALL' or r['kind']==fam)]
                        if not s:continue
                        v=[r for r in s if r['complete']]
                        summary.append(dict(fold=fold,kind=fam,objective=obj,cap=cap,method=m,attempts=len(s),complete=len(v),count_verified=sum(r['count_verified'] for r in s),
                            qualified_count=sum(r['count'] for r in s if r['count_verified']),patterns=sum(r['count'] for r in v),median_work=median(r['work'] for r in s),
                            median_complete_work=median(r['work'] for r in v) if v else None,median_blocks=median(r['oracle_blocks'] for r in v) if v else None,
                            **{f'median_{k}':median(r[k] for r in v) if v else None for k in ('index','join','independent_join','extraction','verification','witness')}))
    out=dict(core_sha256=PINNED_CORE_SHA256,generated_actual_maps=len(map_versions),authored_source_pins=pins,external_actual_maps=len(external_versions),trials=len(rows),oracle_count=oracle_count,
             oracle_blocks=oracle_blocks,oracle_choice_entries=oracle_choices,oracle_slots=oracle_slots,small_cartesian_crosschecks=small_cartesian,selected_checks=selected_checks,expanded_pattern_checks=expansion_checks,wrong=0,summary=summary)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='summary'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
