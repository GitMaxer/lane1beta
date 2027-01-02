"""Fresh exact conditioned-factor equivalence groups vs strong controls."""
import argparse,json,math
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_cutset import CutsetIntent,CutsetBudget,read_cutset_count
from .test_observed_cutset import TOPO
from .test_observed_cutset_groups import group_fixture,raw_groups
from .benchmark_observed_treewidth import raw_count
from .benchmark_observed_cutset import raw_conditions
from .benchmark_u16_context_transfer import load_reference

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=tuple(TOPO);caps=(16384,65536,262144,1000000,4000000,10000000);limits=CutsetBudget()
    rows=[];oracle_count=oracle_slots=oracle_conditions=oracle_groups=oracle_valid_groups=selected_checks=expanded_checks=closed_form=small_cartesian=0
    versions=set();external_versions=set()
    def process(w,i,cutset,order,fold,kind,regime,binding):
        nonlocal oracle_count,oracle_slots,oracle_conditions,oracle_groups,oracle_valid_groups,selected_checks,expanded_checks,closed_form,small_cartesian
        count,slots,chosen,truth_selected,explicit,complete,inventory=raw_count(w,i,limits.tree.pattern.max_patterns)
        n,conditions=raw_conditions(i,cutset,order,inventory,complete);assert n==count
        groups,valid_groups,valid,_=raw_groups(w,i,cutset)
        oracle_count+=count;oracle_slots+=len(slots);oracle_conditions+=len(conditions);oracle_groups+=groups;oracle_valid_groups+=valid_groups
        closed_form+=int(complete);small_cartesian+=int(math.prod(len(v.subjects) for v in i.variables)<=32768)
        for obj in ('count','conditions_selected','all_expansion'):
            intent=CutsetIntent(i,cutset,order,obj=='conditions_selected',chosen if obj=='conditions_selected' else (),obj=='all_expansion')
            methods=('condition_bucket','condition_grouped','condition_stream') if obj=='conditions_selected' else ('condition_bucket','condition_grouped','condition_stream','direct_stream')
            for cap in caps if obj=='count' else (65536,262144,1000000,10000000):
                ungrouped=None
                for m in methods:
                    r=read_cutset_count(binding,w,intent,budget=cap,method=m,limits=limits)
                    assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                    if r.count_independently_verified:
                        assert (r.pattern_count,r.slots)==(count,slots)
                        if m!='direct_stream':assert r.condition_coverage_independently_verified and r.conditions_checked==r.cutset_universe==len(conditions)
                        if m=='condition_grouped':
                            assert r.class_membership_independently_verified and (r.group_count,r.residual_computations,r.reused_conditions)==(groups,valid_groups,len(conditions)-groups)
                            assert r.message_cells<=r.conceptual_message_cells
                            if ungrouped is not None:
                                assert r.conceptual_message_cells==ungrouped.message_cells
                                if ungrouped.condition_output_independently_verified and r.condition_output_independently_verified:assert r.conditions==ungrouped.conditions
                        elif m!='direct_stream':
                            assert r.residual_computations==valid and r.message_cells==r.conceptual_message_cells and not r.class_membership_independently_verified
                            if m=='condition_bucket':ungrouped=r
                        if r.condition_output_independently_verified:assert tuple((x.values,x.observed_guard_compatible,x.pattern_count,x.component_counts) for x in r.conditions)==conditions
                        else:assert not r.conditions
                        if r.selection_independently_verified:assert r.selected==truth_selected;selected_checks+=len(r.selected)
                        else:assert not r.selected
                        if r.expansion_independently_verified:assert explicit is not None and r.expanded_patterns==explicit;expanded_checks+=len(r.expanded_patterns)
                        else:assert not r.expanded_patterns
                    else:assert r.pattern_count is None and not(r.conditions or r.current_edges or r.selected or r.expanded_patterns or r.class_membership_independently_verified)
                    done=(r.count_independently_verified if obj=='count' else r.count_independently_verified and r.condition_output_independently_verified and r.selection_independently_verified if obj=='conditions_selected' else r.count_independently_verified and r.expansion_independently_verified)
                    rows.append(dict(fold=fold,kind=kind,regime=regime,n=len(i.variables[0].subjects),objective=obj,cap=cap,method=m,complete=int(done),count_verified=int(r.count_independently_verified),count=count,width=r.residual_width,cells=r.message_cells,conceptual_cells=r.conceptual_message_cells,checked=r.conditions_checked,groups=r.group_count,computations=r.residual_computations,work=r.work_units,**vars(r.cost)))
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            for j,(n,regime) in enumerate(((12,'complete'),(12,'duplicate_classes'),(8,'duplicate_filtered'),(16,'functional' if family%2==0 else 'sparse'))):
                seed=12834000+family*100+j+(90000 if fold=='HELD' else 0)
                w,i,cutset,order=group_fixture(c,seed,n,kind,regime);versions.add(w.version)
                if j==2 and family%3==0:i=PatternIntent(i.owner,i.generation,i.context,i.scope_version,i.variables,i.atoms,True)
                process(w,i,cutset,order,fold,kind,regime,binding)
            print('generated',fold,kind,flush=True)
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins);binding=bind_hkb_read(core.read)
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);w=split.visible;external_versions.add(w.version)
            for ctx in (tuple(split.vocab)[1],tuple(split.vocab)[3]):
                for kind,topology,roles in (
                    ('author_k4','k4',('a','b','d','a','b','h')),
                    ('author_overlap','overlap',('a','b','d','a','b','d','a','h')),
                    ('author_forest','k4_forest',('a','b','d','a','b','d','a','h'))):
                    topo,cutset,order=TOPO[topology];names=tuple(split.vocab[ctx][:16]);vs=tuple(PatternVariable(f'x{j}','node',names) for j in range(len(cutset)+len(order)))
                    atoms=tuple(PatternAtom(f'x{l}',role,f'x{r}') for (l,r),role in zip(topo,roles));i=PatternIntent('caller',w.version,ctx,w.scope_versions[ctx],vs,atoms)
                    process(w,i,tuple(f'x{j}' for j in cutset),tuple(f'x{j}' for j in order),'EXTERNAL',kind,'authored_sparse',binding)
            print('external',size,seed,flush=True)
    summary=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        families=('ALL',*kinds) if fold!='EXTERNAL' else ('ALL','author_k4','author_overlap','author_forest')
        for fam in families:
            for obj in ('count','conditions_selected','all_expansion'):
                for cap in caps:
                    for m in ('condition_bucket','condition_grouped','condition_stream','direct_stream'):
                        s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and r['objective']==obj and (fam=='ALL' or r['kind']==fam)]
                        if not s:continue
                        v=[r for r in s if r['complete']]
                        summary.append(dict(fold=fold,kind=fam,objective=obj,cap=cap,method=m,attempts=len(s),complete=len(v),count_verified=sum(r['count_verified'] for r in s),patterns=sum(r['count'] for r in v),
                            median_work=median(r['work'] for r in s),median_complete_work=median(r['work'] for r in v) if v else None,
                            actual_cells=sum(r['cells'] for r in v),conceptual_cells=sum(r['conceptual_cells'] for r in v),checked=sum(r['checked'] for r in v),groups=sum(r['groups'] for r in v),computations=sum(r['computations'] for r in v)))
    paired=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        regimes=('ALL','complete','duplicate_classes','duplicate_filtered','functional','sparse') if fold!='EXTERNAL' else ('ALL','authored_sparse')
        for regime in regimes:
            for obj in ('count','conditions_selected','all_expansion'):
                group=[r for r in rows if r['fold']==fold and r['objective']==obj and r['cap']==10000000 and r['method']=='condition_grouped' and (regime=='ALL' or r['regime']==regime)]
                if not group:continue
                for ctl in ('condition_bucket','condition_stream','direct_stream'):
                    base=[r for r in rows if r['fold']==fold and r['objective']==obj and r['cap']==10000000 and r['method']==ctl and (regime=='ALL' or r['regime']==regime)]
                    if not base:continue
                    assert len(group)==len(base)
                    p=[(x,y) for x,y in zip(group,base) if x['complete'] and y['complete']]
                    paired.append(dict(fold=fold,regime=regime,objective=obj,control=ctl,both_complete=len(p),
                        group_lower_work=sum(x['work']<y['work'] for x,y in p),equal_work=sum(x['work']==y['work'] for x,y in p),
                        median_work_ratio=median(x['work']/y['work'] for x,y in p) if p else None))
    out=dict(core_sha256=PINNED_CORE_SHA256,generated_actual_maps=len(versions),authored_source_pins=pins,external_actual_maps=len(external_versions),authored_sizes=bench.SIZES,authored_seeds=bench.SEEDS,
             trials=len(rows),oracle_count=oracle_count,oracle_slots=oracle_slots,oracle_conditions=oracle_conditions,oracle_groups=oracle_groups,oracle_valid_groups=oracle_valid_groups,closed_form_actual_full_relations=closed_form,
             small_cartesian_crosschecks=small_cartesian,selected_checks=selected_checks,expanded_pattern_checks=expanded_checks,wrong=0,summary=summary,paired=paired)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k not in ('summary','paired')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
