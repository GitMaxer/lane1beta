"""Fresh heterogeneous finite order-bound planning and measured count work."""
import argparse,json,itertools,random,math
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_treewidth import TreewidthIntent,read_treewidth_count
from .observed_order_planner import PlannedTreewidthIntent,OrderPlannerBudget,read_planned_treewidth_count
from .test_observed_order_planner import fixture,exhaustive_bound
from .test_observed_treewidth import TOPO
from .benchmark_observed_treewidth import raw_count,raw_inventory
from .benchmark_u16_context_transfer import load_reference

def raw_arc(i,inventory):
    names,domains,tables=inventory;current={x:set(v) for x,v in domains.items()}
    while True:
        next_={}
        for x in names:
            keep=set()
            for v in current[x]:
                good=True
                for a,t in zip(i.atoms,tables):
                    if x==a.left==a.right:
                        if (v,v) not in t:good=False;break
                    elif x==a.left:
                        if not any((v,y) in t for y in current[a.right]):good=False;break
                    elif x==a.right:
                        if not any((y,v) in t for y in current[a.left]):good=False;break
                if good:keep.add(v)
            next_[x]=keep
        if next_==current:return current
        current=next_

def legal_orders(i):
    names=tuple(v.name for v in i.variables);base={x:set() for x in names}
    for a in i.atoms:
        if a.left!=a.right:base[a.left].add(a.right);base[a.right].add(a.left)
    for order in itertools.permutations(names):
        adj={x:set(v) for x,v in base.items()}
        for x in order:
            neighbors=tuple(adj[x])
            if len(neighbors)>2:break
            if len(neighbors)==2:
                a,b=neighbors;adj[a].add(b);adj[b].add(a)
            for y in neighbors:adj[y].remove(x)
            del adj[x]
        else:yield order

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('path5','star6','articulation','edge_chain','bridge','cycle_tail','repeated_self','triangle','square','path3','path4')
    controls=tuple((f'{m}_{crit}',m,crit) for crit in ('declared_bound','arc_bound') for m in ('subset_dp','min_bag','min_fill'))
    caps=(8192,16384,65536,262144,1000000,10000000);limits=OrderPlannerBudget();rows=[];order_oracles=oracle_count=oracle_slots=selected_checks=0;map_versions=set();external_versions=set();actual_opt=[]
    def process(w,i,fixed,fold,kind,binding,actual_oracle=False,selected_obj=True):
        nonlocal order_oracles,oracle_count,oracle_slots,selected_checks
        count,slots,chosen,truth_selected,explicit,complete,inventory=raw_count(w,i,limits.tree.pattern.max_patterns)
        oracle_count+=count;oracle_slots+=len(slots)
        names,domains,_=inventory;feasible=raw_arc(i,inventory)
        sizes={'declared_bound':{x:len(v) for x,v in domains.items()},'arc_bound':{x:len(v) for x,v in feasible.items()}}
        opt={k:exhaustive_bound(i,v) for k,v in sizes.items()};order_oracles+=2
        legal_count=0;actual_best=None;actual_work={}
        if actual_oracle:
            # Small prespecified cases only. Exhaustive measured direct
            # operator order optimum is evaluation-only, no planner feedback.
            for order in legal_orders(i):
                r=read_treewidth_count(binding,w,TreewidthIntent(i,order),budget=10000000,limits=limits.tree)
                assert r.count_independently_verified and r.pattern_count==count
                actual_work[order]=r.work_units;legal_count+=1
                if actual_best is None or r.work_units<actual_best:actual_best=r.work_units
            chosen_order=opt['declared_bound'][1]
            actual_opt.append(dict(fold=fold,kind=kind,valid_orders=legal_count,actual_optimum=actual_best,bound_optimal_actual=actual_work[chosen_order],fixed_actual=actual_work[fixed]))
        for obj in ('count','selected') if selected_obj else ('count',):
            for cap in caps if obj=='count' else (65536,262144,10000000):
                for label,m,crit in controls:
                    task=PlannedTreewidthIntent(i,'any_width2_order',crit,selected_assignments=chosen if obj=='selected' else ())
                    r=read_planned_treewidth_count(binding,w,task,budget=cap,method=m,limits=limits)
                    assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                    if r.plan_independently_verified:
                        p=r.plan;target=opt[crit]
                        assert len(p.states)<=64 and p.transitions<=192
                        if m=='subset_dp':assert p.exact_minimum_bound_verified and (p.structural_bound,p.order,p.bag_assignment_bound,p.message_cell_bound)==target
                        else:
                            assert not p.exact_minimum_bound_verified
                            if p.feasible:assert p.structural_bound>=target[0]
                        assert dict(r.effective_domains)==({x:tuple(sorted(v)) for x,v in feasible.items()} if crit=='arc_bound' else domains)
                    if r.count_independently_verified:
                        assert (r.pattern_count,r.slots)==(count,slots);assert r.message_cells<=r.plan.message_cell_bound
                        if r.selection_independently_verified:assert r.selected==truth_selected;selected_checks+=len(r.selected)
                        else:assert not r.selected
                    else:assert r.pattern_count is None and not(r.tables or r.current_edges or r.selected or r.expanded_patterns)
                    done=r.count_independently_verified and (obj=='count' or r.selection_independently_verified)
                    rows.append(dict(fold=fold,kind=kind,objective=obj,cap=cap,method=label,complete=int(done),plan=int(r.plan_independently_verified),
                        count=count,bound=r.plan.structural_bound if r.plan_independently_verified else None,opt_bound=opt[crit][0],work=r.work_units,
                        planning=r.planning_work+r.planning_verification_work,arc=r.arc_work+r.arc_verification_work,
                        cells=r.message_cells,order=r.plan.order if r.plan_independently_verified else ()))
                task=TreewidthIntent(i,fixed,selected_assignments=chosen if obj=='selected' else ())
                r=read_treewidth_count(binding,w,task,budget=cap,limits=limits.tree)
                assert r.work_units<=cap
                if r.count_independently_verified:
                    assert (r.pattern_count,r.slots)==(count,slots)
                    if r.selection_independently_verified:assert r.selected==truth_selected;selected_checks+=len(r.selected)
                done=r.count_independently_verified and (obj=='count' or r.selection_independently_verified)
                rows.append(dict(fold=fold,kind=kind,objective=obj,cap=cap,method='fixed_bucket',complete=int(done),plan=0,
                    count=count,bound=None,opt_bound=opt['declared_bound'][0],work=r.work_units,planning=0,arc=0,cells=r.message_cells,order=fixed))
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            n=len(TOPO[kind][1])
            base=((2,3,4,5,6,7),(4,8,16,24,32,12),(3,6,9,15,21,30),(4,8,12,16,24,32))
            regimes=('dense','functional' if family%2==0 else 'sparse','filtered','complete')
            for j in range(4):
                seed=8834000+family*100+j+(90000 if fold=='HELD' else 0);rng=random.Random(seed)
                sizes=list(base[j][:n]);rng.shuffle(sizes)
                w,i,fixed=fixture(c,seed,sizes,kind,regimes[j]);map_versions.add(w.version)
                if j==2 and family%3==0:i=PatternIntent(i.owner,i.generation,i.context,i.scope_version,i.variables,i.atoms,True)
                process(w,i,fixed,fold,kind,binding,actual_oracle=j==0 and kind in ('articulation','edge_chain','star6'))
            print('generated',fold,kind,flush=True)
    # Exact original author visible scopes, explicitly heterogeneous named
    # subsets (not hidden data or generated geometry).
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins);binding=bind_hkb_read(core.read)
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);w=split.visible;external_versions.add(w.version)
            for ctx in (tuple(split.vocab)[0],tuple(split.vocab)[2]):
                for kind,topology,roles in (('author_articulation','articulation',('a','b','d','a','b','h')),('author_edge_chain','edge_chain',('a','b','d','a','b','d','a','h')),('author_path5','path5',('a','b','d','a'))):
                    edges,fixed=TOPO[topology];names=tuple(split.vocab[ctx]);sizes=(8,16,24,32,40,50)
                    vs=tuple(PatternVariable(f'x{j}','node',names[:sizes[j]]) for j in range(len(fixed)))
                    atoms=tuple(PatternAtom(f'x{l}',role,f'x{r}') for (l,r),role in zip(edges,roles))
                    i=PatternIntent('caller',w.version,ctx,w.scope_versions[ctx],vs,atoms)
                    process(w,i,tuple(f'x{j}' for j in fixed),'EXTERNAL',kind,binding,selected_obj=False)
            print('external',size,seed,flush=True)
    summary=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        families=('ALL',*kinds) if fold!='EXTERNAL' else ('ALL','author_articulation','author_edge_chain','author_path5')
        for fam in families:
            for obj in ('count','selected'):
                for cap in caps:
                    for m in tuple(x[0] for x in controls)+('fixed_bucket',):
                        s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and r['objective']==obj and (fam=='ALL' or r['kind']==fam)]
                        if not s:continue
                        v=[r for r in s if r['complete']];plans=[r for r in s if r['plan'] and r['bound'] is not None]
                        summary.append(dict(fold=fold,kind=fam,objective=obj,cap=cap,method=m,attempts=len(s),complete=len(v),plan_verified=len(plans),patterns=sum(r['count'] for r in v),
                            median_work=median(r['work'] for r in s),median_complete_work=median(r['work'] for r in v) if v else None,
                            median_planning=median(r['planning'] for r in v) if v else None,median_arc=median(r['arc'] for r in v) if v else None,
                            median_bound=median(r['bound'] for r in plans) if plans else None,strictly_suboptimal=sum(r['bound']>r['opt_bound'] for r in plans),median_cells=median(r['cells'] for r in v) if v else None))
    # Paired comparisons at full cap, same query and objective. Row order is
    # stable across methods, so compare explicit case sequence, no
    # completion-conditioned median mismatch.
    paired=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        for obj in ('count','selected'):
            for criterion in ('declared_bound','arc_bound'):
                dp=[r for r in rows if r['fold']==fold and r['objective']==obj and r['cap']==10000000 and r['method']==f'subset_dp_{criterion}']
                for ctl in (f'min_bag_{criterion}',f'min_fill_{criterion}','fixed_bucket'):
                    base=[r for r in rows if r['fold']==fold and r['objective']==obj and r['cap']==10000000 and r['method']==ctl]
                    if not dp:continue
                    assert len(dp)==len(base)
                    p=[(x,y) for x,y in zip(dp,base) if x['complete'] and y['complete']]
                    paired.append(dict(fold=fold,objective=obj,criterion=criterion,control=ctl,both_complete=len(p),
                        dp_lower_work=sum(x['work']<y['work'] for x,y in p),equal_work=sum(x['work']==y['work'] for x,y in p),
                        dp_lower_bound=sum(y['bound'] is not None and x['bound']<y['bound'] for x,y in p),
                        median_work_ratio=median(x['work']/y['work'] for x,y in p) if p else None))
    out=dict(core_sha256=PINNED_CORE_SHA256,generated_actual_maps=len(map_versions),authored_source_pins=pins,external_actual_maps=len(external_versions),authored_sizes=bench.SIZES,authored_seeds=bench.SEEDS,
             trials=len(rows),oracle_count=oracle_count,oracle_slots=oracle_slots,exhaustive_order_oracles=order_oracles,selected_checks=selected_checks,wrong=0,
             actual_order_oracle_cases=actual_opt,summary=summary,paired=paired)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k not in ('summary','paired')})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
