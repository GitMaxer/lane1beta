"""Fresh explicit cutset-conditioned finite observed count controls."""
import argparse,json,math,itertools
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_treewidth import TreewidthIntent,read_treewidth_count
from .observed_cutset import CutsetIntent,CutsetBudget,read_cutset_count
from .test_observed_cutset import fixture,TOPO
from .benchmark_observed_treewidth import raw_count
from .benchmark_u16_context_transfer import load_reference
from .benchmark_u16_local_scale import LocalProbe,actual_slot

def raw_conditions(i,cutset,order,inventory,complete):
    names,domains,tables=inventory;residual=set(order);adj={x:set() for x in order}
    for a in i.atoms:
        if a.left in residual and a.right in residual and a.left!=a.right:
            adj[a.left].add(a.right);adj[a.right].add(a.left)
    comps=[];left=set(order)
    while left:
        root=min(left);seen={root};front=[root]
        while front:
            x=front.pop()
            for y in adj[x]-seen:seen.add(y);front.append(y)
        left-=seen;comps.append(tuple(x for x in order if x in seen))
    comps.sort(key=lambda xs:order.index(xs[-1]));rows=[];total=0
    for key in itertools.product(*(domains[x] for x in cutset)):
        fixed=dict(zip(cutset,key))
        guard=all((fixed[a.left],fixed[a.right]) in t for a,t in zip(i.atoms,tables) if a.left in fixed and a.right in fixed)
        roots=[]
        if guard:
            for comp in comps:
                if complete:n=math.prod(len(domains[x]) for x in comp)
                else:
                    # Independent raw fixed connected DFS, with fixed cutset
                    # values and direct relation membership, no message reuse.
                    relevant=[(a,t) for a,t in zip(i.atoms,tables) if a.left in comp or a.right in comp]
                    traversal=[]
                    while len(traversal)<len(comp):
                        x=min((x for x in comp if x not in traversal),key=lambda x:(-len(adj[x]&set(traversal)),-len(adj[x]),x));traversal.append(x)
                    position={x:j for j,x in enumerate(traversal)};checks={x:[] for x in traversal}
                    for a,t in relevant:
                        v=tuple(x for x in (a.left,a.right) if x in position)
                        checks[max(v,key=position.get)].append((a,t))
                    n=0;v=dict(fixed)
                    def visit(j):
                        nonlocal n
                        if j==len(traversal):n+=1;return
                        x=traversal[j]
                        for y in domains[x]:
                            v[x]=y
                            if all((v[a.left],v[a.right]) in t for a,t in checks[x]):visit(j+1)
                        v.pop(x,None)
                    visit(0)
                roots.append((order.index(comp[-1]),n))
        value=1 if guard else 0
        for _,n in roots:value*=n
        rows.append((key,guard,value,tuple(roots)));total+=value
    return total,tuple(rows)

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=tuple(TOPO);caps=(16384,65536,262144,1000000,4000000,10000000);limits=CutsetBudget()
    rows=[];oracle_count=oracle_slots=oracle_conditions=oracle_components=selected_checks=expanded_checks=closed_form=small_cartesian=probe_runs=probe_lookups=probe_rows=0
    versions=set();external_versions=set()
    def process(w,i,cutset,order,fold,kind,binding,core=None,trace=False):
        nonlocal oracle_count,oracle_slots,oracle_conditions,oracle_components,selected_checks,expanded_checks,closed_form,small_cartesian,probe_runs,probe_lookups,probe_rows
        count,slots,chosen,truth_selected,explicit,complete,inventory=raw_count(w,i,limits.tree.pattern.max_patterns)
        n,conditions=raw_conditions(i,cutset,order,inventory,complete);assert n==count
        oracle_count+=count;oracle_slots+=len(slots);oracle_conditions+=len(conditions);oracle_components+=sum(len(z[3]) for z in conditions);closed_form+=int(complete)
        small_cartesian+=int(math.prod(len(v.subjects) for v in i.variables)<=32768)
        for obj in ('count','conditions_selected','all_expansion'):
            intent=CutsetIntent(i,cutset,order,obj=='conditions_selected',chosen if obj=='conditions_selected' else (),obj=='all_expansion')
            methods=('condition_bucket','condition_stream') if obj=='conditions_selected' else ('condition_bucket','condition_stream','direct_stream')
            for cap in caps if obj=='count' else (65536,262144,1000000,10000000):
                for m in methods:
                    if trace and obj=='count' and cap==10000000 and m=='condition_bucket':
                        oracle={(s.subject,i.atoms[s.atom].role):actual_slot(w,i.context,s.subject,i.atoms[s.atom].role) for s in slots}
                        with LocalProbe(w,core) as probe:r=read_cutset_count(binding,w,intent,budget=cap,method=m,limits=limits)
                        expected_lookups=2*len(oracle);expected_rows=2*sum(len(v[2]) for v in oracle.values())
                        probe.validate(expected_lookups,expected_rows,i.context,oracle)
                        probe_runs+=1;probe_lookups+=expected_lookups;probe_rows+=expected_rows
                    else:r=read_cutset_count(binding,w,intent,budget=cap,method=m,limits=limits)
                    assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                    if r.count_independently_verified:
                        assert (r.pattern_count,r.slots)==(count,slots)
                        if m!='direct_stream':assert r.condition_coverage_independently_verified and r.conditions_checked==r.cutset_universe==len(conditions)
                        if r.condition_output_independently_verified:
                            assert tuple((x.values,x.observed_guard_compatible,x.pattern_count,x.component_counts) for x in r.conditions)==conditions
                        else:assert not r.conditions
                        if r.selection_independently_verified:assert r.selected==truth_selected;selected_checks+=len(r.selected)
                        else:assert not r.selected
                        if r.expansion_independently_verified:assert explicit is not None and r.expanded_patterns==explicit;expanded_checks+=len(r.expanded_patterns)
                        else:assert not r.expanded_patterns
                    else:assert r.pattern_count is None and not(r.conditions or r.current_edges or r.selected or r.expanded_patterns)
                    done=(r.count_independently_verified if obj=='count' else r.count_independently_verified and r.condition_output_independently_verified and r.selection_independently_verified if obj=='conditions_selected' else r.count_independently_verified and r.expansion_independently_verified)
                    rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),objective=obj,cap=cap,method=m,complete=int(done),count_verified=int(r.count_independently_verified),count=count,width=r.residual_width,cells=r.message_cells,checked=r.conditions_checked,work=r.work_units,**vars(r.cost)))
        # Strong existing width2 exact count where original graph/order eligible.
        if kind in ('star6','articulation','self_cross'):
            full_order={'star6':('x1','x2','x3','x4','x5','x0'),'articulation':('x0','x1','x3','x4','x2'),'self_cross':('x0','x1','x2','x3','x4')}[kind]
            for obj in ('count','all_expansion'):
                task=TreewidthIntent(i,full_order,expand_all=obj=='all_expansion')
                for cap in caps if obj=='count' else (65536,262144,1000000,10000000):
                    r=read_treewidth_count(binding,w,task,budget=cap,limits=limits.tree)
                    if r.count_independently_verified:assert r.pattern_count==count
                    if r.expansion_independently_verified:assert r.expanded_patterns==explicit
                    done=r.count_independently_verified and (obj=='count' or r.expansion_independently_verified)
                    rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),objective=obj,cap=cap,method='direct_width2',complete=int(done),count_verified=int(r.count_independently_verified),count=count,width=r.width,cells=r.message_cells,checked=0,work=r.work_units,**vars(r.cost)))
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            for j,(n,regime) in enumerate(((4,'dense'),(8,'filtered' if family%3==0 else 'skew'),(16,'functional' if family%2==0 else 'sparse'),(16 if kind in ('k4_tail','k4_forest','overlap','wheel','star6','articulation') else 12,'complete'))):
                seed=10834000+family*100+j+(90000 if fold=='HELD' else 0)
                w,i,cutset,order=fixture(c,seed,n,kind,regime);versions.add(w.version)
                if j==1 and family%3==0:i=PatternIntent(i.owner,i.generation,i.context,i.scope_version,i.variables,i.atoms,True)
                process(w,i,cutset,order,fold,kind,binding)
            print('generated',fold,kind,flush=True)
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins);binding=bind_hkb_read(core.read)
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);w=split.visible;external_versions.add(w.version)
            for ctx in (tuple(split.vocab)[0],tuple(split.vocab)[2]):
                for kind,topology,roles in (
                    ('author_k4','k4',('a','b','d','a','b','h')),
                    ('author_overlap','overlap',('a','b','d','a','b','d','a','h')),
                    ('author_forest','k4_forest',('a','b','d','a','b','d','a','h'))):
                    topo,cutset,order=TOPO[topology];names=tuple(split.vocab[ctx][:16]);vs=tuple(PatternVariable(f'x{j}','node',names) for j in range(len(cutset)+len(order)))
                    atoms=tuple(PatternAtom(f'x{l}',role,f'x{r}') for (l,r),role in zip(topo,roles))
                    i=PatternIntent('caller',w.version,ctx,w.scope_versions[ctx],vs,atoms)
                    process(w,i,tuple(f'x{j}' for j in cutset),tuple(f'x{j}' for j in order),'EXTERNAL',kind,binding,core,kind=='author_k4' and ctx==tuple(split.vocab)[0])
            print('external',size,seed,flush=True)
    summary=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        families=('ALL',*kinds) if fold!='EXTERNAL' else ('ALL','author_k4','author_overlap','author_forest')
        for fam in families:
            for obj in ('count','conditions_selected','all_expansion'):
                for cap in caps:
                    for m in ('condition_bucket','condition_stream','direct_stream','direct_width2'):
                        s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and r['objective']==obj and (fam=='ALL' or r['kind']==fam)]
                        if not s:continue
                        v=[r for r in s if r['complete']]
                        summary.append(dict(fold=fold,kind=fam,objective=obj,cap=cap,method=m,attempts=len(s),complete=len(v),count_verified=sum(r['count_verified'] for r in s),patterns=sum(r['count'] for r in v),
                            median_work=median(r['work'] for r in s),median_complete_work=median(r['work'] for r in v) if v else None,median_cells=median(r['cells'] for r in v) if v else None,
                            checked_conditions=sum(r['checked'] for r in v),**{f'median_{k}':median(r[k] for r in v) if v else None for k in ('index','join','independent_index','independent_join','extraction','verification','witness')}))
    out=dict(core_sha256=PINNED_CORE_SHA256,generated_actual_maps=len(versions),authored_source_pins=pins,external_actual_maps=len(external_versions),authored_sizes=bench.SIZES,authored_seeds=bench.SEEDS,
             trials=len(rows),oracle_count=oracle_count,oracle_slots=oracle_slots,oracle_conditions=oracle_conditions,oracle_component_counts=oracle_components,closed_form_actual_full_relations=closed_form,
             small_cartesian_crosschecks=small_cartesian,selected_checks=selected_checks,expanded_pattern_checks=expanded_checks,wrong=0,
             instrumented=dict(runs=probe_runs,lookups=probe_lookups,row_validations=probe_rows,global_iteration=0),summary=summary)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='summary'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
