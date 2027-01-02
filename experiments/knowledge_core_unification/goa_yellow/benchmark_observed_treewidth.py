"""Fresh finite width≤2 typed count vs streaming hash and simple separator."""
import argparse,json,math,itertools
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent,PatternSlot,ObservedPattern
from .observed_factorized import FactorizedIntent,FactorizedBudget,SelectedPattern,AtomIssue,read_factorized_patterns
from .observed_treewidth import TreewidthIntent,TreewidthBudget,read_treewidth_count
from .test_observed_treewidth import fixture,TOPO
from .test_observed_conjunctive import raw_oracle
from .benchmark_u16_context_transfer import load_reference
from .benchmark_u16_local_scale import LocalProbe,actual_slot

def raw_inventory(w,i):
    names=tuple(v.name for v in i.variables);domains={v.name:tuple(sorted(v.subjects)) for v in i.variables};tables=[];slots=[]
    for j,a in enumerate(i.atoms):
        role=w.schema[a.role];rel={}
        for x in i.variables[names.index(a.left)].subjects:
            raw=w.lookup(i.context,x,a.role);values={f.obj for f in raw};multi=not role.functional and len(values)>1
            matching=tuple(f for f in raw if a.source_group is None or f.source==a.source_group)
            allowed=tuple(f for f in matching if f.obj in domains[a.right] and (a.left!=a.right or f.obj==x))
            if role.functional and len(values)>1:status='functional_conflict';allowed=()
            elif not raw:status='open_world_missing'
            elif i.strict_singleton and multi:status='ambiguous_nonfunctional_slot';allowed=()
            elif not matching:status='requested_source_absent'
            elif not allowed:status='observed_outside_declared_pair_domain'
            else:status='observed_multi_branch' if multi else 'observed'
            for f in allowed:rel.setdefault((x,f.obj),[]).append(f.key)
            slots.append(PatternSlot(j,x,status,tuple(f.key for f in raw),tuple(f.key for f in allowed),multi))
        tables.append({k:tuple(v) for k,v in rel.items()})
    return names,domains,tuple(tables),tuple(slots)

def raw_count(w,i,limit):
    names,domains,tables,slots=raw_inventory(w,i);by={(s.atom,s.subject):s for s in slots}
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
    complete=all(len(t)==(len(domains[a.left]) if a.left==a.right else len(domains[a.left])*len(domains[a.right])) for a,t in zip(i.atoms,tables))
    count=0;out=[];chosen=[]
    if complete:
        count=math.prod(map(len,domains.values()))
        chosen.append(tuple(domains[x][0] for x in names))
        if count<=limit:out=[selection(t).observed for t in itertools.product(*(domains[x] for x in names))]
    else:
        # Independent raw fixed connected order, checks pair predicates
        # directly for every candidate (no bucket/tree/MRV join cache).
        adj={x:set() for x in names}
        for a in i.atoms:
            if a.left!=a.right:adj[a.left].add(a.right);adj[a.right].add(a.left)
        order=[]
        while len(order)<len(names):
            x=min((x for x in names if x not in order),key=lambda x:(-len(adj[x]&set(order)),-len(adj[x]),x));order.append(x)
        position={x:j for j,x in enumerate(order)};checks={x:[] for x in names}
        for a,t in zip(i.atoms,tables):checks[order[max(position[a.left],position[a.right])]].append((a,t))
        v={}
        def visit(j):
            nonlocal count,out
            if j==len(order):
                count+=1;t=tuple(v[x] for x in names)
                if len(chosen)<2:chosen.append(t)
                if count<=limit:out.append(selection(t).observed)
                elif count==limit+1:out=[]
                return
            x=order[j]
            for value in domains[x]:
                v[x]=value
                if all((v[a.left],v[a.right]) in table for a,table in checks[x]):visit(j+1)
            v.pop(x,None)
        visit(0)
    explicit=tuple(sorted(out,key=lambda p:p.subjects)) if count<=limit else None
    if math.prod(map(len,domains.values()))<=32768:
        q,s=raw_oracle(w,i);assert len(q)==count and s==slots and (q==explicit if count<=limit else explicit is None)
    chosen=tuple(dict.fromkeys(chosen+[tuple(domains[x][0] for x in names),tuple(domains[x][-1] for x in names)]))
    return count,slots,chosen,tuple(selection(t) for t in chosen),explicit,complete,(names,domains,tables)

def raw_small_tables(i,order,inventory,all_complete):
    """Independent exhaustive subtree message oracle on small domains or
    structural closed form only after checking every raw pair relation full."""
    names,domains,tables=inventory;pos={x:j for j,x in enumerate(order)}
    edges={frozenset((a.left,a.right)) for a in i.atoms if a.left!=a.right};seps=[];parents=[]
    for j,x in enumerate(order):
        adj={y for e in edges if x in e for y in e if y!=x}
        sep=tuple(y for y in order[j+1:] if y in adj);seps.append(sep);parents.append(pos[sep[0]] if sep else None)
        edges={e for e in edges if x not in e}
        if len(sep)==2:edges.add(frozenset(sep))
    collect=[]
    for j,sep in enumerate(seps):
        subtree={j};change=True
        while change:
            old=len(subtree);subtree.update(k for k,parent in enumerate(parents) if parent in subtree);change=len(subtree)!=old
        internal=tuple(order[k] for k in sorted(subtree));scope=internal+sep
        if all_complete:
            n=math.prod(len(domains[x]) for x in internal);table={t:n for t in itertools.product(*(domains[x] for x in sep))}
        elif math.prod(len(domains[x]) for x in scope)<=32768:
            atoms=[(a,t) for a,t in zip(i.atoms,tables) if min(pos[a.left],pos[a.right]) in subtree];table={}
            for assignment in itertools.product(*(domains[x] for x in scope)):
                v=dict(zip(scope,assignment))
                if all((v[a.left],v[a.right]) in t for a,t in atoms):
                    key=tuple(v[x] for x in sep);table[key]=table.get(key,0)+1
        else:return None
        collect.append((j,sep,tuple(sorted(table.items()))))
    return tuple(collect)

def run(a):
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('path5','star6','articulation','edge_chain','bridge','cycle_tail','repeated_self','triangle','square','path3','path4')
    caps=(16384,65536,262144,1000000,4000000,10000000);limits=TreewidthBudget()
    rows=[];oracle_count=oracle_slots=selected_checks=expanded_checks=table_checks=closed_form=small_cartesian=probe_runs=probe_lookups=probe_rows=0
    map_versions=set();external_versions=set()
    def process(w,i,order,fold,kind,binding,core=None,trace=False):
        nonlocal oracle_count,oracle_slots,selected_checks,expanded_checks,table_checks,closed_form,small_cartesian,probe_runs,probe_lookups,probe_rows
        count,slots,chosen,selected_truth,explicit,complete,inventory=raw_count(w,i,limits.pattern.max_patterns)
        oracle_count+=count;oracle_slots+=len(slots);closed_form+=int(complete);small_cartesian+=int(math.prod(len(v.subjects) for v in i.variables)<=32768)
        table_truth=raw_small_tables(i,order,inventory,complete)
        objectives=('count','tables_selected','all_expansion')
        for obj in objectives:
            intent=TreewidthIntent(i,order,obj=='tables_selected',chosen if obj=='tables_selected' else (),obj=='all_expansion')
            methods=('bucket',) if obj=='tables_selected' else ('bucket','stream_hash')
            for cap in caps if obj=='count' else (65536,262144,1000000,10000000):
                for m in methods:
                    if trace and obj=='count' and cap==10000000 and m=='bucket':
                        oracle={(s.subject,i.atoms[s.atom].role):actual_slot(w,i.context,s.subject,i.atoms[s.atom].role) for s in slots}
                        with LocalProbe(w,core) as probe:r=read_treewidth_count(binding,w,intent,budget=cap,method=m,limits=limits)
                        expected_lookups=2*len(oracle);expected_rows=2*sum(len(v[2]) for v in oracle.values())
                        probe.validate(expected_lookups,expected_rows,i.context,oracle)
                        probe_runs+=1;probe_lookups+=expected_lookups;probe_rows+=expected_rows
                    else:r=read_treewidth_count(binding,w,intent,budget=cap,method=m,limits=limits)
                    assert r.work_units<=cap and not (r.logical_proof or r.global_fact_completeness or r.execution_permitted or r.write_permitted)
                    if r.count_independently_verified:
                        assert (r.pattern_count,r.slots)==(count,slots)
                        assert r.decomposition_independently_verified and r.width<=2
                        assert {e.id for e in r.current_edges}=={eid for s in slots for eid in s.all_edge_ids}
                        if r.tables_independently_verified and table_truth is not None:
                            assert tuple((t.bag,t.separator,t.entries) for t in r.tables)==table_truth;table_checks+=sum(len(t.entries) for t in r.tables)
                        if r.selection_independently_verified:assert r.selected==selected_truth;selected_checks+=len(r.selected)
                        else:assert not r.selected
                        if r.expansion_independently_verified:assert explicit is not None and r.expanded_patterns==explicit;expanded_checks+=len(r.expanded_patterns)
                        else:assert not r.expanded_patterns
                    else:assert r.pattern_count is None and not(r.tables or r.current_edges or r.selected or r.expanded_patterns)
                    # Explicit parentheses to avoid conditional precedence
                    done=(r.count_independently_verified if obj=='count' else r.count_independently_verified and r.tables_independently_verified and r.selection_independently_verified if obj=='tables_selected' else r.count_independently_verified and r.expansion_independently_verified)
                    rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),objective=obj,cap=cap,method=m,complete=int(done),count_verified=int(r.count_independently_verified),count=count,width=r.width,cells=r.message_cells,work=r.work_units,**vars(r.cost)))
        if kind in ('triangle','square','path3','path4','author_triangle','author_square','author_path3','author_path4'):
            sep=('x1',) if kind.endswith('path3') else ('x1','x2') if kind.endswith('path4') else ('x0','x1') if len(i.variables)==3 else ('x0','x2')
            intent=FactorizedIntent(i,sep);fl=FactorizedBudget(pattern=limits.pattern)
            for cap in caps:
                r=read_factorized_patterns(binding,w,intent,budget=cap,method='separator_adaptive',qualification='support_keys',limits=fl)
                if r.count_independently_verified:assert (r.pattern_count,r.slots)==(count,slots)
                rows.append(dict(fold=fold,kind=kind,n=len(i.variables[0].subjects),objective='count',cap=cap,method='separator_support',complete=int(r.count_independently_verified),count_verified=int(r.count_independently_verified),count=count,width=None,cells=0,work=r.work_units,**vars(r.cost)))
    for fold in ('CAL','HELD'):
        for family,kind in enumerate(kinds):
            for j,(n,regime) in enumerate(((4,'dense'),(8,'filtered' if family%3==0 else 'skew'),(24,'functional' if family%2==0 else 'sparse'),(16 if len(TOPO[kind][1])>=5 else 32,'complete'))):
                seed=6834000+family*100+j+(90000 if fold=='HELD' else 0)
                w,i,order=fixture(c,seed,n,kind,regime);map_versions.add(w.version)
                if j==1 and family%3==0:i=PatternIntent(i.owner,i.generation,i.context,i.scope_version,i.variables,i.atoms,True)
                process(w,i,order,fold,kind,binding)
            print('generated',fold,kind,flush=True)
    core,tests,bench,worlds,pins=load_reference(a.reference,a.pins);binding=bind_hkb_read(core.read)
    for size in bench.SIZES:
        for seed in bench.SEEDS:
            split=worlds.generate(size,seed);w=split.visible;external_versions.add(w.version)
            for ctx in (tuple(split.vocab)[1],tuple(split.vocab)[3]):
                for kind,topology,roles in (
                    ('author_path5','path5',('a','b','d','a')),
                    ('author_articulation','articulation',('a','b','d','a','b','h')),
                    ('author_edge_chain','edge_chain',('a','b','d','a','b','d','a','h')),
                    ('author_triangle','triangle',('a','b','d')),
                    ('author_square','square',('a','b','d','h'))):
                    edges,order=TOPO[topology];names=tuple(split.vocab[ctx]);vs=tuple(PatternVariable(f'x{j}','node',names) for j in range(len(order)))
                    atoms=tuple(PatternAtom(f'x{l}',role,f'x{r}') for (l,r),role in zip(edges,roles))
                    i=PatternIntent('caller',w.version,ctx,w.scope_versions[ctx],vs,atoms)
                    process(w,i,tuple(f'x{j}' for j in order),'EXTERNAL',kind,binding,core,kind=='author_path5' and ctx==tuple(split.vocab)[1])
            print('external',size,seed,flush=True)
    summary=[]
    for fold in ('CAL','HELD','EXTERNAL'):
        families=('ALL',*kinds) if fold!='EXTERNAL' else ('ALL','author_path5','author_articulation','author_edge_chain','author_triangle','author_square')
        for fam in families:
            for obj in ('count','tables_selected','all_expansion'):
                for cap in caps:
                    for m in ('bucket','stream_hash','separator_support'):
                        s=[r for r in rows if r['fold']==fold and r['cap']==cap and r['method']==m and r['objective']==obj and (fam=='ALL' or r['kind']==fam)]
                        if not s:continue
                        v=[r for r in s if r['complete']]
                        summary.append(dict(fold=fold,kind=fam,objective=obj,cap=cap,method=m,attempts=len(s),complete=len(v),count_verified=sum(r['count_verified'] for r in s),patterns=sum(r['count'] for r in v),
                            median_work=median(r['work'] for r in s),median_complete_work=median(r['work'] for r in v) if v else None,median_cells=median(r['cells'] for r in v) if v else None,
                            **{f'median_{k}':median(r[k] for r in v) if v else None for k in ('index','join','independent_index','independent_join','extraction','verification','witness')}))
    out=dict(core_sha256=PINNED_CORE_SHA256,generated_actual_maps=len(map_versions),authored_source_pins=pins,external_actual_maps=len(external_versions),authored_sizes=bench.SIZES,authored_seeds=bench.SEEDS,
             trials=len(rows),oracle_count=oracle_count,oracle_slots=oracle_slots,closed_form_actual_full_relations=closed_form,small_cartesian_crosschecks=small_cartesian,selected_checks=selected_checks,
             expanded_pattern_checks=expanded_checks,independent_message_entry_checks=table_checks,wrong=0,
             instrumented=dict(runs=probe_runs,lookups=probe_lookups,row_validations=probe_rows,global_iteration=0),summary=summary)
    Path(a.json).write_text(json.dumps(out,indent=2)+'\n');print({k:v for k,v in out.items() if k!='summary'})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--reference',required=True);p.add_argument('--pins',required=True);p.add_argument('--json',required=True);run(p.parse_args())
