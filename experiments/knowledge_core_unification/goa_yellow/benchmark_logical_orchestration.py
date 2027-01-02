"""Actual HKB task-contract orchestration vs exact static intent controls."""
from dataclasses import replace
from collections import Counter
from hashlib import sha256
from pathlib import Path
import random,json
try:
    from .logical_orchestration import LogicalTask,orchestrate
    from .benchmark_proofs_hkb import load_core,OWNER
    from .benchmark_nested_reasoning import oracle as acyclic_oracle
    from .benchmark_recursive_reasoning import fixture as rec_fixture,oracle as rec_oracle,S
    from .benchmark_regular_recursive import scaling
    from .benchmark_recursive_portfolio import background
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin,CatalogBudget
    from .proofs import Query
except ImportError:
    from logical_orchestration import LogicalTask,orchestrate
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core,OWNER
    from experiments.knowledge_core_unification.goa_yellow.benchmark_nested_reasoning import oracle as acyclic_oracle
    from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import fixture as rec_fixture,oracle as rec_oracle,S
    from experiments.knowledge_core_unification.goa_yellow.benchmark_regular_recursive import scaling
    from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_portfolio import background
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin,CatalogBudget
    from experiments.knowledge_core_unification.goa_yellow.proofs import Query

FAMILIES=('direct','direct_unknown','flat','flat_union','flat_unknown','flat_conflict','nested','nested_unknown','nested_conflict','recursive','recursive_unknown')
CAPS=(512,2048,8192,32768)
POLICIES=('auto','explicit_static','cold_nested','cold_recursive')
CB=CatalogBudget(max_work_units=1000000,max_catalog_laws=1024,max_selected_laws=32,max_dependency_roles=1024,max_dependency_depth=16)

def make(binding,h,seed,family,n):
    rng=random.Random(seed*113+n)
    if family.startswith('recursive'):
        if family=='recursive' and seed%2:w,q,laws=scaling(h,n,'branch' if seed%3 else 'cycle',2+seed%2)
        else:w,q,laws=rec_fixture(h,n,[(i,i+1) for i in range(n-1)]+[(i,i+2) for i in range(1,n-2) if rng.random()<.3],direction='right',seed=family!='recursive_unknown')
        status,vals=rec_oracle(w,q,laws);expect=(status,tuple(sorted((v,'observed' if s=='observed' else 'conditional') for v,s in vals.items())))
    else:
        entities={f'x{i}':'T' for i in range(n+5)}|{'yes':'Flag','no':'Flag'}
        roles=(h.Role('x','T','T',family in ('flat_conflict','nested_conflict')),h.Role('y','T','T',False),h.Role('z','T','T',False),h.Role('mid','T','T',False),h.Role('h','T','T',False),h.Role('g','T','Flag',True))
        rows=[('x0','x','x1','s0')];laws=()
        if family in ('direct','flat_union'):rows += [('x0','h','x2','s_direct')]
        if family.startswith('flat'):laws=(h.Law('L',('x','y'),'h',guard=('g','yes') if seed%4==0 else None),)
        elif family.startswith('nested'):laws=(h.Law('L0',('x','y'),'mid'),h.Law('L1',('mid','z'),'h',guard=('g','yes') if seed%4==0 else None))
        if seed%4==0:rows.append(('x0','g','yes','g0'))
        if family not in ('flat_unknown','nested_unknown'):
            for i in range(2,n+2):
                if rng.random()<.7:rows.append(('x1','y',f'x{i}',f's{i%3}'))
                if rng.random()<.7:rows.append((f'x{i}','z',f'x{rng.randrange(2,n+2)}',f's{i%5}'))
        if family in ('flat_conflict','nested_conflict'):rows.append(('x0','x','x3','s_conflict'))
        if family.startswith('flat') and seed%3==0:laws+= (h.Law('L2',('x','z'),'h'),)
        rows=[h.Fact(f'f{seed}_{i}',S,a,p,b,s) for i,(a,p,b,s) in enumerate(rows)]
        w=h.Map(entities,roles,tuple(rows));q=Query('x0','h');status,vals=acyclic_oracle(w,q,laws);expect=('conflict' if status=='refused' else status,tuple(sorted(vals.items())))
    bg=(0,12,48)[seed%3];w,laws=background(h,w,laws,bg)
    pin,pc=caller_catalog_pin(binding,w,laws,owner=OWNER,context=S,budget=CB)
    return w,LogicalTask(pin,laws,q),pc,expect

def evaluate(binding,c,cap,policy,family,diagnostics=False):
    w,t,pc,expect=c
    if pc>cap:return {'qualified':0,'work':cap,'diagnostic':0,'diagnostic_work':0,'unsafe':0,'operator':'none','status':'pin_budget','_primary':None,'_values':()}
    if policy=='explicit_static':policy='cold_recursive' if family.startswith('recursive') else 'explicit_flat' if family.startswith('flat') else 'cold_nested' if family.startswith('nested') else 'auto'
    r=orchestrate(binding,w,replace(t,diagnostics='both' if diagnostics else 'none'),budget=cap-pc,policy=policy)
    assert r.work+pc<=cap and not r.execution_permitted and not r.write_permitted
    exact=int(r.primary_qualified and (r.status,r.values)==expect)
    if r.primary_qualified and not exact:raise AssertionError(('oracle_mismatch',family,policy,expect,r.status,r.values,r.reason))
    if not r.primary_qualified:assert r.primary is None and not r.values and r.diagnostic is None
    if r.diagnostic:assert r.diagnostic.hypothesis_only and not r.diagnostic.execution_permitted and not r.diagnostic.write_permitted
    return {'qualified':exact,'work':pc+r.work,'diagnostic':int(bool(r.diagnostic and r.diagnostic.result is not None)),'diagnostic_work':r.diagnostic_work,'unsafe':0,'operator':r.operator,'status':r.status,'_primary':r.primary,'_values':r.values}

def panel(binding,h,seeds,sizes):
    rows=[];diag=Counter();route_counts=Counter()
    for seed in seeds:
        for f in FAMILIES:
            for n in sizes:
                c=make(binding,h,seed,f,n);version=c[0].version
                for cap in CAPS:
                    arms={p:evaluate(binding,c,cap,p,f) for p in POLICIES}
                    if c[3][0] in ('unknown','conflict'):
                        d=evaluate(binding,c,cap,'auto',f,True);base=arms['auto']
                        assert d['_primary']==base['_primary'] and d['_values']==base['_values'] and d['qualified']==base['qualified']
                        diag['attempts']+=1;diag['primary_qualified']+=base['qualified'];diag['qualified_diagnostics']+=d['diagnostic'];diag['diagnostic_work']+=d['diagnostic_work'];diag['primary_parity']+=1
                    for p,r in arms.items():
                        route_counts[p+':'+r['operator']]+=1;r.pop('_primary',None);r.pop('_values',None)
                    assert c[0].version==version;rows.append((seed,f,n,cap,arms))
    def summary(rr):return {p:{k:sum(r[4][p][k] for r in rr) for k in ('qualified','work','unsafe')}|{'queries':len(rr)} for p in POLICIES}
    regress={}
    for seed,f,n,cap,arms in rows:
        for k in ('owner:'+str(seed),'family:'+f,'size:'+str(n),'cap:'+str(cap)):
            v=regress.setdefault(k,[0,0]);v[0]+=arms['explicit_static']['qualified'];v[1]+=arms['auto']['qualified']
    return {'summary':summary(rows),'route_counts':dict(route_counts),'diagnostic':dict(diag),'by_family':{f:summary([r for r in rows if r[1]==f]) for f in FAMILIES},'by_cap':{str(c):summary([r for r in rows if r[3]==c]) for c in CAPS},'subgroup_regressions_vs_explicit':{k:v for k,v in regress.items() if v[1]<v[0]},'seeds':tuple(seeds),'sizes':sizes}

def run(h):
    b=bind_hkb_read(h.read);a=panel(b,h,range(321101,321105),(9,17));c=panel(b,h,range(322201,322204),(13,29))
    return {'source_sha256':sha256(Path(__file__).with_name('logical_orchestration.py').read_bytes()).hexdigest(),'primary':a,'confirmation':c,'scope':'actual pinned HKB explicit catalog; flat observed union + independent check, acyclic nested, exact recursive portfolio; no native/write or adaptive learned activation'}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();r=run(load_core(a.hkb_core));out=json.dumps(r,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
