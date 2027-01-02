"""Fresh actual HKB paid declaration reuse vs current auto and known shape."""
from dataclasses import replace
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json,random
try:
    from .samecall_logical_reuse import orchestrate_reused
    from .benchmark_logical_orchestration import make as base_make,evaluate,FAMILIES,CB,S
    from .logical_orchestration import LogicalTask,orchestrate
    from .benchmark_recursive_portfolio import mk,background
    from .benchmark_recursive_reasoning import oracle
    from .benchmark_proofs_hkb import load_core,OWNER
    from .hkb_direct import bind_hkb_read
    from .law_catalog import caller_catalog_pin
except ImportError:
    from samecall_logical_reuse import orchestrate_reused
    from benchmark_logical_orchestration import make as base_make,evaluate,FAMILIES,CB,S
    from logical_orchestration import LogicalTask,orchestrate
    from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_portfolio import mk,background
    from experiments.knowledge_core_unification.goa_yellow.benchmark_recursive_reasoning import oracle
    from experiments.knowledge_core_unification.goa_yellow.benchmark_proofs_hkb import load_core,OWNER
    from experiments.knowledge_core_unification.goa_yellow.hkb_direct import bind_hkb_read
    from experiments.knowledge_core_unification.goa_yellow.law_catalog import caller_catalog_pin

FAMILIES=(*FAMILIES,'recursive_mixed','recursive_left','recursive_both')
CAPS=(512,2048,8192,32768,131072)
POLICIES=('auto','explicit_static','cold_nested','cold_recursive','samecall')

def make(b,h,seed,f,n):
    if f in ('recursive_mixed','recursive_left','recursive_both'):
        w,q,laws=mk(h,{'recursive_mixed':'mixed_general','recursive_left':'left_regular','recursive_both':'both_regular'}[f],n,seed)
        status,vals=oracle(w,q,laws);expect=(status,tuple(sorted((v,'observed' if s=='observed' else 'conditional') for v,s in vals.items())))
        t=LogicalTask(caller_catalog_pin(b,w,laws,owner=OWNER,context=S,budget=CB)[0],laws,q)
    else:w,t,_,expect=base_make(b,h,seed,f,n)
    # Add disjoint current declaration background including mutually cyclic
    # roles and stale unrelated law. Exact current full catalog pin required.
    noise=(0,48,192)[seed%3]
    if noise:
        # Base fixture may already own 'bg'; use independent namespace.
        roles=(*w.roles,h.Role('isolated_a','T','T',False),h.Role('isolated_b','T','T',False),*(h.Role(f'isolated_{i}','T','T',False) for i in range(noise)))
        # Actual fixture may use multiple entity types; unused declared role
        # schemas still valid and isolated from query closure.
        laws=(*t.laws,h.Law('isolated_cycle_1',('isolated_b',),'isolated_a',fit_versions=((S,'stale'),)),h.Law('isolated_cycle_2',('isolated_a',),'isolated_b'),*(h.Law(f'isolated_law_{i}',('isolated_a',),f'isolated_{i}') for i in range(noise)))
        w=h.Map(dict(w.entities),roles,w.facts);t=replace(t,laws=laws)
    pin,pc=caller_catalog_pin(b,w,t.laws,owner=OWNER,context=S,budget=CB);t=replace(t,pin=pin)
    return w,t,pc,expect

def samecall(b,c,cap,diagnostics=False):
    w,t,pc,expect=c
    if pc>cap:return {'qualified':0,'work':cap,'diagnostic':0,'diagnostic_work':0,'unsafe':0,'operator':'none','status':'pin_budget','_primary':None,'_values':()}
    r=orchestrate_reused(b,w,replace(t,diagnostics='both' if diagnostics else 'none'),budget=cap-pc)
    assert r.work+pc<=cap and not r.execution_permitted and not r.write_permitted
    exact=int(r.primary_qualified and (r.status,r.values)==expect)
    if r.primary_qualified and not exact:raise AssertionError(('oracle_mismatch',expect,r.status,r.values,r.reason))
    if not r.primary_qualified:assert r.primary is None and not r.values and r.diagnostic is None
    return {'qualified':exact,'work':pc+r.work,'diagnostic':int(bool(r.diagnostic and r.diagnostic.result is not None)),'diagnostic_work':r.diagnostic_work,'unsafe':0,'operator':r.operator,'status':r.status,'_primary':r.primary,'_values':r.values}

def panel(b,h,seeds,sizes,families):
    rows=[];diag=Counter();parity=Counter();byroute=Counter()
    for seed in seeds:
        for f in families:
            for n in sizes:
                c=make(b,h,seed,f,n);version=c[0].version
                for cap in CAPS:
                    arms={p:evaluate(b,c,cap,p,f) for p in POLICIES[:-1]};arms['samecall']=samecall(b,c,cap)
                    x,y=arms['auto'],arms['samecall']
                    if x['qualified'] and y['qualified']:
                        assert x['_values']==y['_values'] and x['status']==y['status'];parity['semantic_paired']+=1
                        if x['operator']=='recursive' and y['operator']=='recursive':
                            a=x['_primary'];d=y['_primary'];assert a.operator==d.operator and a.admission.selected_laws==d.admission.selected_laws and a.admission.recursive_roles==d.admission.recursive_roles;parity['recursive_admission_paired']+=1
                    if c[3][0] in ('unknown','conflict'):
                        d=samecall(b,c,cap,True);assert d['_primary']==y['_primary'] and d['_values']==y['_values'] and d['qualified']==y['qualified'];diag['attempts']+=1;diag['primary_parity']+=1;diag['primary_qualified']+=y['qualified'];diag['qualified_diagnostics']+=d['diagnostic'];diag['diagnostic_work']+=d['diagnostic_work']
                    for p,r in arms.items():byroute[p+':'+r['operator']]+=1;r.pop('_primary',None);r.pop('_values',None)
                    assert version==c[0].version;rows.append((seed,f,n,cap,arms))
    def summary(rr):return {p:{k:sum(r[4][p][k] for r in rr) for k in ('qualified','work','unsafe')}|{'queries':len(rr)} for p in POLICIES}
    regress={}
    for control in ('auto','explicit_static'):
        g={}
        for seed,f,n,cap,arms in rows:
            for k in ('owner:'+str(seed),'family:'+f,'size:'+str(n),'cap:'+str(cap),'background:'+str(seed%3)):
                x=g.setdefault(k,[0,0]);x[0]+=arms[control]['qualified'];x[1]+=arms['samecall']['qualified']
        regress[control]={k:v for k,v in g.items() if v[1]<v[0]}
    return {'summary':summary(rows),'diagnostic':dict(diag),'parity':dict(parity),'routes':dict(byroute),'subgroup_regressions':regress,'by_family':{f:summary([r for r in rows if r[1]==f]) for f in families},'by_cap':{str(c):summary([r for r in rows if r[3]==c]) for c in CAPS},'by_background':{str(k):summary([r for r in rows if r[0]%3==k]) for k in range(3)},'seeds':tuple(seeds),'sizes':sizes}

def run(h):
    b=bind_hkb_read(h.read);a=panel(b,h,range(323101,323104),(9,17),FAMILIES);c=panel(b,h,range(324201,324204),(13,29),FAMILIES)
    return {'source_sha256':sha256(Path(__file__).with_name('samecall_logical_reuse.py').read_bytes()).hexdigest(),'primary':a,'confirmation':c,'scope':'actual pinned HKB same-call private paid declarations; original independent full current verification; flat/nested/diagnostics retained'}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--output');a=p.parse_args();d=run(load_core(a.hkb_core));out=json.dumps(d,indent=2,sort_keys=True)
    if a.output:Path(a.output).write_text(out+'\n')
    print(out)
