"""Fresh actual HKB recursive portfolio admission vs strong and known-shape controls."""
import argparse,json,random
from itertools import product
from collections import Counter
from functools import partial
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import oracle,actual,FULL,S,fixture
from .benchmark_left_regular import scaling as left_scaling
from .benchmark_regular_recursive import scaling as right_scaling
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .linear_recursive import certified_linear_read
from .left_regular import certified_left_regular_read
from .regular_recursive import certified_regular_read
from .recursive_portfolio import classify_recursive,recursive_portfolio_read

METHODS={'generic':certified_recursive_read,'narrow':certified_linear_read,'left_global':partial(certified_left_regular_read,global_suffix=True),'right_regular':certified_regular_read}

def sem(r,op):return actual(r) if op=='generic' else (r.status,{v.object:v.status for v in r.values})

def mk(core,family,n,seed):
    rng=random.Random(seed)
    if family in ('left_regular','right_regular'):
        k=2+seed%2;variant=('chain','branch','dense','guarded')[seed%4]
        return (left_scaling if family=='left_regular' else right_scaling)(core,n,variant,k)
    es=[(i,i+1) for i in range(n-1)];es.extend((i,j) for i,j in product(range(n),repeat=2) if rng.random()<(.015 if n>24 else .07))
    es=sorted(set(es))
    ori='right' if family=='narrow_right' else 'left';w,q,laws=fixture(core,n,es,direction=ori,extra=[('x0','reach','x1','external')])
    if family.startswith('narrow'):return w,q,laws
    if family=='both_regular':return w,q,(core.Law('fold',('step',),'reach'),core.Law('back',('reach',),'step'),core.Law('seed',('edge',),'reach'),core.Law('alt',('jump',),'step'))
    if family=='mixed_general':return w,q,(core.Law('fold',('step',),'reach'),core.Law('left',('reach','edge'),'step'),core.Law('right',('edge','reach'),'step'),core.Law('seed',('edge',),'reach'))
    if family=='functional_extensional':
        rows=[f for f in w.facts if f.role!='edge']+[core.Fact(f'fe{i}',S,f'x{i}','edge',f'x{i+1}','src') for i in range(n-1)]
        roles=tuple(core.Role(r.name,r.domain,r.target,True if r.name=='edge' else r.functional) for r in w.roles);w=core.Map(w.entities,roles,tuple(rows));return w,q,laws
    if family=='acyclic':return w,q,(core.Law('seed',('edge',),'reach'),)
    raise ValueError(family)

def background(core,w,laws,count):
    if not count:return w,laws
    entities=dict(w.entities)|{'bgA':'BG','bgB':'BG'};roles=(*w.roles,core.Role('bgEdge','BG','BG',False),*(core.Role(f'bg{i}','BG','BG',False) for i in range(count)))
    facts=(*w.facts,core.Fact('bg_edge','background','bgA','bgEdge','bgB','bg'),*(core.Fact(f'bg_fact{i}','background','bgA',f'bg{i}','bgB','bg') for i in range(count)))
    all_laws=(*laws,*(core.Law(f'bg_law{i}',('bgEdge',),f'bg{i}',sources=('bg_training',),fit_versions=(('background','stale'),) if i%7==0 else ()) for i in range(count)))
    return core.Map(entities,roles,facts),all_laws

EXPECTED={'narrow_left':'narrow','narrow_right':'narrow','left_regular':'left_global','right_regular':'right_regular','both_regular':'left_global','mixed_general':'generic','functional_extensional':'generic','acyclic':'generic'}

def run(core):
    b=bind_hkb_read(core.read);errors=[];rows=[];caps=(1024,4096,16384,65536,262144,1000000);wins={str(c):Counter() for c in caps}
    for i,(family,size,rep) in enumerate(product(EXPECTED,('small','large'),range(6))):
        seed=87000+i*23+rep;n=(6+rep*2) if size=='small' else (24+rep*12)
        w,q,laws=mk(core,family,n,seed);bg=(0,24,96)[rep%3];w,laws=background(core,w,laws,bg);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=oracle(w,q,tuple(l for l in laws if not l.head.startswith('bg')));op=EXPECTED[family]
        adm=classify_recursive(b,w,pin,q,laws,budget=FULL)
        if adm.status!='admitted' or adm.preferred!=op:errors.append((family,size,rep,'wrong_shape',adm.kind,adm.preferred,op,adm.reason))
        row={'family':family,'size':size,'n':n,'background_laws':bg,'shape':adm.kind,'expected_operator':op,'admission_work':adm.work,'catalog_work':adm.catalog_work,'eligible':adm.eligible}
        def attempt(method,cap):
            if method=='generic':r=certified_recursive_read(b,w,pin,q,laws,total_work_units=cap,budget=FULL);return r,'generic',r.work
            if method=='known_shape':r=METHODS[op](b,w,pin,q,laws,total_work_units=cap,budget=FULL);return r,op,r.work
            if method=='portfolio':
                r=recursive_portfolio_read(b,w,pin,q,laws,total_work_units=cap,budget=FULL);return r,r.operator,r.work
            # Strong duplicate-admission baseline: exact shape first then fresh
            # selected cold read, charge both, no external receipt bypass.
            a=classify_recursive(b,w,pin,q,laws,budget=replace(FULL,max_work_units=cap))
            if a.status!='admitted':return None,None,a.work
            r=METHODS[a.preferred](b,w,pin,q,laws,total_work_units=cap-a.work,budget=FULL);return r,a.preferred,a.work+r.work
        for method in ('generic','known_shape','portfolio','duplicate_admission'):
            r,sel,total=attempt(method,FULL.max_work_units);row[method]={'complete':bool(r and r.complete),'work':total,'operator':sel,'reason':r.reason if r else 'admission_deferred'}
            if r and r.complete and sem(r.result,sel)!=expected:errors.append((row,'full_mismatch',method))
            if method=='portfolio' and r and r.fallback_reason is not None:errors.append((row,'unexpected_shape_fallback'))
            for cap in caps:
                x,sel,total=attempt(method,cap)
                if total>cap:errors.append((row,method,cap,'overspend'))
                if x and x.complete:
                    wins[str(cap)][method]+=1
                    if sem(x.result,sel)!=expected:errors.append((row,method,cap,'wrong_result'))
                elif x and x.result is not None:errors.append((row,method,cap,'uncertified_exposed'))
        rows.append(row)
    negatives=[]
    for name,w,q,laws in [('functional_derived',*fixture(core,6,[(0,1)],functional=True)),('stale_relevant',*fixture(core,6,[(0,1)],stale=True)),('current_guard_conflict',*fixture(core,6,[(0,1)],direction='right',guarded=True,guards=[(0,'yes'),(0,'no')]))]:
        pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);r=recursive_portfolio_read(b,w,pin,q,laws,total_work_units=FULL.max_work_units,budget=FULL)
        if r.complete or r.result is not None or r.fallback_reason is not None or r.status!='refused':errors.append((name,'unsafe_fallback_or_result'))
        negatives.append({'name':name,'status':r.status,'reason':r.reason,'admission':r.admission.status,'operator':r.operator,'work':r.work})
    # Catalog omission and mismatch: exact caller pin disallows a smaller list.
    w,q,laws=fixture(core,6,[(0,1)],direction='right');pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);r=recursive_portfolio_read(b,w,pin,q,laws[:-1],total_work_units=FULL.max_work_units,budget=FULL)
    if r.complete or r.operator is not None or r.status!='refused':errors.append(('omitted_catalog','unsafe_admission'))
    negatives.append({'name':'omitted_catalog','status':r.status,'reason':r.reason,'admission':r.admission.status,'operator':r.operator,'work':r.work})
    return {'fresh_cases':len(rows),'shape_labels_exact':len(rows)-sum(1 for x in errors if 'wrong_shape' in x),'equal_pooled_certified_caps':wins,'rows':rows,'negative_controls':negatives,'errors':errors}

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2));assert not r['errors']
if __name__=='__main__':main()
