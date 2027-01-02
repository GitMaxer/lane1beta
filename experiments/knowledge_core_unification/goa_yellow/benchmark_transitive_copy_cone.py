"""Independent actual one-way copy cones; root-only semantics vs generic/SCC."""
import argparse,json,random
from itertools import product
from collections import Counter
from dataclasses import replace
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_transitive_copy_scc import finite_oracle,scaling as scc_scaling
from .test_transitive_copy_cone import fixture
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .recursive_reasoning import certified_recursive_read
from .transitive_copy_scc import certified_transitive_scc_read
from .transitive_copy_cone import certified_transitive_copy_cone_read,expand_copy_cone_witness,verify_expanded_copy_cone_witness


def fresh(c,seed):
    rng=random.Random(seed);n=rng.randrange(3,10);rn=rng.randrange(2,6);ln=rng.randrange(1,7);hs=[f'h{i}' for i in range(rn)];ls=[f'l{i}' for i in range(ln)];roles=hs+ls
    edges=[(a,b) for a,b in product(range(n),repeat=2) if rng.random()<rng.uniform(.05,.25)];guards=[(a,rng.choice(('yes','no'))) for a in range(n) if rng.random()<.70]
    extra=[(f'x{a}',rng.choice(roles),f'x{d}','actual-observed-role') for a,d in product(range(n),repeat=2) if rng.random()<.07]
    for a in range(n):
        if rng.random()<.4:extra.extend(((f'x{a}','p',f'y{a}','typed-left'),(f'y{a}','q',f'x{rng.randrange(n)}','typed-right')))
    w,q,laws=fixture(c,n,root_n=rn,lower_n=ln,edges=edges,guarded=seed%2==0,guards=guards,extra=extra,cross=seed%3!=0,base_terminal=seed%7!=0)
    # Varied root copy shortcuts and lower import DAG/cycles, never add copy
    # direction from root into lower. Cross pure concatenation may connect
    # lower and root roles in dependencies but cannot add reverse copy.
    a,d=rng.sample(hs,2);laws+=(c.Law('root-shortcut',(a,),d),)
    if ln>1:
        a,d=rng.sample(ls,2);laws+=(c.Law('lower-copy-extra',(a,),d),)
    if seed%3==0:laws+=(c.Law('direct-import-extra',(ls[-1],),rng.choice(hs)),)
    for j in range(1+seed%3):
        head=rng.choice(roles);rest=[r for r in roles if r!=head];laws+=(c.Law(f'cross-concat{j}',tuple(rng.choice(rest) for _ in range(rng.randrange(2,5))),head),)
    # Keep every selected lower role intensional (otherwise a unary copy
    # to an extensional observation becomes terminal, legitimate but not a
    # one-way intensional cone). At most one extra terminal needed here.
    defined={l.head for l in laws}
    for r in ls:
        if r not in defined:laws+=(c.Law('empty-terminal-'+r,('edge',),r),)
    if seed%7==0:
        w=c.Map(w.entities,w.roles+(c.Role('aux','T','T',False),c.Role('auxleaf','T','T',False)),w.facts+(c.Fact('other-row','other','x0','h0','x1','foreign-scope'),));laws+=(c.Law('unrelated-stale',('auxleaf',),'aux',fit_versions=(('other','stale'),)),)
    if seed%5==0 and S in w.scope_versions:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) if l.key!='unrelated-stale' and rng.random()<.3 else l for l in laws)
    q=Query(f'x{rng.randrange(n)}',rng.choice(hs));target=f'x{rng.randrange(n)}';lower=Query(q.subject,rng.choice(ls))
    return w,q,laws,target,lower


def scaling(c,n,r,l,reg,seed):
    rng=random.Random(seed);edges=[(i,i+1) for i in range(n-1)];guarded=reg=='guarded';guards=[];extra=[]
    if reg=='cycle':edges.append((n-1,0))
    if reg in ('branch','guarded'):edges.extend((i,i+3) for i in range(n-3))
    if reg=='dense':edges.extend((i,j) for i,j in product(range(n),repeat=2) if rng.random()<.06)
    if reg=='typed':
        z=[]
        for i,j in edges:
            if i%3==0:extra.append((f'x{i}',f'l{i%l}',f'x{j}','actual-lower-observed'))
            elif i%3==1:extra.extend(((f'x{i}','p',f'y{i}','typed-left'),(f'y{i}','q',f'x{j}','typed-right')))
            else:z.append((i,j))
        edges=z
    if guarded:
        guards=[(i,'yes' if i%9 else 'no') for i in range(n) if i%11]
        extra.extend((f'x{i}',f'l{i%l}',f'x{i+1}','actual-lower-role') for i in range(n-1) if i%11==0 or i%9==0)
    extra.extend((f'x{i}',f'h{i%r}',f'x{i+1}','actual-root-or-copy') for i in range(0,n-1,19))
    w,q,laws=fixture(c,n,root_n=r,lower_n=l,edges=edges,guarded=guarded,guards=guards,extra=extra,cross=True)
    # Extra cross-component pure declaration (not a copy): root cone theorem
    # permits it without claiming lower relations equal to the root.
    laws+=(c.Law('lower-cross-root',('h0','h1'),'l0'),c.Law('root-pure-four',('l0','l1','l0','l1'),'h0'))
    return w,q,laws,f'x{n-1}',None


def run(c):
    b=bind_hkb_read(c.read);cases=[];rows=[];tot=Counter();caps=(1024,4096,16384,65536,262144,1000000);coverage={str(cap):Counter() for cap in caps}
    for i in range(160):
        seed=21104713+373*i;cases.append((seed,'small',0,*fresh(c,seed)))
    for i,(n,(r,l),reg) in enumerate(product((12,24,48,96),((2,2),(4,4)),('chain','cycle','branch','dense','guarded','typed'))):
        seed=22177119+i*313;cases.append((seed,reg,n,*scaling(c,n,r,l,reg,seed)))
    for i,(n,r,reg) in enumerate(product((8,16,32,64),(2,4),('chain','cycle','typed'))):
        seed=23122183+i*337;w,q,laws,target=scc_scaling(c,n,r,reg,seed);cases.append((seed,'full_scc_control',n,w,q,laws,target,None))
    for i,(seed,reg,n,w,q,laws,target,lower) in enumerate(cases):
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=finite_oracle(w,q,laws);row={'seed':seed,'regime':reg,'n':n,'expected_values':len(expected[1])}
        x=certified_transitive_copy_cone_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL)
        assert x.complete,(seed,reg,x.reason)
        assert (x.status,{v.object:v.status for v in x.result.compact.values})==expected
        assert bool(x.result.lower_roles)==(reg!='full_scc_control') and x.result.root_relation_only and not x.result.lower_roles_equal_root_claimed
        tot['actual_worlds']+=1;tot['exact_root_oracle_checks']+=1
        row['cone']={'complete':True,'work':x.work,'read':x.read_work,'verify':x.verification_work,'compact_entries':len(x.result.compact.tree)+len(x.result.compact.values)+int(x.result.compact.root_cycle is not None),'root_roles':len(x.result.root_copy_scc),'lower_roles':len(x.result.lower_roles),'max_rank_bound':max((v.rank_bound for v in x.result.compact.values),default=0)}
        s=certified_transitive_scc_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL);row['old_SCC']={'complete':s.complete,'work':s.work,'reason':s.reason}
        if reg=='full_scc_control':assert s.complete and (s.status,{v.object:v.status for v in s.result.values})==expected;tot['old_scc_exact_checks']+=1
        else:assert not s.complete and s.status=='ineligible';tot['old_scc_explicit_ineligible']+=1
        for m in ('delta','dirty_scan','scan'):
            z=certified_recursive_read(b,w,p,q,laws,total_work_units=1000000,budget=FULL,method=m)
            row[m]={'complete':z.complete,'work':z.work,'reason':z.reason}
            if z.complete:
                assert (z.status,{v:z.result.nodes[j].kind for v,j in z.result.values})==expected and z.result.missing_guards==x.result.compact.missing_guards
                tot['generic_exact_checks']+=1;row[m]['nodes']=len(z.result.nodes)
        if lower is not None:
            lp,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);low_expected=finite_oracle(w,lower,laws);z=certified_transitive_copy_cone_read(b,w,lp,lower,laws,total_work_units=1000000,budget=FULL);g=certified_recursive_read(b,w,lp,lower,laws,total_work_units=1000000,budget=FULL)
            assert g.complete and (g.status,{v:g.result.nodes[j].kind for v,j in g.result.values})==low_expected
            if z.complete:assert (z.status,{v.object:v.status for v in z.result.compact.values})==low_expected;tot['lower_own_qualified_exact']+=1
            else:assert z.status in ('ineligible','refused');tot['lower_not_admitted']+=1
            distinct=low_expected!=expected;tot['lower_root_outputs_distinct']+=distinct;tot['lower_root_queries']+=1
            row['lower_query']={'admitted':z.complete,'reason':z.reason,'distinct_root_output':distinct,'generic_values':len(low_expected[1])}
        selected=list(expected[1]) if reg=='small' else [target] if target in expected[1] else []
        aw=vw=nodes=rank=0
        for v in selected:
            z=expand_copy_cone_witness(x.result,v,total_work_units=1000000,budget=FULL);assert z.complete,z.reason
            a=verify_expanded_copy_cone_witness(b,w,laws,x.result,z,pin=p,query=q,budget=FULL);assert a.ok,a.reason
            tot['actual_expanded_root_witnesses']+=1;aw+=z.work;vw+=a.work;nodes+=len(z.nodes);rank=max(rank,z.nodes[-1].rank)
        row['selected_witnesses']={'count':len(selected),'expand_work':aw,'verify_work':vw,'nodes':nodes,'max_actual_rank':rank,'base_plus_witness':x.work+aw+vw,'scope':'all small values; predetermined far scaling/control target if available'}
        for cap in caps:
            for m in ('cone','old_SCC','delta','dirty_scan','scan'):
                a=row[m]
                if a['complete'] and a['work']<=cap:coverage[str(cap)][m]+=1
        if i%10==0:
            for cap in caps[:-1]:
                z=certified_transitive_copy_cone_read(b,w,p,q,laws,total_work_units=cap,budget=FULL);assert z.complete==(x.work<=cap) and z.work<=cap and (z.complete or z.result is None);tot['actual_cone_cap_replays']+=1
                g=certified_recursive_read(b,w,p,q,laws,total_work_units=cap,budget=FULL,method='delta');assert g.complete==(row['delta']['complete'] and row['delta']['work']<=cap);tot['actual_delta_cap_replays']+=1
        rows.append(row)
    ratios={}
    for reg in sorted({z['regime'] for z in rows}):
        rr=[z for z in rows if z['regime']==reg];paired=[]
        for z in rr:
            gs=[z[k]['work'] for k in ('delta','dirty_scan','scan') if z[k]['complete']]
            if gs:paired.append((z['cone']['work'],min(gs)))
        ratios[reg]={'n':len(rr),'paired':len(paired),'wins':sum(a<b for a,b in paired),'median_ratio':median(a/b for a,b in paired) if paired else None,'cone_work':sum(a for a,b in paired),'strong_generic_work':sum(b for a,b in paired),'cone_complete':len(rr),'generic_any_complete':len(paired)}
        if reg=='full_scc_control':ratios[reg]['cone_vs_old_SCC_median']=median(z['cone']['work']/z['old_SCC']['work'] for z in rr);ratios[reg]['cone_vs_old_SCC_wins']=sum(z['cone']['work']<z['old_SCC']['work'] for z in rr)
    return {'summary':dict(tot),'rows':rows,'ratios':ratios,'measured_work_cap_coverage':{k:dict(v) for k,v in coverage.items()},'scope':'actual pinned canonical HKB local read, exact root copy-cone only; lower roles separately queried/generic, no equality or root leakage claim. Strong generic matched complete closure, old SCC unsupported on true cones; own full-SCC controls retained. No native or HKB writes.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
