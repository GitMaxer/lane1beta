"""Actual current multi-root product batch vs strong per-root controls."""
import argparse,json,random
from itertools import product
from collections import Counter
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_regular_recursive import mixed,check_expanded
from .test_regular_insertion_impact import raw
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,issue_law_catalog,CatalogBudget
from .proofs import Query
from .regular_recursive import certified_regular_read,verify_regular,expand_regular_witness
from .logical_orchestration import LogicalTask
from .samecall_logical_reuse import _walk,_run_recursive
from .multi_root_regular import certified_multi_root_regular_read,export_multi_root_view


def scaling(c,seed,count,reg):
    rng=random.Random(seed);V=[f'v{i}' for i in range(12)];rows=[];roots=[];A=[];B=[]
    if reg=='disjoint':
        for i in range(count):
            a=f'r{i}';x=f'a{i}';y=f'b{i}';z=f'c{i}';roots.append(a);A.extend((a,x));B.extend((y,z))
            rows.extend(((a,'e',y,'actual-edge'),(y,'f',x,'actual-edge'),(x,'e',z,'actual-edge'),(z,'f',x,'actual-cycle'),(z,'u',V[i%len(V)],'actual-terminal')))
            if i%3==0:rows.append((a,'h',V[(i+1)%len(V)],'actual-direct'))
    elif reg=='offset':
        n=max(count+8,28);A=[f'a{i}' for i in range(n)];B=[f'b{i}' for i in range(n)];roots=A[:count]
        for i in range(n):
            rows.extend(((A[i],'e',B[i],'actual-edge'),(B[i],'f',A[(i+1)%n],'actual-cycle')))
            if i%5==0:rows.append((B[i],'u',V[(i//5)%len(V)],'actual-terminal'))
        for i,a in enumerate(roots):
            if i%3==0:rows.append((a,'h',V[i%len(V)],'actual-direct'))
    else:
        roots=[f'r{i}' for i in range(count)];n=max(12,count//2+8);A=roots+[f'a{i}' for i in range(n)];B=[f'b{i}' for i in range(n)]
        for i,a in enumerate(roots):
            rows.append((a,'e',B[0],'actual-root-edge'))
            if reg in ('dense','branch') and i%3==0:rows.append((a,'e',B[1],'actual-alternate'))
            if i%3==0:rows.append((a,'h',V[i%len(V)],'actual-direct'))
        for i in range(n):
            rows.extend(((f'a{i}','e',B[(i+1)%n],'actual-core-edge'),(B[i],'f',f'a{i}','actual-core-cycle')))
            if i%3==0:rows.append((B[i],'u',V[(i//3)%len(V)],'actual-terminal'))
            if reg in ('branch','dense') and i+2<n:rows.append((f'a{i}','j',f'a{i+2}','actual-prefix'))
            if reg=='dense':
                for j in range(n):
                    if rng.random()<.12:rows.append((f'a{i}','e',B[j],'actual-dense'))
        if reg=='guarded':
            rows.extend((a,'g','yes' if i%7 else 'no','actual-root-guard') for i,a in enumerate(roots) if i%9)
            rows.extend((f'a{i}','g','yes' if i%11 else 'no','actual-core-guard') for i in range(n) if i%13)
            rows.extend((B[i],'w','yes' if i%13 else 'no','actual-core-guard') for i in range(n) if i%17)
    entities={a:'A' for a in A}|{b:'B' for b in B}|{v:'V' for v in V}|{'yes':'Flag','no':'Flag'}
    roles=(c.Role('h','A','V',False),c.Role('k','B','V',False),c.Role('e','A','B',False),c.Role('f','B','A',False),c.Role('j','A','A',False),c.Role('t','A','V',False),c.Role('u','B','V',False),c.Role('g','A','Flag',True),c.Role('w','B','Flag',True))
    laws=(c.Law('AtoB',('e','k'),'h',guard=('g','yes') if reg=='guarded' else None),c.Law('BtoA',('f','h'),'k',guard=('w','yes') if reg=='guarded' else None),c.Law('Aterm',('t',),'h'),c.Law('Bterm',('u',),'k'),c.Law('Aalt',('j','e','k'),'h'))
    w=c.Map(entities,roles,tuple(c.Fact(f'f{i}',S,a,p,z,s) for i,(a,p,z,s) in enumerate(rows)))
    # Genuine current unrelated schema/catalog background; no global HKB
    # scan. All arms use exact same declared menu and independent proof.
    bg=0 if seed%3==0 else 8 if seed%3==1 else 24
    if bg:
        rr=tuple(c.Role(f'bg{i}','A','A',False) for i in range(bg+1));w=c.Map(w.entities,w.roles+rr,w.facts)
        laws+=tuple(c.Law(f'bg-law{i}',(f'bg{i+1}',),f'bg{i}',fit_versions=((S,'unrelated-stale'),) if i%5==0 else ()) for i in range(bg))
    if seed%5==0 and S in w.scope_versions:laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) if l.key=='AtoB' else l for l in laws)
    return w,tuple(Query(a,'h') for a in roots),laws


def semantics_root(status,result,operator='regular'):
    vals=tuple((v,result.nodes[i].kind) for v,i in result.values) if operator=='generic' else tuple((v.object,v.status) for v in result.values)
    return status,vals,tuple(getattr(result,'missing_guards',()))

def cold_batch(b,w,p,queries,laws,cap):
    work=0;out=[]
    for q in queries:
        z=certified_regular_read(b,w,p,q,laws,total_work_units=cap-work,budget=FULL);work+=z.work
        if not z.complete:return {'complete':False,'work':work,'reason':z.reason},None
        out.append(semantics_root(z.status,z.result))
    return {'complete':True,'work':work},tuple(out)

def shared_decl_batch(b,w,p,queries,laws,cap):
    # Benchmark-only strong existing shared-declaration admission, explicitly
    # authorized private engine from actual caller catalog and independent
    # original per-root complete verifier, no geometry/nav work needed here.
    cb=CatalogBudget();issue=issue_law_catalog(b,w,laws,p,replace(cb,max_work_units=min(cb.max_work_units,cap)));work=issue.work_units
    if issue.catalog is None:return {'complete':False,'work':work,'reason':issue.reason},None
    task=LogicalTask(p,laws,queries[0]);walk=_walk(issue.catalog,b,w,task,cap-work,cb);work+=walk.work
    if walk.status!='cycle':return {'complete':False,'work':work,'reason':'not_cyclic_shared_control:'+walk.reason},None
    out=[]
    for q in queries:
        x=_run_recursive(b,w,LogicalTask(p,laws,q),walk,cap-work,cb);work+=x.work
        if not x.complete:return {'complete':False,'work':work,'reason':x.reason},None
        out.append(semantics_root(x.status,x.result,x.operator))
    return {'complete':True,'work':work},tuple(out)


def run(c,cases=None):
    b=bind_hkb_read(c.read);rows=[];tot=Counter();caps=(4096,16384,65536,262144,1000000);coverage={str(cap):Counter() for cap in caps}
    if cases is None:
        cases=[]
        for i in range(72):
            seed=26147011+i*337;w,q,laws=mixed(c,seed);r=tuple(Query(a,q.predicate) for a,k in w.entities.items() if k==w.schema[q.predicate].domain);cases.append((seed,'small',w,r,laws))
        for i,(count,reg) in enumerate(product((4,12,32,72),('converge','branch','dense','offset','disjoint','guarded'))):
            seed=27112811+i*313;cases.append((seed,reg,*scaling(c,seed,count,reg)))
    for i,(seed,reg,w,queries,laws) in enumerate(cases):
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);expected=[]
        for q in queries:
            status,vals,demands,states=raw(w,S,q,laws);assert status=='complete';base='unknown' if not vals else 'fact' if all(x=='observed' for x in vals.values()) else 'conditional_derived'
            # Missing guard independent oracle: actual declared guards tested
            # at all raw reached typed product states (not every graph node).
            keys=set()
            for a,h in states:
                for l in laws:
                    if l.head==h and l.guard and not w.lookup(S,a,l.guard[0]):keys.add((a,l.guard[0]))
            expected.append((base,tuple(sorted(vals.items())),tuple(sorted(keys))))
        expected=tuple(expected);row={'seed':seed,'regime':reg,'roots':len(queries),'expected_total_values':sum(len(z[1]) for z in expected)};out={}
        for method in ('packed','scalar'):
            a=certified_multi_root_regular_read(b,w,p,queries,laws,method=method,total_work_units=1000000,budget=FULL)
            row[method]={'complete':a.complete,'work':a.work,'read':a.read_work,'verify':a.verification_work,'reason':a.reason}
            if a.complete:
                z=tuple((r.status,tuple((v.object,v.status) for v in r.values),r.missing_guards) for r in a.result.roots);assert z==expected
                r=a.result;row[method].update(link_groups=len(r.link_groups),accept_groups=len(r.acceptance_groups),root_state_incidence=r.root_state_incidence,product_states=r.product_states,rows=r.rows,slots=r.slots)
                out[method]=r;tot['exact_root_membership_checks']+=len(queries)
        assert out,(seed,reg,row)
        for method,fn in [('cold',cold_batch),('shared_declarations',shared_decl_batch)]:
            d,z=fn(b,w,p,queries,laws,1000000);row[method]=d
            if z is not None:assert z==expected;tot['fixed_root_control_checks']+=len(queries)
        ref=out.get('packed',out.get('scalar'));selected=list(queries) if reg=='small' else [queries[0],queries[len(queries)//2],queries[-1]]
        for q in selected:
            x=export_multi_root_view(ref,q,total_work_units=1000000,budget=FULL);assert x.complete
            v=verify_regular(b,w,laws,x.view,pin=p,query=q,budget=FULL);assert v.ok,v.reason;tot['external_root_view_replays']+=1
            if x.view.values:
                y=x.view.values[-1];steps=expand_regular_witness(x.view,y.object);check_expanded(w,laws,x.view,steps,y);tot['external_ordered_witness_checks']+=1
        for cap in caps:
            for method in ('packed','scalar','cold','shared_declarations'):
                z=row[method]
                if z['complete'] and z['work']<=cap:coverage[str(cap)][method]+=1
        if i%8==0:
            for cap in caps[:-1]:
                for method in ('packed','scalar'):
                    z=certified_multi_root_regular_read(b,w,p,queries,laws,method=method,total_work_units=cap,budget=FULL);assert z.complete==(row[method]['complete'] and row[method]['work']<=cap) and z.work<=cap and (z.complete or z.result is None);tot['actual_cap_replays']+=1
        rows.append(row);tot['worlds']+=1;tot['explicit_roots']+=len(queries)
    ratios={}
    for reg in sorted({z['regime'] for z in rows}):
        rr=[z for z in rows if z['regime']==reg];ratios[reg]={}
        for method in ('scalar','cold','shared_declarations'):
            pp=[(z['packed']['work'],z[method]['work']) for z in rr if z['packed']['complete'] and z[method]['complete']]
            ratios[reg][method]={'paired':len(pp),'wins':sum(a<b for a,b in pp),'median_ratio':median(a/b for a,b in pp) if pp else None,'work':sum(a for a,b in pp),'control_work':sum(b for a,b in pp)}
    return {'summary':dict(tot),'rows':rows,'ratios':ratios,'measured_work_cap_coverage':{k:dict(v) for k,v in coverage.items()},'scope':'actual canonical HKB explicit same current typed roots, complete atomic batch, independent exact per-root oracle/current source proof, strong shared state scalar and fixed per-root cold/paid declaration controls; no geometry/authority/native/default'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
