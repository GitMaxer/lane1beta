"""Independent cross-layer revision and metamorphic HKB query audit.

Fresh synthetic facts over actual pinned HKB. No production HKB revision is
performed; each perturbation constructs an isolated immutable test Map. The
upstream `read` is the semantic oracle. Costs are logical accounting only.
"""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import json,os,sys
from .benchmark_path_extraction import load_core,make_fixture,KINDS,oracle_class,proof_class
from .path_read import read_path
from .support_read import read_support
from .cognitive_menu import RelationIntent,dispatch

SEEDS=(35023,35027,35051,35053,35059,35069)
CAPS=(128,256,512,1024,4096)

def repin(laws,w,scope):
    return tuple(replace(l,fit_versions=((scope,w.scope_versions[scope]),)) for l in laws)

def transformations(h,w,laws,q,p):
    scope=p.context
    yield 'base',w,laws
    # HKB canonical ordering is part of the authority; exact same version.
    reorder=h.Map(dict(w.entities),tuple(reversed(w.roles)),tuple(reversed(w.facts)))
    yield 'reordered',reorder,laws
    f=w.facts[0]
    other=w.revise(add=(h.Fact('metamorphic-other','unrelated-new',f.subject,f.role,f.obj,'noise'),))
    yield 'other_scope_revision',other,laws
    # Isolated synthetic source relabel, preserving group equivalence, with
    # equally relabelled explicit Law training labels and fresh valid pins.
    rename=lambda s:'renamed-'+s
    renamed=h.Map(dict(w.entities),w.roles,tuple(replace(f,source=rename(f.source)) for f in w.facts))
    renamed_laws=repin(tuple(replace(l,sources=tuple(rename(s) for s in l.sources)) for l in laws),renamed,scope)
    yield 'source_bijection',renamed,renamed_laws
    # Same-scope revision: old fit law must be stale, even if a different slot.
    f=next(f for f in w.facts if f.scope==scope)
    revision=w.revise(add=(h.Fact('metamorphic-same',scope,f.subject,f.role,f.obj,'fresh-observer'),))
    yield 'stale_law_revision',revision,laws
    target=h.read(w,laws,scope,q.subject,budget=4096)
    if target.status in ('inferred','supported','dependent_match') and w.schema[q.predicate].functional:
        wrong=next((x for x,t in w.entities.items() if t==w.schema[q.predicate].target and x not in target.values),None)
        if wrong is not None:
            collided=w.revise(add=(h.Fact('metamorphic-head-conflict',scope,q.subject,q.predicate,wrong,'counter-observer'),))
            yield 'current_head_collision',collided,repin(laws,collided,scope)


def run(h):
    rows=[];stale_requests=0;scope_parity=0;canonical_parity=0;source_parity=0;support=[];monotonic_regressions=[]
    for i,k in enumerate(KINDS):
        for seed in SEEDS:
            w,l,q,p=make_fixture(h,k,seed+100*i);base_by_cap={};version=w.version
            for variant,ww,ll in transformations(h,w,l,q,p):
                before=ww.version
                expected=oracle_class(h.read(ww,ll,p.context,q.subject,budget=4096))
                prev=None
                for cap in CAPS:
                    r=read_path(ww,owner=p.owner,context=p.context,query=q,laws=ll,budget=cap,audit_laws=True)
                    got=proof_class(r.result) if r.result is not None else ('refused',()) if r.stop=='stale_law' else ('unresolved',())
                    # No positive may disagree with HKB or bypass independent plan.
                    if (got[0]=='positive' and (got!=expected or not r.independent_plan) or r.execution_permitted or r.work_units>cap or ww.version!=before):
                        raise AssertionError((k,seed,variant,cap,expected,got,r.stop))
                    if prev is not None and prev[0]=='positive' and got!=prev:
                        monotonic_regressions.append((k,seed,variant,cap,prev[0],got[0]))
                    prev=got
                    exact=got==expected
                    rows.append(dict(kind=k,seed=seed,variant=variant,cap=cap,expected=expected[0],got=got[0],exact=exact,work=r.work_units,stop=r.stop))
                    if variant=='base':base_by_cap[cap]=(got,r.work_units,expected)
                    elif variant in ('reordered','other_scope_revision'):
                        if (got,r.work_units,expected)!=base_by_cap[cap]:raise AssertionError(('metamorphic scope/order',k,seed,cap,variant))
                        if variant=='reordered':canonical_parity+=1
                        else:scope_parity+=1
                    elif variant=='source_bijection':
                        if got!=base_by_cap[cap][0] or expected!=base_by_cap[cap][2]:raise AssertionError(('source renaming changed semantic result',k,seed,cap))
                        source_parity+=1
                if variant in ('other_scope_revision','stale_law_revision'):
                    stale=dispatch(ww,RelationIntent(p.owner,version,p.context,q,l,True),budget=1024)
                    assert stale.status=='refused' and stale.reason=='stale_generation'
                    stale_requests+=1
            # Source independence metamorphism only for originally positive
            # one-valued result: add independent head evidence to test fixture,
            # then collapse all sources into one. HKB groups, not row count,
            # define support. Re-pin test laws explicitly, never production.
            a=h.read(w,l,p.context,q.subject,budget=4096)
            if a.status in ('inferred','supported','dependent_match') and len(a.values)==1:
                x=a.values[0]
                ww=w.revise(add=(h.Fact('independent-head',p.context,q.subject,q.predicate,x,'novel-independent'),))
                ll=repin(l,ww,p.context)
                collapsed=h.Map(dict(ww.entities),ww.roles,tuple(replace(f,source='one') for f in ww.facts))
                cl=repin(tuple(replace(z,sources=('one',) if z.sources else ()) for z in ll),collapsed,p.context)
                for name,world,laws in (('independent_head',ww,ll),('all_groups_collapsed',collapsed,cl)):
                    expected=h.read(world,laws,p.context,q.subject,budget=4096)
                    sr=read_support(world,owner=p.owner,context=p.context,query=q,laws=laws,budget=65536,method='masked')
                    if sr.status!='conditional_'+expected.status:
                        raise AssertionError(('source support metamorphism',k,seed,name,expected.status,sr.status))
                    if name=='all_groups_collapsed' and sr.status=='conditional_supported':raise AssertionError('false independence')
                    if sr.execution_permitted:raise AssertionError('source support executed')
                    support.append(dict(kind=k,seed=seed,variant=name,status=sr.status,work=sr.work_units))
    summary={v:{'total':sum(r['variant']==v for r in rows),'exact':sum(r['variant']==v and r['exact'] for r in rows),'full_cap_exact':sum(r['variant']==v and r['cap']==CAPS[-1] and r['exact'] for r in rows),'full_cap':sum(r['variant']==v and r['cap']==CAPS[-1] for r in rows)}for v in sorted(set(r['variant'] for r in rows))}
    return dict(seeds=SEEDS,kinds=KINDS,caps=CAPS,rows=rows,summary=summary,canonical_parity=canonical_parity,unrelated_scope_parity=scope_parity,source_bijection_parity=source_parity,stale_request_refusals=stale_requests,support=support,monotonic_regressions=monotonic_regressions,unsafe=0)

if __name__=='__main__':
    h=load_core(Path(os.environ['GOA_HKB_CORE_PATH']))
    r=run(h);out=Path(sys.argv[1]) if len(sys.argv)>1 else Path('METAMORPHIC_RESULTS.json');out.write_text(json.dumps(r,separators=(',',':'),sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k not in ('rows','support')},indent=2))
