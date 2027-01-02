"""Fresh revision-local hint refresh vs full strict path read, actual HKB Map.

Every test revision is a detached fixture Map.revise. New fit pins are explicitly
supplied only for the test's revalidated law; GOA does not auto-refresh a law.
"""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import median
import json,os,sys
from .benchmark_path_extraction import load_core,make_fixture,KINDS,oracle_class,proof_class
from .path_read import read_path
from .revision_refresh import refresh_revision
SEEDS=(39103,39107,39113,39119,39133,39139)
CAPS=(128,256,512,1024,4096)

def run(h):
    rows=[];skips=[];changes=[]
    for i,k in enumerate(KINDS):
        for seed in SEEDS:
            w,l,q,p=make_fixture(h,k,seed+100*i)
            prior=read_path(w,owner=p.owner,context=p.context,query=q,laws=l,budget=4096,audit_laws=True)
            if not prior.independent_plan or prior.plan is None:
                skips.append(dict(kind=k,seed=seed,stop=prior.stop));continue
            v=prior.plan.view;visited={(s.subject,s.predicate) for s in v.slots};f=w.facts[0]
            other=w.revise(add=(h.Fact('fresh','unrelated-new',f.subject,f.role,f.obj,'fresh-observer'),))
            variants=[('unrelated_scope',other,l)]
            untouched=next((x for x in w.facts if x.scope==p.context and (x.subject,x.role) not in visited),None)
            if untouched:
                new=w.revise(add=(h.Fact('fresh',p.context,untouched.subject,untouched.role,untouched.obj,'fresh-observer'),))
                stale=refresh_revision(new,prior,owner=p.owner,context=p.context,query=q,previous_laws=l,current_laws=l,budget=4096)
                if stale.reason!='stale_current_law' or stale.result is not None:raise AssertionError('stale law transferred')
                revised=tuple(replace(z,fit_versions=((p.context,new.scope_versions[p.context]),)) for z in l)
                variants.append(('same_scope_untouched',new,revised))
            if v.edges:
                touched=w.records[v.edges[0].id]
                new=w.revise(add=(h.Fact('fresh',p.context,touched.subject,touched.role,touched.obj,'fresh-observer'),))
                revised=tuple(replace(z,fit_versions=((p.context,new.scope_versions[p.context]),)) for z in l)
                r=refresh_revision(new,prior,owner=p.owner,context=p.context,query=q,previous_laws=l,current_laws=revised,budget=4096)
                if r.reason!='slot_changed' or r.result is not None:raise AssertionError('mutated evidence silently requalified')
                changes.append(dict(kind=k,seed=seed,work=r.work_units))
            for name,new,laws in variants:
                expected=oracle_class(h.read(new,laws,p.context,q.subject,budget=4096))
                for cap in CAPS:
                    rr=refresh_revision(new,prior,owner=p.owner,context=p.context,query=q,previous_laws=l,current_laws=laws,budget=cap)
                    ff=read_path(new,owner=p.owner,context=p.context,query=q,laws=laws,budget=cap,audit_laws=True)
                    for arm,r in [('refresh',rr),('fresh',ff)]:
                        got=proof_class(r.result) if r.result is not None else ('unresolved',())
                        if r.execution_permitted or r.work_units>cap or got[0]=='positive' and got!=expected:raise AssertionError('unsafe refresh')
                        if got[0]=='positive' and arm=='refresh':
                            assert r.verified.independently_closed
                            assert all(e.version==new.version for e in r.plan.view.edges)
                        rows.append(dict(kind=k,seed=seed,variant=name,cap=cap,arm=arm,exact=got==expected,got=got[0],expected=expected[0],work=r.work_units))
    grouped=defaultdict(list)
    for r in rows:grouped[(r['variant'],r['cap'],r['arm'])].append(r)
    summary=[dict(variant=v,cap=c,arm=a,total=len(rs),exact=sum(r['exact'] for r in rs),median_work=median(r['work'] for r in rs),work=sum(r['work'] for r in rs)) for (v,c,a),rs in sorted(grouped.items())]
    return dict(seeds=SEEDS,kinds=KINDS,caps=CAPS,rows=rows,summary=summary,prior_refusals=skips,changed_slot_refusals=changes,unsafe=0)

if __name__=='__main__':
    r=run(load_core(Path(os.environ['GOA_HKB_CORE_PATH'])));p=Path(sys.argv[1]) if len(sys.argv)>1 else Path('REVISION_REFRESH_RESULTS.json');p.write_text(json.dumps(r,separators=(',',':'),sort_keys=True)+'\n');print(json.dumps({k:v for k,v in r.items() if k not in ('rows','changed_slot_refusals')},indent=2))
