import os,itertools,time,json,statistics,collections
from dataclasses import replace
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read
from .canonical_map_admission import issue_canonical_map_lease,CanonicalAdmissionBudget
from .observed_conjunctive import PatternVariable,PatternAtom,PatternIntent
from .observed_treewidth import TreewidthIntent, read_treewidth_count
from .observed_distinct_sources import DistinctSourceIntent,qualify_distinct_sources
from .observed_revision_impact import ImpactDemand,compare_admitted_revision
from .test_observed_revision_impact import repin

CAPS=(512,2048,8192,32768,131072,10000000)
METHODS=('indexed_union','owner_merge')

def make(c,seed,n,d,regime):
    import random
    rng=random.Random(seed);domains=[tuple(f'{v}{i:03d}' for i in range(n)) for v in ('a','b','c')];kinds=['A','B','C'];entities={x:kinds[j] for j,ds in enumerate(domains) for x in ds};roles=(c.Role('p','A','B',d==1),c.Role('q','B','C',d==1),c.Role('r','C','A',d==1));facts=[]
    for j,(role,left,right) in enumerate(zip(roles,domains,domains[1:]+domains[:1])):
        for i,x in enumerate(left):
            ys={right[i]}
            while len(ys)<d:ys.add(rng.choice(right))
            for k,y in enumerate(sorted(ys)):
                for scope in ('scope','outside'):
                    facts.append(c.Fact(f'{scope}-{j}-{i}-{k}',scope,x,role.name,y,f'g{(j+i+k)%5}'))
    w=c.Map(entities,roles,tuple(facts));p=PatternIntent('caller',w.version,'scope',w.scope_versions['scope'],tuple(PatternVariable('x'+str(j),kind,dom) for j,(kind,dom) in enumerate(zip(kinds,domains))),tuple(PatternAtom('x'+str(j),role.name,'x'+str((j+1)%3),'g0' if seed%3==0 else None) for j,role in enumerate(roles)))
    if regime=='unrelated':f=w.lookup('outside',domains[0][0],'p')[0];g=replace(f,source=f.source+'new')
    elif regime=='source':f=next(f for f in w.lookup('scope',domains[0][0],'p') if f.obj==domains[1][0]);g=replace(f,source=f.source+'new')
    else:
        f=next(f for f in w.lookup('scope',domains[1][0],'q') if f.obj==domains[2][0]);g=replace(f,subject=domains[1][-1])
    z=w.revise(retract=(f.key,),add=(g,));return w,z,p

def independent(old,new,demands):
    # Separate complete canonical raw dictionary oracle for benchmark only.
    raw=[]
    for w in (old,new):
        rows=collections.defaultdict(dict)
        for f in w.facts:rows[(f.scope,f.subject,f.role)][f.key]=tuple(vars(f).values())
        raw.append(rows)
    merged={};impacts=[]
    for d in demands:
        p=d.old;dv={v.name:v for v in p.variables};sel=dict(zip(dv,d.selected)) if d.selected is not None else None
        keys=tuple(dict.fromkeys((p.context,x,a.role) for a in p.atoms for x in ((sel[a.left],) if sel is not None else dv[a.left].subjects)))
        changed=[]
        for k in keys:
            a,b=raw[0][k],raw[1][k]
            if a==b and old.schema.get(k[2])==new.schema.get(k[2]):continue
            changed.append(k)
            rem=tuple(sorted(a.keys()-b.keys()));add=tuple(sorted(b.keys()-a.keys()));mod=tuple(sorted(x for x in a.keys()&b.keys() if a[x]!=b[x]));src=tuple(x for x in mod if a[x][5]!=b[x][5]);merged[k]=(rem,add,mod,src)
        impacts.append(tuple(changed))
    return merged,tuple(impacts)

def run(c,b):
    result=[]
    for cohort,prefix in (('CAL',310000),('HELD',720000)):
      for j,(n,d,regime) in enumerate(itertools.product((16,32,64,128),(1,4,8),('unrelated','source','move'))):
        w,z,p=make(c,prefix+j,n,d,regime);q=repin(p,z);t=time.perf_counter();a=issue_canonical_map_lease(b,w,owner='caller',generation=w.version,limits=CanonicalAdmissionBudget());e=issue_canonical_map_lease(b,z,owner='caller',generation=z.version,limits=CanonicalAdmissionBudget());admit_ms=(time.perf_counter()-t)*1e3;assert a.status==e.status=='issued'
        small=replace(p,variables=tuple(replace(v,subjects=v.subjects[:max(2,n//8)]) for v in p.variables));qsmall=repin(small,z)
        cases=(('source',(ImpactDemand(p,q,tuple(v.subjects[0] for v in p.variables)),)),('small',(ImpactDemand(small,qsmall),)),('full',(ImpactDemand(p,q),)),('batch',(ImpactDemand(p,q,tuple(v.subjects[0] for v in p.variables)),ImpactDemand(small,qsmall),ImpactDemand(p,q))))
        for family,demands in cases:
            want,wi=independent(w,z,demands);row=dict(cohort=cohort,n=n,degree=d,regime=regime,family=family,records=len(w.facts),owner_admission_work=a.work_units+e.work_units,owner_admission_ms=admit_ms,changed_slots=len(want),methods={})
            for method in METHODS:
                outcome=[]
                for cap in CAPS:
                    t=time.perf_counter();g=compare_admitted_revision(b,w,z,a.lease,e.lease,demands,budget=cap,method=method);ms=(time.perf_counter()-t)*1e3
                    assert g.work_units<=cap
                    if g.status=='qualified_impact':
                        assert {(x.context,x.subject,x.role):(x.removed,x.added,x.modified,x.source_changed) for x in g.deltas}==want
                        assert tuple(x.changed_slots for x in g.demands)==wi
                        assert not g.current_proof_verified and not g.current_answer_reused
                    else:assert g.status=='deferred' and not g.deltas and not g.demands
                    outcome.append(dict(cap=cap,status=g.status,work=g.work_units,owner_merge_work=g.owner_merge_work,lookups=g.lookup_count,rows=g.inspected_rows,owner_records=g.compared_owner_records,ms=ms))
                row['methods'][method]=outcome
            # Distinct output: qualified source or exact current count, charged
            # as public, not a raw-impact baseline.
            if family!='batch':
                intent=demands[0].new
                if family=='source':
                    x=qualify_distinct_sources(b,z,DistinctSourceIntent(intent,demands[0].selected),budget=10000000);row['cold_current']={'status':x.status,'work':x.work_units}
                else:
                    x=read_treewidth_count(b,z,TreewidthIntent(intent,tuple(v.name for v in intent.variables)),budget=10000000,method='bucket');row['cold_current']={'status':x.status,'work':x.work_units}
            result.append(row)
        if j%12==11: print(cohort,j+1,flush=True)
    return result
if __name__=='__main__':
    c=load_core(os.environ['GOA_HKB_ULTIMATE_CORE']);b=bind_hkb_read(c.read);rows=run(c,b);open(os.environ['IMPACT_METRICS'],'w').write(json.dumps(rows,indent=2));print('rows',len(rows))
