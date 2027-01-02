"""Prospective actual revision impact, full-impact admission and fresh controls."""
import argparse,json,random
from itertools import product
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_regular_recursive import mixed
from .benchmark_multi_root_transfer import cluster
from .benchmark_multi_root_regular import scaling,cold_batch,shared_decl_batch
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .proofs import Query
from .test_regular_insertion_impact import raw
from .multi_root_regular import certified_multi_root_regular_read,verify_multi_root_regular
from .multi_root_revision import ExternalRowChange,requalify_multi_root_revision

def cases(h):
    for i in range(24):
        seed=26186117+i*733;w,q,laws=mixed(h,seed);qs=tuple(Query(a,q.predicate) for a,t in w.entities.items() if t==w.schema[q.predicate].domain);yield seed,'mixed',w,qs,laws
    for i,(n,reg) in enumerate(product((8,24,64),('converge','disjoint','offset','guarded'))):
        seed=26199731+i*379;yield seed,reg,*scaling(h,seed,n,reg)
    for i,(n,reg,typ) in enumerate(product((8,32),('clusters','staggered','dense'),('A','B'))):
        seed=26210411+i*487;yield seed,reg,*cluster(h,seed,n,reg,typ)

def changes(h,w,qs,seed):
    rng=random.Random(seed+1);q=rng.choice(qs);r=w.schema[q.predicate];target=rng.choice(sorted(a for a,k in w.entities.items() if k==r.target));row=h.Fact('external-add',S,q.subject,q.predicate,target,'external-source');yield 'root_add',w.revise(add=(row,)),ExternalRowChange(None,row)
    row=replace(row,scope='other-scope');yield 'outside_add',w.revise(add=(row,)),ExternalRowChange(None,row)
    if w.facts:
        f=rng.choice(w.facts);yield 'retract',w.revise(retract=(f.key,)),ExternalRowChange(f,None)
        n=replace(f,source=f.source+'-new');yield 'source_relabel',w.revise(retract=(f.key,),add=(n,)),ExternalRowChange(f,n)
        targets=[a for a,t in w.entities.items() if t==w.schema[f.role].target and a!=f.obj]
        if targets:
            n=replace(f,obj=rng.choice(sorted(targets)));yield 'object_relabel',w.revise(retract=(f.key,),add=(n,)),ExternalRowChange(f,n)
    # Actual guard conflict where applicable; not every root may reach it.
    candidates=[f for f in w.facts if w.schema[f.role].functional]
    if candidates:
        f=rng.choice(candidates);targets=[a for a,t in w.entities.items() if t==w.schema[f.role].target and a!=f.obj]
        if targets:
            n=replace(f,key='external-conflict',obj=rng.choice(sorted(targets)),source='contrary');yield 'guard_conflict',w.revise(add=(n,)),ExternalRowChange(None,n)

def sem(r):return (r.status,tuple((v.object,v.status) for v in r.values),r.missing_guards)
def raw_sem(w,q,laws):
    s,vals,slots,states=raw(w,S,q,laws)
    if s!='complete':return s,(),(),slots
    status='unknown' if not vals else 'fact' if all(x=='observed' for x in vals.values()) else 'conditional_derived'
    missing={(a,l.guard[0]) for a,p in states for l in laws if l.head==p and l.guard and not w.lookup(S,a,l.guard[0])}
    return status,tuple(sorted(vals.items())),tuple(sorted(missing)),slots

def run(h):
    b=bind_hkb_read(h.read);rows=[];counts=Counter();caps=(4096,16384,65536,262144,1000000);threshold={str(c):Counter() for c in caps}
    for seed,reg,w,qs,laws in cases(h):
        p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S);a=certified_multi_root_regular_read(b,w,p,qs,laws,method='packed',total_work_units=1000000,budget=FULL);assert a.complete,a.reason;counts['worlds']+=1
        old=tuple(raw_sem(w,q,laws) for q in qs);assert tuple(x[:3] for x in old)==tuple(sem(x) for x in a.result.roots)
        cv=verify_multi_root_regular(b,w,laws,a.result,pin=p,queries=qs,budget=FULL,capture_demand_masks=True);assert cv.ok
        masks=defaultdict(int)
        for i,x in enumerate(old):
            for k in x[3]:masks[k]|=1<<i
        assert cv.demand_masks==tuple((a,p,m) for (a,p),m in sorted(masks.items()));counts['root_demand_checks']+=len(qs)
        for kind,n,change in changes(h,w,qs,seed):
            np,_=caller_catalog_pin(b,n,laws,owner=OWNER,context=S);cur=tuple(raw_sem(n,q,laws) for q in qs);counts['revisions']+=1
            z=requalify_multi_root_revision(b,w,n,p,np,qs,laws,a.result,change,total_work_units=1000000,budget=FULL);x=z.impact
            slots={(f.subject,f.role) for f in (change.before,change.after) if f is not None and f.scope==S};fit=any(t[0]=='stale' for t in cur)
            if fit:assert x.complete and x.invalidated_fit==tuple(range(len(qs)));counts['fit_invalidated_roots']+=len(qs)
            else:
                affected=tuple(i for i,t in enumerate(old) if t[3]&slots);unaffected=tuple(i for i in range(len(qs)) if i not in affected)
                assert x.complete and x.possibly_changed==affected and x.unchanged_logical==unaffected,(seed,kind,x.reason)
                counts['possibly_changed_roots']+=len(affected);counts['unaffected_roots']+=len(unaffected)
                for i in unaffected:assert old[i]==cur[i]
                for i in affected:
                    counts['affected_actual_logical_changes']+=old[i][:3]!=cur[i][:3]
                    counts['affected_new_demand_roots']+=bool(cur[i][3]-old[i][3])
                    if cur[i][0]=='conflict':counts['affected_conflict_roots']+=1
                    else:
                        counts['endpoint_gains']+=len(dict(cur[i][1]).keys()-dict(old[i][1]).keys());counts['endpoint_losses']+=len(dict(old[i][1]).keys()-dict(cur[i][1]).keys())
            valid=all(t[0] not in ('conflict','stale') for t in cur)
            row={'seed':seed,'reg':reg,'kind':kind,'roots':len(qs),'affected':len(x.possibly_changed),'fit':len(x.invalidated_fit),'valid':valid,'selective':{'complete':z.complete,'work':z.work,'prior_verify':z.prior_work,'audit':z.audit_work,'rebind':z.rebind_work,'current_verify':z.current_verification_work,'affected_cold':z.affected_work,'current_only':z.rebind_work+z.current_verification_work+z.affected_work,'reason':z.reason}}
            if z.complete:
                assert valid;out={r.query:sem(r) for g in (z.unaffected,z.affected) if g for r in g.roots};assert tuple(out[q] for q in qs)==tuple(t[:3] for t in cur);counts['fresh_selective_roots']+=len(qs)
                for g in (z.unaffected,z.affected):
                    if g:assert verify_multi_root_regular(b,n,laws,g,pin=np,queries=g.queries,budget=FULL).ok;counts['fresh_external_group_verify']+=1
            else:assert z.unaffected is None and z.affected is None
            assert not verify_multi_root_regular(b,n,laws,a.result,pin=np,queries=qs,budget=FULL).ok;counts['old_receipt_rejected']+=1
            for method in ('packed','scalar'):
                c=certified_multi_root_regular_read(b,n,np,qs,laws,method=method,total_work_units=1000000,budget=FULL);row[method]={'complete':c.complete,'work':c.work,'reason':c.reason}
                if c.complete:assert valid and tuple(sem(r) for r in c.result.roots)==tuple(t[:3] for t in cur);counts['fresh_cold_roots']+=len(qs)
            for method,fn in [('cold_single',cold_batch),('shared_declarations',shared_decl_batch)]:
                d,res=fn(b,n,np,qs,laws,1000000);row[method]=d
                if res is not None:assert valid and res==tuple(t[:3] for t in cur);counts['fresh_single_control_roots']+=len(qs)
            if z.complete and counts['revisions']%11==0:
                cap=z.work-1;r=requalify_multi_root_revision(b,w,n,p,np,qs,laws,a.result,change,total_work_units=cap,budget=FULL);assert not r.complete and r.unaffected is None and r.affected is None and r.work<=cap;counts['actual_cap_replay']+=1
            for cap in caps:
                for m in ('selective','packed','scalar','cold_single','shared_declarations'):
                    if row[m]['complete'] and row[m]['work']<=cap:threshold[str(cap)][m]+=1
            rows.append(row)
    aggregate={}
    for reg in sorted({r['reg'] for r in rows}):
        rr=[r for r in rows if r['reg']==reg];q=[(r['selective']['work'],r['selective']['current_only'],min(r[m]['work'] for m in ('packed','scalar') if r[m]['complete'])) for r in rr if r['selective']['complete'] and any(r[m]['complete'] for m in ('packed','scalar'))]
        aggregate[reg]={'n':len(rr),'complete':{m:sum(r[m]['complete'] for r in rr) for m in ('selective','packed','scalar','cold_single','shared_declarations')},'paired':len(q),'full_wins':sum(a<c for a,b,c in q),'current_only_wins':sum(b<c for a,b,c in q),'full_median':median(a/c for a,b,c in q) if q else None,'current_only_median':median(b/c for a,b,c in q) if q else None,'work':[sum(a for a,b,c in q),sum(b for a,b,c in q),sum(c for a,b,c in q)]}
    return {'counts':counts,'aggregate':aggregate,'threshold':threshold,'rows':rows}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
