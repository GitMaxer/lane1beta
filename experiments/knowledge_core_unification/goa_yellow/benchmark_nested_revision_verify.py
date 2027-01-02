"""Fresh actual pinned HKB version sequences, dependency invalidation vs full verification."""
import argparse,json,random
from collections import Counter
from pathlib import Path
from statistics import median
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_nested_reasoning import FULL,VERIFY,SCOPE,oracle,actual,random_case
from .benchmark_nested_catalog_prefix import CB,augmented
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,select_laws_scan
from .nested_reasoning import nested_reason
from .nested_revision_verify import verify_revision

def candidate(b,w,q,laws):
    p,pc=caller_catalog_pin(b,w,laws,owner=OWNER,context=SCOPE,budget=CB)
    s=select_laws_scan(b,w,laws,p,q.predicate,CB)
    if not s.complete:return p,s,None,pc+s.work_units
    x=nested_reason(w,q,s.materialize(b),owner=OWNER,context=SCOPE,expected_generation=w.version,expected_scope_version=w.scope_versions.get(SCOPE,''),expected_law_digest=s.law_digest,selection_digest=s.selection_digest,budget=FULL,shared_prefix=True)
    return p,s,x,pc+s.work_units+x.work

def run(core):
    b=bind_hkb_read(core.read);errs=[];rows=[];pooled={cap:Counter() for cap in (4096,16384,65536,262144)}
    families=[]
    for i in range(24):
        reg=('shared','disjoint','guarded')[i%3];w,q,laws,_=augmented(core,reg,(4,8,16)[(i//3)%3],4+i%2*4,285000+i,0 if i%2 else 32)
        families.append((reg,w,q,laws))
    for i in range(20):
        w,q,laws=random_case(core,286000+i);families.append(('random',w,q,laws))
    for i,(fam,w,q,laws) in enumerate(families):
        rng=random.Random(287000+i);handle=None
        for t in range(9):
            action='initial'
            if t:
                facts=tuple(f for f in w.facts if f.scope==SCOPE)
                if not facts:break
                f=rng.choice(facts);action=('source','unrelated','edge','source','remove','edge','guard','catalog')[t-1]
                if action=='source':
                    w=w.revise(retract=(f.key,),add=(core.Fact(f'ext{i}-{t}',SCOPE,f.subject,f.role,f.obj,'current'+str(t)),))
                elif action=='unrelated':
                    w=w.revise(add=(core.Fact(f'ext{i}-{t}','other',f.subject,f.role,f.obj,'other'),))
                elif action=='remove':w=w.revise(retract=(f.key,))
                elif action=='guard':
                    role=w.schema.get('g')
                    if role is not None and w.entities.get(q.subject)==role.domain:
                        candidates=[x for x,k in w.entities.items() if k==role.target];existing=w.lookup(SCOPE,q.subject,'g')
                        target=next((x for x in candidates if x not in {r.obj for r in existing}),None)
                        if target is not None:w=w.revise(add=(core.Fact(f'ext{i}-{t}',SCOPE,q.subject,'g',target,'external'),))
                    else:action='guard_not_applicable'
                elif action=='catalog':
                    # Add a new same-head one-hop alternative if typed.
                    role=w.schema[q.predicate];cand=[r.name for r in w.roles if r.name!=q.predicate and r.domain==role.domain and r.target==role.target and r.name not in {l.head for l in laws}]
                    if cand:laws=tuple((*laws,core.Law(f'extlaw{i}',(rng.choice(cand),),q.predicate)))
                    else:action='catalog_not_applicable'
                else:
                    role=w.schema[f.role];cand=[x for x,k in w.entities.items() if k==role.target and x not in {r.obj for r in w.lookup(SCOPE,f.subject,f.role)}]
                    if cand:w=w.revise(add=(core.Fact(f'ext{i}-{t}',SCOPE,f.subject,f.role,rng.choice(cand),'external'),))
                    else:action='edge_not_applicable'
            pin,sel,x,common=candidate(b,w,q,laws);roles={q.predicate}
            while True:
                more=roles|{p for l in laws if l.head in roles for p in l.path}
                if more==roles:break
                roles=more
            e=oracle(w,q,tuple(l for l in laws if l.head in roles))
            if x is None:
                rows.append(dict(i=i,t=t,action=action,family=fam,status='selection_refused',common=common));handle=None;continue
            if e[0]!='oracle_bound' and actual(x)!=e:errs.append((i,t,'oracle',actual(x),e))
            kw=dict(total_work_units=1000000,verification_budget=VERIFY,closure_budget=FULL,catalog_budget=CB)
            prev=handle
            warm=verify_revision(b,w,laws,pin,sel,x,**kw,prior=prev)
            thin=verify_revision(b,w,laws,pin,sel,x,**kw,prior=prev,capture=False)
            trie=verify_revision(b,w,laws,pin,sel,x,**kw,method='full_trie',capture=False)
            sets=verify_revision(b,w,laws,pin,sel,x,**kw,method='full_set',capture=False)
            if warm.ok!=trie.ok or thin.ok!=trie.ok or sets.ok!=trie.ok or (warm.ok and (warm.values!=trie.values or thin.values!=trie.values or sets.values!=trie.values)):errs.append((i,t,'verification_parity',warm.reason,trie.reason,sets.reason,thin.reason))
            handle=warm.handle
            if warm.ok and prev is not None:
                for cap in pooled:
                    for m,prior in (('incremental',prev),('full_trie',None),('full_set',None)):
                        if common>cap:continue
                        v=verify_revision(b,w,laws,pin,sel,x,**(kw|{'total_work_units':cap-common}),prior=prior,method=m,capture=m=='incremental')
                        if v.work+common>cap or (v.ok and v.values!=warm.values):errs.append((i,t,cap,m,'pooled'))
                        pooled[cap][m]+=v.ok
            rows.append(dict(i=i,t=t,family=fam,action=action,status=x.status,oracle=e[0],ok=warm.ok,reason=warm.reason,prior=prev is not None,common=common,warm=warm.work,thin=thin.work,trie=trie.work,set=sets.work,catalog=warm.catalog_work,witness=warm.witness_work,impact=warm.impact_work,closure=warm.closure_work,capture=warm.capture_work,reused=warm.reused_states,recomputed=warm.recomputed_states,checked=warm.checked_slots,changed=warm.changed_slots,dirty=warm.dirty_states))
    good=[r for r in rows if r.get('ok')];warmgood=[r for r in good if r['prior']]
    def stat(rs):
        return dict(n=len(rs),warm=sum(r['warm'] for r in rs),thin=sum(r['thin'] for r in rs),trie=sum(r['trie'] for r in rs),set=sum(r['set'] for r in rs),best_full=sum(min(r['trie'],r['set']) for r in rs),warm_wins=sum(r['warm']<min(r['trie'],r['set']) for r in rs),thin_wins=sum(r['thin']<min(r['trie'],r['set']) for r in rs),median_warm_vs_best=median(r['warm']/min(r['trie'],r['set']) for r in rs) if rs else None,median_thin_vs_best=median(r['thin']/min(r['trie'],r['set']) for r in rs) if rs else None)
    return dict(rows=rows,summary=dict(snapshots=len(rows),errors=errs,qualified=len(good),warm_qualified=len(warmgood),statuses=dict(Counter(r['status'] for r in rows)),all=stat(good),warm=stat(warmgood),by_action={a:stat([r for r in warmgood if r['action']==a]) for a in sorted({r['action'] for r in warmgood})},pooled={str(k):dict(v) for k,v in pooled.items()}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps(d['summary'],indent=2));assert not d['summary']['errors']
