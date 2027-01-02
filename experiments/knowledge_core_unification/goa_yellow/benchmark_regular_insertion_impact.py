"""Prospective actual mixed typed cyclic/guarded single-row reveal panel."""
import argparse,json,random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S
from .benchmark_regular_recursive import mixed
from .law_catalog import caller_catalog_pin
from .hkb_direct import bind_hkb_read
from .proofs import Query
from .regular_recursive import regular_recursive,verify_regular
from .regular_insertion_impact import InsertionSlot,insertion_impact,verify_insertion_impact,audit_external_single_insertion
from .test_regular_insertion_impact import req,raw


def goal(status,vals,target):
    if status!='complete':return status
    return vals.get(target,'unknown') if target is not None else tuple(sorted(vals.items()))

def run(c):
    b=bind_hkb_read(c.read);tot=Counter();rows=[]
    for i in range(60):
        seed=7112841+307*i;rng=random.Random(seed+1);w,q,laws=mixed(c,seed)
        reg='fit_query_scope' if i%10==0 else 'fit_other_scope' if i%10==1 else 'unpinned'
        # Independent actual fit-scope fixture observation, not an actual learned law.
        extra=w.facts[0] if w.facts else None
        if extra is None:continue
        w=w.revise(add=(c.Fact('external-fit-anchor','fit-scope',extra.subject,extra.role,extra.obj,'external-fit-anchor'),))
        if reg!='unpinned':
            fs=S if reg=='fit_query_scope' else 'fit-scope'
            laws=tuple(replace(l,fit_versions=((fs,w.scope_versions[fs]),)) if l.key==laws[0].key else l for l in laws)
        heads=tuple(sorted({l.head for l in laws}));choices=[Query(a,p) for p in heads for a,k in w.entities.items() if k==w.schema[p].domain]
        rng.shuffle(choices);R=[];current={};by_slot=Counter()
        for j,q in enumerate(choices[:4]):
            vals=[v for v,k in w.entities.items() if k==w.schema[q.predicate].target];target=rng.choice(vals) if j%2==0 else None
            r=req(b,w,laws,q,'q'+str(j),target);R.append(r)
            obs=raw(w,S,q,laws);assert obs[0]=='complete' and {x.object:x.status for x in r.closure.values}==obs[1];current[r.id]=obs
            by_slot.update(obs[2])
        R=tuple(R)
        observed=set(by_slot);typed={(a,p) for p,role in w.schema.items() for a,k in w.entities.items() if k==role.domain};out=typed-observed
        # At most ten distinct offered slots per actual current world, chosen
        # before any reveal; include demanded empty/nonempty and outside demand.
        categories={
            'demand_empty':sorted(z for z in observed if not w.lookup(S,*z)),
            'demand_nonempty':sorted(z for z in observed if w.lookup(S,*z)),
            'demand_shared':sorted(z for z in observed if by_slot[z]>1),
            'outside':sorted(out),
            'guard':sorted(z for z in observed if w.schema[z[1]].functional)}
        slots=[];seen=set()
        for name,candidates in categories.items():
            rng.shuffle(candidates)
            for z in candidates:
                s=InsertionSlot(S,*z)
                if s in seen:continue
                seen.add(s);slots.append((name,s))
                if sum(t==name for t,_ in slots)==2:break
        z=rng.choice(sorted(typed));slots.append(('other_scope',InsertionSlot('unrelated-new',*z)));slots.append(('existing_fit_scope',InsertionSlot('fit-scope',*z)))
        keys=tuple(s for _,s in slots)
        r=insertion_impact(b,w,laws,R,keys,total_work_units=1000000,budget=FULL);assert r.complete
        assert verify_insertion_impact(b,w,laws,R,keys,r,total_work_units=1000000,budget=FULL).ok
        count=Counter();count['requests']=len(R);count['candidate_slots']=len(keys);count['work']=r.work;count['verification_work']=r.verification_work
        for d in r.demands:
            ds=current[d.id][2];assert set(d.demand_slots)==ds
            digest=sha256()
            for a,p in sorted(ds):
                row={'subject':a,'predicate':p,'rows':tuple(sorted((f.key,f.obj,f.source) for f in w.facts if f.scope==S and f.subject==a and f.role==p))}
                digest.update(json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode());digest.update(b'\n')
            assert d.current_signature_digest==digest.hexdigest();count['raw_signature_checks']+=1
        for k,((category,s),imp) in enumerate(zip(slots,r.impacts)):
            role=w.schema[s.predicate];valid=[v for v,t in w.entities.items() if t==role.target];prior=w.lookup(s.scope,s.subject,s.predicate)
            if prior and k%3==0:obj=prior[0].obj;count['same_value_rows']+=1
            elif prior and role.functional:obj=next((v for v in valid if v!=prior[0].obj),prior[0].obj)
            else:obj=rng.choice(valid)
            row=c.Fact(f'prospective-{seed}-{k}',s.scope,s.subject,s.predicate,obj,f'external-source-{k}')
            new=w.revise(add=(row,))
            audit=audit_external_single_insertion(b,w,new,row,total_work_units=1000000);assert audit.ok;count['external_delta_audits']+=1;count['external_delta_audit_work']+=audit.work
            count['predicted_possible']+=len(imp.possibly_changed);count['predicted_unchanged']+=len(imp.unchanged_logical);count['predicted_invalidated']+=len(imp.invalidated_fit)
            for q in R:
                op,ov,od,_=current[q.id];np,nv,nd,_=raw(new,S,q.query,laws)
                pin,_=caller_catalog_pin(b,new,laws,owner=OWNER,context=S);nr=regular_recursive(b,new,pin,q.query,laws,budget=FULL)
                count['actual_query_reveals']+=1
                assert nr.complete==(np=='complete')
                if nr.complete:
                    assert {v.object:v.status for v in nr.values}==nv
                    v=verify_regular(b,new,laws,nr,pin=pin,query=q.query,budget=FULL,capture_slots=True);assert v.ok and {(x.subject,x.predicate) for x in v.slot_signatures}==nd
                    assert not verify_regular(b,new,laws,q.closure,pin=pin,query=q.query,budget=FULL).ok
                    count['fresh_proof_and_old_rejection']+=1
                if q.id in imp.unchanged_logical:
                    assert (op,ov,od)==(np,nv,nd);count['unchanged_exact']+=1
                if q.id in imp.invalidated_fit:
                    assert np=='stale';count['fit_invalidated_exact']+=1;continue
                assert np!='stale'
                logical_changed=(op,ov)!=(np,nv)
                target_changed=goal(op,ov,q.target)!=goal(np,nv,q.target)
                if logical_changed:count['actual_logical_changes']+=1;assert q.id in imp.possibly_changed
                if target_changed:count['actual_requested_goal_changes']+=1;assert q.id in imp.possibly_changed
                if q.id in imp.possibly_changed and not logical_changed:count['possible_but_logically_unchanged']+=1
                if np=='complete':
                    count['endpoint_gains']+=len(nv.keys()-ov.keys());count['endpoint_losses']+=len(ov.keys()-nv.keys())
                    count['observed_status_promotions']+=sum(ov.get(x)=='conditional_law' and nv[x]=='observed' for x in nv)
                    if q.target is not None:
                        count['named_target_newly_available']+=q.target not in ov and q.target in nv
                        count['named_target_lost']+=q.target in ov and q.target not in nv
                    if nd-od:count['new_demand_queries']+=1;assert q.id in imp.possibly_changed
                    if logical_changed and nd-od:count['new_demand_and_logical_change']+=1
                else:
                    assert np=='conflict' and q.id in imp.possibly_changed
                    count['reachable_conflict_refusals']+=1
                    count['previous_endpoints_unqualified_after_conflict']+=len(ov)
        tot.update(count);rows.append({'seed':seed,'regime':reg,**count})
    return {'actual_worlds':len(rows),'summary':dict(tot),'rows':rows,'scope':'complete current caller catalog and verified demand, exact detached single external insertion, no empirical/native/production guarantee; candidate offer chosen before reveal; fit invalidation not gain'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();r=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(r,indent=2));print(json.dumps(r['summary'],indent=2))
