"""Fresh actual external-revision finite hypothesis lifecycle qualification."""
import argparse,json,random
from statistics import median
from pathlib import Path
from collections import Counter
from dataclasses import replace
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .benchmark_hypothetical_typed_transfer import large as typed_large
from .benchmark_hypothetical_oracle import literal_oracle,exhaustive_oracle
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_hypothetical import Proposal,minimal_hypothetical_completion
from .regular_recursive import certified_regular_read
from .hypothetical_lifecycle import track_hypothetical_lifecycle,verify_hypothetical_lifecycle

def make(c,kind,seed):
    if kind=='typed':
        w,q,laws,target,ps,_=typed_large(c,'guarded',11,seed)
        # 3 distinct typed branches, no separate source semantics on ID.
        by={p.id:p for p in ps}
        ps=ps+(replace(by['seed0'],id='duplicate-seed0'),)
        g=by['guardYES'];gno=by['guardNO'];path=by['ab0'];path2=by['bc0'];seed1=by['seed0'];alt=(by['ab1'],by['bc1'],by['seed1']);altseed=by['seed1']
        conditional_out=('b0','hB',target)
    else:
        rng=random.Random(seed);n=12+(seed%7);target=f'x{n-1}';reserve=f'x{n-2}';order=[1]+rng.sample(list(range(2,n-2)),n-4)
        edges={(0,1),(1,0)}|{(a,b) for a,b in zip(order,order[1:])}
        guards=[(a,'yes' if rng.random()<.65 else 'no') for a in range(1,n-2) if rng.random()<.55]
        w,q,laws=fixture(c,n,sorted(edges),direction='right',seed=False,guarded=True,guards=guards)
        laws+=(c.Law('jump-alt',('jump','reach'),'step'),)
        g=Proposal('guardYES','x0','g','yes');gno=Proposal('guardNO','x0','g','no')
        path=Proposal('path','x0','edge',reserve);path2=None
        seed1=Proposal('remote-seed',reserve,'reach',target)
        altseed=Proposal('local-seed','x1','reach',target);alt=(altseed,)
        ps=(g,gno,path,seed1,altseed,replace(altseed,id='duplicate-local'),
            Proposal('alternate-path','x0','jump','x3'),Proposal('alternate-distal','x3','reach',target),
            Proposal('irrelevant','x4','jump','x5'),Proposal('other-observation','x1','reach','x0'))
        conditional_out=('x0','step',target)
    def fact(p,key=None):return c.Fact(key or 'actual-'+p.id,S,p.subject,p.predicate,p.object,'external-source-'+(key or p.id))
    guard=fact(g,'actual-guard');rootpath=fact(path,'actual-path')
    path_more=(fact(path2,'actual-path-more'),) if path2 else ()
    first=fact(seed1,'actual-first-seed');alts=tuple(fact(p,'external-alt-'+p.id) for p in alt)
    altfact=next(x for x in alts if x.role==altseed.predicate and x.subject==altseed.subject)
    corroborate=replace(altfact,key='corroborating-actual',source='another-external-source')
    direct=c.Fact('direct-outside-universe',S,q.subject,q.predicate,target,'outside-source')
    outside=c.Fact('conditional-outside-universe',S,*conditional_out,'outside-conditional-source')
    no=fact(gno,'actual-guard-no');yes_again=fact(g,'actual-guard-yes-again')
    events=[
        ('unrelated',(),(c.Fact('unrelated','background',path.subject,path.predicate,path.object,'unrelated-source'),)),
        ('reveal_guard',(),(guard,)),
        ('reveal_partial_path',(),(rootpath,)+path_more),
        ('observe_out_of_universe',(),(direct,)),
        ('retract_out_of_universe',(direct.key,),()),
        ('reveal_first_base',(),(first,)),
        ('reveal_alternative_base',(),alts),
        ('retract_first_base',(first.key,),()),
        ('source_corroboration',(),(corroborate,)),
        ('retract_alternative_source',(altfact.key,),()),
        ('retract_last_base',(corroborate.key,),()),
        ('guard_opposite',(guard.key,),(no,)),
        ('guard_restored',(no.key,),(yes_again,)),
        ('conditional_out_of_universe',(),(outside,)),
        ('retract_conditional_out_of_universe',(outside.key,),())
    ]
    steps=[('initial',w)]
    for name,retract,add in events:
        w=w.revise(retract=retract,add=add);steps.append((name,w))
    return q,laws,target,ps,steps

def oracle_observations(w,ps):
    result={}
    for p in ps:
        fs=w.lookup(S,p.subject,p.predicate);vs={f.obj for f in fs};functional=w.schema[p.predicate].functional
        status='ambiguous_functional' if functional and len(vs)>1 else 'observed' if p.object in vs else 'contradicted_functional' if functional and vs else 'absent'
        result[p.id]=(status,{(f.key,f.obj,f.source) for f in fs},{(f.key,f.source) for f in fs if f.obj==p.object})
    return result

def actual_observations(r):
    return {x.proposal.id:(x.status,{(a.id,v.object,a.source) for v in x.actual_values for a in v.receipts},{(a.id,a.source) for a in x.matching_receipts}) for x in r.proposal_observations}

def goal(w,q,laws,target):
    present=literal_oracle(w,q,laws,target,())
    return 'observed' if present and any(x.obj==target for x in w.lookup(S,q.subject,q.predicate)) else 'conditional' if present else 'unknown'

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];branches=[];caps=(4096,16384,65536,262144);wins={str(x):Counter() for x in caps}
    for i,kind in enumerate(('homogeneous','typed')*6):
        q,laws,target,ps,steps=make(c,kind,3190091+i*313)
        for j in range(1,len(steps)):
            old=steps[j-1][1];event,w=steps[j];op,opfee=caller_catalog_pin(b,old,laws,owner=OWNER,context=S);p,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
            prior=minimal_hypothetical_completion(b,old,op,q,laws,target=target,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL)
            assert prior.complete
            expected_obs=oracle_observations(w,ps);expected_goal=goal(w,q,laws,target)
            expected_remaining=exhaustive_oracle(w,q,laws,target,ps) if expected_goal=='unknown' else set()
            oldfamilies={frozenset(x.proposal_ids) for x in prior.plans}
            disappeared=oldfamilies-expected_remaining
            actual_realized={f for f in oldfamilies if all(expected_obs[k][0]=='observed' for k in f)}
            row=dict(kind=kind,sequence=i,step=j,event=event,prior_plans=len(oldfamilies),current_goal=expected_goal,remaining_plans=len(expected_remaining),proposal_observations=dict(Counter(x[0] for x in expected_obs.values())),realized_not_proof=len(actual_realized),naive_disappeared=len(disappeared),naive_false_realized=len(disappeared-actual_realized))
            def attempt(mode,cap):
                if fee+opfee>cap:return None,cap
                remain=cap-fee-opfee
                if mode=='cold':
                    actual=certified_regular_read(b,w,p,q,laws,total_work_units=remain,budget=FULL)
                    used=actual.work
                    if not actual.complete:return None,used+fee+opfee
                    v=next((x for x in actual.result.values if x.object==target),None)
                    if ('unknown' if v is None else 'observed' if v.status=='observed' else 'conditional')!=expected_goal:errors.append((kind,i,j,'cold_goal'))
                    if v is None:
                        r=minimal_hypothetical_completion(b,w,p,q,laws,target=target,proposals=ps,declared_universe=True,total_work_units=remain-used,budget=FULL)
                        used+=r.work
                        if not r.complete:return None,used+fee+opfee
                        if {frozenset(z.proposal_ids) for z in r.plans}!=expected_remaining:errors.append((kind,i,j,'cold_family'))
                    return actual,used+fee+opfee
                r=track_hypothetical_lifecycle(b,old,op,laws,prior,w,p,laws,q,target=target,proposals=ps,total_work_units=remain,reissued_proposals=ps,declared_universe=True,method='symbolic',budget=FULL,census_mode=mode)
                used=r.work+fee+opfee;assert used<=cap
                if r.complete:
                    if actual_observations(r)!=expected_obs or r.current_goal_status!=expected_goal or {frozenset(z.proposal_ids) for z in r.prior_plan_realizations if z.status=='all_observed_not_proof'}!=actual_realized:errors.append((kind,i,j,mode,cap,'lifecycle_oracle'))
                    got={frozenset(z.proposal_ids) for z in r.remaining_completion.plans} if r.remaining_completion else set()
                    if got!=expected_remaining:errors.append((kind,i,j,mode,cap,'remaining_family'))
                elif r.census_complete or r.current_actual_proof is not None or r.remaining_completion is not None:errors.append((kind,i,j,mode,cap,'unexpected_partial'))
                return r,used
            for m in ('cold','per_proposal','grouped'):
                r,used=attempt(m,FULL.max_work_units)
                if r is None or not r.complete:errors.append((kind,i,j,m,'full_refusal'))
                row[m]=dict(work=used,complete=bool(r and r.complete))
                if m=='grouped' and r.complete:
                    v=verify_hypothetical_lifecycle(b,old,op,laws,prior,w,p,laws,q,r,target=target,proposals=ps,reissued_proposals=ps,declared_universe=True,method='symbolic',total_work_units=FULL.max_work_units,budget=FULL)
                    if not v.ok:errors.append((kind,i,j,'external_replay',v.reason))
                    row[m].update(lookups=r.actual_slot_lookups,independent_lookups=r.independent_slot_lookups,prior_verify=r.prior_verification_work,current_actual=r.current_actual_work,remaining=r.remaining_work,observation=r.observation_work,independent_observation=r.observation_verification_work)
                if m=='per_proposal' and r.complete:row[m]['lookups']=r.actual_slot_lookups
                for cap in caps:
                    z,used2=attempt(m,cap);assert used2<=cap;wins[str(cap)][m]+=int(z is not None and z.complete)
            row['naive_work_with_prior_verification']=row['cold']['work']+row['grouped']['prior_verify']+len(prior.plans)+len(expected_remaining)
            rows.append(row)
        # Separate actual reachable functional conflict and stale fit from
        # last complete cut, then explicit external fixture law declaration.
        old=steps[-1][1];op,_=caller_catalog_pin(b,old,laws,owner=OWNER,context=S)
        prior=minimal_hypothetical_completion(b,old,op,q,laws,target=target,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL)
        gp='gA' if kind=='typed' else 'g';g=old.lookup(S,q.subject,gp);assert len(g)==1
        bad=old.revise(add=(c.Fact('actual-guard-conflict',S,q.subject,gp,'no' if g[0].obj=='yes' else 'yes','external-conflict'),))
        bp,_=caller_catalog_pin(b,bad,laws,owner=OWNER,context=S)
        conflict=track_hypothetical_lifecycle(b,old,op,laws,prior,bad,bp,laws,q,target=target,proposals=ps,total_work_units=FULL.max_work_units,budget=FULL)
        if conflict.status!='current_goal_refused' or conflict.current_goal_status!='conflict_refused' or not conflict.census_complete or conflict.current_actual_proof is not None or any(x.status!='ambiguous_functional' for x in conflict.proposal_observations if x.proposal.predicate==gp and x.proposal.subject==q.subject):errors.append((kind,i,'conflict_branch'))
        fixed=tuple(replace(l,fit_versions=((S,old.scope_versions[S]),)) for l in laws);fp,_=caller_catalog_pin(b,old,fixed,owner=OWNER,context=S)
        oldfit=minimal_hypothetical_completion(b,old,fp,q,fixed,target=target,proposals=ps,declared_universe=True,total_work_units=FULL.max_work_units,budget=FULL)
        changed=old.revise(add=(c.Fact('actual-fit-edit',S,q.subject,q.predicate,target,'explicit-external'),));np,_=caller_catalog_pin(b,changed,fixed,owner=OWNER,context=S)
        stale=track_hypothetical_lifecycle(b,old,fp,fixed,oldfit,changed,np,fixed,q,target=target,proposals=ps,total_work_units=FULL.max_work_units,budget=FULL)
        if stale.current_goal_status!='stale_fit_refused' or not stale.census_complete or stale.current_actual_proof is not None:errors.append((kind,i,'stale_branch'))
        requalified=tuple(replace(l,fit_versions=((S,changed.scope_versions[S]),)) for l in fixed);cp,_=caller_catalog_pin(b,changed,requalified,owner=OWNER,context=S)
        rq=track_hypothetical_lifecycle(b,old,fp,fixed,oldfit,changed,cp,requalified,q,target=target,proposals=ps,reissued_proposals=ps,declared_universe=True,method='symbolic',total_work_units=FULL.max_work_units,budget=FULL)
        if not rq.complete or not rq.catalog_changed or rq.current_goal_status!='observed' or rq.empirical_law_authority:errors.append((kind,i,'requalified_fixture'))
        cv=verify_hypothetical_lifecycle(b,old,op,laws,prior,bad,bp,laws,q,conflict,target=target,proposals=ps,total_work_units=FULL.max_work_units,budget=FULL)
        sv=verify_hypothetical_lifecycle(b,old,fp,fixed,oldfit,changed,np,fixed,q,stale,target=target,proposals=ps,total_work_units=FULL.max_work_units,budget=FULL)
        rv=verify_hypothetical_lifecycle(b,old,fp,fixed,oldfit,changed,cp,requalified,q,rq,target=target,proposals=ps,reissued_proposals=ps,declared_universe=True,method='symbolic',total_work_units=FULL.max_work_units,budget=FULL)
        if not (cv.ok and sv.ok and rv.ok):errors.append((kind,i,'separate_external_replays',cv.reason,sv.reason,rv.reason))
        branches.append(dict(kind=kind,sequence=i,conflict=conflict.current_goal_status,conflict_census=conflict.census_complete,stale=stale.current_goal_status,stale_census=stale.census_complete,requalified_current=rq.current_goal_status,requalified_catalog_changed=rq.catalog_changed,external_replays=sum((cv.ok,sv.ok,rv.ok))))
    summary=dict(sequences=12,revisions=len(rows),separate_branches=len(branches)*3,complete=sum(r['grouped']['complete'] for r in rows),old_plans=sum(r['prior_plans'] for r in rows),actual_realized_not_proof=sum(r['realized_not_proof'] for r in rows),naive_disappeared=sum(r['naive_disappeared'] for r in rows),naive_false_realized=sum(r['naive_false_realized'] for r in rows),current_remaining_plans=sum(r['remaining_plans'] for r in rows),observations=dict(Counter({k:sum(r['proposal_observations'].get(k,0) for r in rows) for k in ('observed','absent','contradicted_functional','ambiguous_functional','stale_type')})),
        grouped_wins=sum(r['grouped']['work']<r['per_proposal']['work'] for r in rows),median_grouped_ratio=median(r['grouped']['work']/r['per_proposal']['work'] for r in rows),actual_grouped_lookups=sum(r['grouped']['lookups'] for r in rows),actual_per_proposal_lookups=sum(r['per_proposal']['lookups'] for r in rows),work={m:sum(r[m]['work'] for r in rows) for m in ('cold','per_proposal','grouped')},naive_work=sum(r['naive_work_with_prior_verification'] for r in rows),goal_status=dict(Counter(r['current_goal'] for r in rows)))
    return dict(rows=rows,branches=branches,summary=summary,equal_caps=wins,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k not in ('rows','branches')},indent=2));assert not d['errors']
