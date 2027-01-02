"""Prospective actual current recursive why-not reveal/retraction sequences."""
import argparse,json,random
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median
from collections import Counter
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import FULL,S,fixture
from .benchmark_regular_why_not_oracle import raw_oracle
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .regular_why_not import explain_right_why_not,verify_right_why_not
from .regular_why_not_followup import followup_right_why_not,verify_right_why_not_followup

def make_sequence(c,n,reg,seed):
    rng=random.Random(seed);active=n-2;order=[0]+rng.sample(list(range(1,active)),active-1)
    edges={(a,b) for a,b in zip(order,order[1:]+order[:1])}
    edges.update((a,b) for a,b in product(range(active),repeat=2) if a!=b and rng.random()<(.035 if reg=='sparse' else .10))
    guards=tuple((a,'yes' if rng.random()<.75 else 'no') for a in range(1,active) if rng.random()<.65)
    w,q,laws=fixture(c,n,sorted(edges),direction='right',seed=False,guarded=True,guards=guards)
    # Independent unguarded local alternate path and observed terminal seed
    # not supplied yet; all current actual answers initially unknown.
    laws+= (c.Law('jump-alt',('jump','reach'),'step'),)
    steps=[('initial',w)];target=f'x{n-1}';reserve=f'x{n-2}'
    g=c.Fact('root-guard',S,'x0','g','yes','external-guard')
    rootjump=c.Fact('root-jump',S,'x0','jump',reserve,'external-edge')
    altjump=c.Fact('alt-jump',S,'x0','jump',f'x{order[1]}','external-edge2')
    base=c.Fact('ground-reserve',S,reserve,'reach',target,'external-ground1')
    alt=c.Fact('ground-alt',S,f'x{order[1]}','reach',target,'external-ground2')
    corroborate=replace(alt,key='ground-corroboration',source='external-ground3')
    direct=c.Fact('direct',S,'x0','reach',target,'external-head')
    # Fixed independent revision plan, not selected from GOA responses.
    events=[
        ('unrelated',(),(c.Fact('unrelated','background','x0','edge',f'x{order[1]}','background'),)),
        ('reveal_guard',(),(g,)),
        ('reveal_path',(),(rootjump,altjump)),
        ('reveal_base',(),(base,)),
        ('alternate_base',(),(alt,)),
        ('retract_first_base',(base.key,),()),
        ('corroborating_source',(),(corroborate,)),
        ('retract_alternate_base',(alt.key,),()),
        ('retract_last_base',(corroborate.key,),()),
        ('observe_target',(),(direct,)),
        ('retract_observed_target',(direct.key,),()),
        ('disable_guard',(g.key,),(replace(g,key='root-guard-no',obj='no',source='external-no'),)),
        ('reenable_guard',('root-guard-no',),(replace(g,key='root-guard-yes-again',source='external-yes-again'),)),
        ('retract_path',(rootjump.key,),()),
    ]
    for name,retract,add in events:
        w=w.revise(retract=retract,add=add);steps.append((name,w))
    return q,laws,target,steps

def goal(w,q,target,values):
    if target not in values:return 'unknown'
    return 'observed' if any(r.obj==target for r in w.lookup(S,q.subject,q.predicate)) else 'conditional'

def expected_delta(old,new,q,laws,target):
    oq,_,ov,_=raw_oracle(old,q,laws);nq,_,nv,_=raw_oracle(new,q,laws)
    ok={(x[0],x[1]) for x in oq} if target not in ov else set()
    nk={(x[0],x[1]) for x in nq} if target not in nv else set()
    old_causes={k:{x[2:] for x in oq if x[:2]==k} for k in ok}
    new_causes={k:{x[2:] for x in nq if x[:2]==k} for k in nk}
    expected={}
    for k in ok:
        fs=new.lookup(S,*k);vs={f.obj for f in fs}
        status='conflicting_observations_now' if new.schema[k[1]].functional and len(vs)>1 else 'observed_now' if vs else 'still_empty_demanded' if k in nk else 'still_empty_not_questioned'
        # Source receipts actual current fact IDs, object and source.
        rows={(f.key,f.obj,f.source) for f in fs}
        expected[k]=(status,rows,k in nk,new_causes.get(k,set())-old_causes[k],old_causes[k]-new_causes.get(k,set()))
    return expected,nk-ok,goal(old,q,target,ov),goal(new,q,target,nv),ok-nk

def actual_delta(r):
    return {(x.subject,x.predicate):(x.status,{(a.id,v.object,a.source) for v in x.values for a in v.receipts},x.current_question_present,set(x.added_cause_keys),set(x.removed_cause_keys)) for x in r.previous_questions}

def run(c):
    b=bind_hkb_read(c.read);rows=[];errors=[];caps=(4096,16384,65536,262144);wins={str(x):Counter() for x in caps};branches=[]
    for i,(n,reg,rep) in enumerate(product((9,24,60),('sparse','branch'),range(3))):
        q,laws,target,steps=make_sequence(c,n,reg,1930091+i*313)
        old=steps[0][1];op,opfee=caller_catalog_pin(b,old,laws,owner=OWNER,context=S)
        prior=explain_right_why_not(b,old,op,q,laws,target=target,total_work_units=FULL.max_work_units,budget=FULL,shared=False)
        assert prior.complete
        for j,(event,w) in enumerate(steps[1:],1):
            p,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
            expected,added,gb,ga,naive=expected_delta(old,w,q,laws,target)
            row=dict(n=n,regime=reg,rep=rep,event=event,step=j,old_questions=len(prior.questions),expected_new=len(added),expected_goal_before=gb,expected_goal_after=ga,naive_removed=len(naive),false_naive_resolution=sum(expected[k][0]!='observed_now' for k in naive),true_resolved=sum(x[0]=='observed_now' for x in expected.values()))
            def attempt(mode,cap):
                if fee+opfee>cap:return None,cap
                remain=cap-fee-opfee
                if mode=='current_cold':
                    r=explain_right_why_not(b,w,p,q,laws,target=target,total_work_units=remain,budget=FULL,shared=False)
                    used=fee+opfee+r.work
                    if r.complete and (goal(w,q,target,{v.object for v in r.closure.values})!=ga or {(x.subject,x.predicate) for x in r.questions}-{(x.subject,x.predicate) for x in prior.questions}!=added):errors.append((n,reg,rep,event,mode,cap,'cold_oracle'))
                    return r,used
                r=followup_right_why_not(b,old,op,laws,prior,w,p,laws,q,target=target,total_work_units=remain,budget=FULL,mode=mode)
                used=fee+opfee+r.work
                if r.complete:
                    if actual_delta(r)!=expected or {(x.subject,x.predicate) for x in r.newly_exposed_questions}!=added or (r.goal_before,r.goal_after)!=(gb,ga) or not r.old_receipt_current_rejected:errors.append((n,reg,rep,event,mode,cap,'delta_oracle'))
                elif r.previous_questions or r.newly_exposed_questions or r.current is not None:errors.append((n,reg,rep,event,mode,cap,'partial_exposed'))
                assert used<=cap;return r,used
            newprior=None
            for m in ('current_cold','all_slots','retained_current'):
                rr,used=attempt(m,FULL.max_work_units)
                row[m]=dict(work=used,complete=rr.complete)
                if not rr.complete:errors.append((n,reg,rep,event,m,'full_refusal',rr.reason))
                if m=='retained_current' and rr.complete:
                    newprior=rr.current
                    row[m].update(direct=rr.direct_current_slots,reused=rr.reused_current_empty_slots,old_verify=rr.prior_verification_work,current=rr.current_work,comparison=rr.comparison_work,stale_rejection=rr.stale_rejection_work)
                    v=verify_right_why_not_followup(b,old,op,laws,prior,w,p,laws,q,rr,target=target,total_work_units=FULL.max_work_units,budget=FULL)
                    if not v.ok:errors.append((n,reg,rep,event,'external_verify',v.reason))
                for cap in caps:
                    z,used2=attempt(m,cap);assert used2<=cap;wins[str(cap)][m]+=int(z is not None and z.complete)
            # Output-only set diff on previously independently qualified old
            # result and fresh cold current result. The naïve claim removed =
            # resolved is deliberately scored, not used as authority.
            row['naive_work_with_prior_verification']=row['current_cold']['work']+row['retained_current']['old_verify']+len(prior.questions)+len(newprior.questions)
            if newprior is None:raise AssertionError(errors[-1])
            rows.append(row);old,op,opfee,prior=w,p,fee,newprior
        # Reachable current functional conflict and stale fit, genuine
        # detached external branches from the same prospective last Map.
        current_guard=old.lookup(S,'x0','g');assert len(current_guard)==1
        bad=old.revise(add=(c.Fact('conflicting-guard',S,'x0','g','no' if current_guard[0].obj=='yes' else 'yes','new-conflict'),))
        bp,_=caller_catalog_pin(b,bad,laws,owner=OWNER,context=S)
        f=followup_right_why_not(b,old,op,laws,prior,bad,bp,laws,q,target=target,total_work_units=FULL.max_work_units,budget=FULL)
        if f.status!='current_refused' or f.goal_after!='conflict_refused' or f.previous_questions:errors.append((n,reg,rep,'conflict_branch',f.status,f.reason))
        fixed=tuple(replace(l,fit_versions=((S,old.scope_versions[S]),)) for l in laws)
        fp,_=caller_catalog_pin(b,old,fixed,owner=OWNER,context=S)
        oldfit=explain_right_why_not(b,old,fp,q,fixed,target=target,total_work_units=FULL.max_work_units,budget=FULL,shared=False);assert oldfit.complete
        changed=old.revise(add=(c.Fact('fit-change',S,'x0','reach',target,'external-new'),))
        cp,_=caller_catalog_pin(b,changed,fixed,owner=OWNER,context=S)
        fs=followup_right_why_not(b,old,fp,fixed,oldfit,changed,cp,fixed,q,target=target,total_work_units=FULL.max_work_units,budget=FULL)
        if fs.status!='current_refused' or fs.goal_after!='refused' or fs.previous_questions:errors.append((n,reg,rep,'stale_branch',fs.status,fs.reason))
        branches.append(dict(n=n,regime=reg,rep=rep,reachable_conflict=f.status,conflict_goal=f.goal_after,stale_fit=fs.status,stale_goal=fs.goal_after))
    summary=dict(sequences=18,revisions=len(rows),separate_conflict_and_stale=len(branches)*2,complete=sum(r['retained_current']['complete'] for r in rows),naive_removed=sum(r['naive_removed'] for r in rows),naive_false_resolutions=sum(r['false_naive_resolution'] for r in rows),true_resolutions=sum(r['true_resolved'] for r in rows),newly_exposed_questions=sum(r['expected_new'] for r in rows),retained_current_slots=sum(r['retained_current']['reused'] for r in rows),exact_direct_current_slots=sum(r['retained_current']['direct'] for r in rows),retained_wins=sum(r['retained_current']['work']<r['all_slots']['work'] for r in rows),median_retained_ratio=median(r['retained_current']['work']/r['all_slots']['work'] for r in rows),work={m:sum(r[m]['work'] for r in rows) for m in ('current_cold','all_slots','retained_current')},naive_work=sum(r['naive_work_with_prior_verification'] for r in rows),goal_transitions=dict(Counter(r['expected_goal_before']+'->'+r['expected_goal_after'] for r in rows)))
    return dict(rows=rows,branches=branches,summary=summary,equal_caps=wins,errors=errors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--out',required=True);a=p.parse_args();d=run(load_core(a.hkb_core));Path(a.out).write_text(json.dumps(d,indent=2));print(json.dumps({k:v for k,v in d.items() if k not in ('rows','branches')},indent=2));assert not d['errors']
