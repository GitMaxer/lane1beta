"""Public detached integration smoke: explicit ambiguity, revision and intervals.

All observations below are synthetic HKB fixtures. Uses actual independently
pinned HKB classes, no native activation or external acquisition authority.
The external revision is performed by fixture caller, never GOA.
"""
import json
import os
from dataclasses import replace
from .benchmark_pipeline import load_actual
from .integration_demo_v2 import run as previous_demo
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin,select_laws_scan
from .proofs import Query
from .extraction import GraphRequest,NavigationBatch,NavigationSeed
from .navigation_read import NavigationIntent
from .navigation_clarification import AuthorizedQuestion,ClarificationBudget
from .logical_orchestration import LogicalTask
from .logical_alternatives import LogicalAlternativeTask
from .cognitive_menu import (dispatch,LogicalReuseIntent,LogicalAlternativesIntent,
                             ClarificationIntent,GraphIntent,RepairQuestionIntent)
from .repair_followup import followup
from .nested_reasoning import nested_reason,NestedBudget
from .nested_revision_verify import verify_revision

def run(h):
    rows=previous_demo(h)['rows'];binding=bind_hkb_read(h.read);owner='integration_demo_v3';scope='C'
    def add(label,w,intent,expect,**options):
        cap=options.pop('budget',200000);generation=w.version
        r=dispatch(w,intent,budget=cap,hkb_binding=binding,**options)
        assert r.status==expect,(label,r.status,r.reason)
        assert r.charged<=r.effective_budget and not r.execution_permitted and w.version==generation
        rows.append(dict(case=label,status=r.status,reason=r.reason,work=r.charged,scope=r.cost_scope,execution_permitted=False))
        return r
    def pin(w,laws):
        p,work=caller_catalog_pin(binding,w,laws,owner=owner,context=scope)
        return p,work

    entities={x:'T' for x in ('a','b','m','n','x','y')}
    roles=tuple(h.Role(r,'T','T',r=='label') for r in ('edge','leaf','head','mid','label'))
    raw=(('e1','a','edge','m','s1'),('e2','b','edge','n','s2'),
         ('l1','m','leaf','x','s3'),('l2','n','leaf','x','s4'),
         ('t1','a','label','m','s5'),('t2','b','label','n','s6'))
    w=h.Map(entities,roles,tuple(h.Fact(i,scope,a,p,b,s) for i,a,p,b,s in raw))
    laws=(h.Law('inner',('edge',),'mid'),h.Law('outer',('mid','leaf'),'head'))
    p,_=pin(w,laws);t=LogicalTask(p,laws,Query('a','head'))
    a=add('same_call_reused_logical_task',w,LogicalReuseIntent(t),'conditional_derived')
    assert a.result.primary_qualified
    cue=(1.,)+(0.,)*63
    def batch(w,laws):
        p,_=pin(w,laws)
        req=GraphRequest(owner,w.version,scope,('head',),cue=cue,active_zones=(0,),min_score=.9,expected_scope_version=w.scope_versions[scope])
        n=NavigationIntent(req);batch=NavigationBatch(owner,w.version,scope,(NavigationSeed('a',0,cue),NavigationSeed('b',0,cue)))
        return n,batch,LogicalAlternativeTask(n,p,laws)
    n,b,lt=batch(w,laws)
    r=add('equal_geometry_independent_logical_agreement',w,LogicalAlternativesIntent(lt,'shared_sequential'),'invariant_conditional_over_selected',navigation=b)
    assert r.result.every_candidate_qualified and not r.result.identity_verified
    assert {v[0] for v in r.result.invariant_conditional_values}=={'x'}
    menu=(AuthorizedQuestion(scope,w.scope_versions[scope],'label'),)
    q=add('authorized_navigation_clarification',w,ClarificationIntent(n,menu,ClarificationBudget(max_depth=1)),'clarification_complete',navigation=b)
    assert q.result.tree_independently_verified and not q.result.identity_verified
    # Current external retraction and replacement change logical endpoint.
    changed=w.revise(retract=('l2',),add=(h.Fact('l3',scope,'n','leaf','y','s7'),))
    refused=add('stale_old_geometry_and_catalog',changed,LogicalAlternativesIntent(lt,'shared_sequential'),'refused',navigation=b)
    n2,b2,lt2=batch(changed,laws)
    a=add('new_revision_competing_logical_alternatives',changed,LogicalAlternativesIntent(lt2,'shared_sequential'),'ambiguous_conditional_alternatives',navigation=b2)
    assert not a.result.invariant_conditional_values
    missing=changed.revise(retract=('l3',));n3,b3,lt3=batch(missing,laws)
    a=add('unknown_not_negative_evidence',missing,LogicalAlternativesIntent(lt3,'shared_sequential'),'ambiguous_or_unresolved',navigation=b3)
    assert not a.result.invariant_conditional_values

    # A true current conflict under positive functional-slot semantics.
    rw=h.Map({x:'T' for x in ('a','b','c','d','e','yes','no')},tuple(h.Role(p,'T','T',p in ('p','g')) for p in ('p','q','r','g','h')),
        tuple(h.Fact(f'f{i}',scope,a,p,b,s) for i,(a,p,b,s) in enumerate((
        ('a','p','b','b'),('a','p','c','c'),('a','g','yes','y'),('a','g','no','n'),('b','q','d','s'),('c','q','e','s'),('b','r','e','s'),('c','r','d','s')))))
    rl=(h.Law('yes',('p','q'),'h',guard=('g','yes')),h.Law('no',('p','r'),'h',guard=('g','no')))
    rp,_=pin(rw,rl);rq=Query('a','h')
    plan=add('local_conflict_repair_question',rw,RepairQuestionIntent(rp,rl,rq,2),'conditional_question_plan').result
    ask=plan.qualified_plan.nodes[0].slot
    # External fixture removes exactly one conflicting observed value.
    facts=rw.lookup(scope,*ask);nw=rw.revise(retract=(facts[0].key,));np,_=pin(nw,rl)
    res=followup(binding,rw,rl,plan.source.result,plan.qualified_plan,nw,rl,pin=np,query=rq,total_work_units=200000)
    assert res.complete and res.status=='advanced' and not res.execution_permitted
    rows.append(dict(case='externally_revised_conflict_followup',status=res.status,reason=res.reason,work=res.work,execution_permitted=False))
    corr=rw.revise(add=(h.Fact('corroborating',scope,*ask,facts[0].obj,'other_group'),));cp,_=pin(corr,rl)
    res=followup(binding,rw,rl,plan.source.result,plan.qualified_plan,corr,rl,pin=cp,query=rq,total_work_units=200000)
    assert res.complete and res.status=='unresolved' and not res.answered
    rows.append(dict(case='corroboration_not_conflict_resolution',status=res.status,reason=res.reason,work=res.work,execution_permitted=False))

    # Bounded verified graph intervals intentionally remain hypotheses.
    req=GraphRequest(owner,rw.version,scope,('p','g'),subjects=('a',),expected_scope_version=rw.scope_versions[scope])
    for purpose in ('kplex_interval','quasiclique_interval'):
        for method in ('direct_cover','weighted_cover'):
            a=add(purpose+'_'+method,rw,GraphIntent(req,purpose,method),'relaxed_hypothesis_interval')
            assert a.result.epistemic_kind=='hypothesis' and a.result.L<=a.result.U

    # Current independent nested verifier: old closure structure can be reused
    # only after new caller-produced proof and current catalog/witness checks.
    old=None;proof_query=Query('a','head')
    for label,world in (('initial',w),('external_source_change',w.revise(retract=('e1',),add=(h.Fact('eNew',scope,'a','edge','m','different_source'),)))):
        p,pin_work=pin(world,laws);s=select_laws_scan(binding,world,laws,p,proof_query.predicate)
        assert s.complete
        result=nested_reason(world,proof_query,s.materialize(binding),owner=owner,context=scope,
             expected_generation=world.version,expected_scope_version=world.scope_versions[scope],
             expected_law_digest=s.law_digest,selection_digest=s.selection_digest,budget=NestedBudget(),shared_prefix=True)
        v=verify_revision(binding,world,laws,p,s,result,total_work_units=200000,prior=old)
        assert v.ok and v.complete and not v.execution_permitted and not v.source_independence
        old=v.handle
        rows.append(dict(case='nested_revision_'+label,status='current_verified',reason=v.reason,work=v.work,
                         prior_setup_units=pin_work+s.work_units,producer_work=result.work,total_current_work=pin_work+s.work_units+result.work+v.work,execution_permitted=False))
    return dict(authority='exact_pinned_HKB_Map_synthetic_fixtures',hkb_writes=0,GOA_physical_ticks=0,rows=rows)

if __name__=='__main__':print(json.dumps(run(load_actual(os.environ['GOA_HKB_CORE_PATH'])),indent=2))
