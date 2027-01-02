from dataclasses import replace
from .test_repair_questions import core,prep,xor,run,QB
from .benchmark_repair_reasoning import FULL,S
from .law_catalog import caller_catalog_pin
from .repair_followup import followup
from .repair_perspective import PerspectiveHypothesis
from .repair_reasoning import Choice

def invoke(core,c,p,w,*,laws=None,hypothesis=None,mode='validate',cap=1000000):
    b,old,op,q,ol,a=c;laws=ol if laws is None else laws
    pin,_=caller_catalog_pin(b,w,laws,owner=op.owner,context=op.context)
    if hypothesis is not None:hypothesis=replace(hypothesis,pin=pin)
    return followup(b,old,ol,a,p,w,laws,pin=pin,query=q,current_hypothesis=hypothesis,total_work_units=cap,repair_budget=FULL,question_budget=QB,mode=mode)
def plan(core):
    c=prep(core,xor(core));p=run(c,replace(QB,max_questions=2));assert p.plan_complete
    return c,p
def keys(w,p):
    n=p.nodes[0];k=n.slot;rows=w.lookup(S,*k);return k,rows
def test_actual_removal_and_corroboration(core):
    c,p=plan(core);w=c[1];k,rows=keys(w,p)
    x=w.revise(retract=(rows[0].key,));v=invoke(core,c,p,x)
    assert v.complete and v.status=='advanced' and v.answered[0][:3]==(*k,rows[1].obj) and v.next_question
    r=invoke(core,c,p,x,mode='cold');assert r.complete and r.actual==v.actual and r.new_plan.plan_complete and r.work>v.work
    s=w.revise(add=(core.Fact('another',S,*k,rows[0].obj,'independent'),));v=invoke(core,c,p,s)
    assert v.complete and v.status=='unresolved' and not v.answered and v.next_question==k
    x=w.revise(retract=tuple(x.key for x in rows));v=invoke(core,c,p,x)
    assert not v.complete and v.status=='unresolved' and not v.answered
def test_drift_and_explicit_current_hypothesis(core):
    c,p=plan(core);w=c[1];k,rows=keys(w,p)
    h=PerspectiveHypothesis(c[2],choices=(Choice(*k,rows[0].obj),))
    v=invoke(core,c,p,w,hypothesis=h)
    assert v.complete and v.status=='advanced' and v.answered[0][-1]=='explicit_current_hypothesis'
    bad=w.revise(add=(core.Fact('new',S,*k,'d','new'),))
    v=invoke(core,c,p,bad);assert not v.complete and v.status=='drift'
    bad=w.revise(retract=(rows[0].key,),add=(core.Fact('new',S,'a','h','yes','new'),))
    v=invoke(core,c,p,bad)
    assert not v.complete and v.status=='drift'
    bad=invoke(core,c,p,w,laws=(*c[4],core.Law('newlaw',('p',),'h')))
    assert not bad.complete and bad.status=='drift'
def test_old_forgery_and_pooled_caps(core):
    c,p=plan(core);w=c[1];k,rows=keys(w,p);x=w.revise(retract=(rows[0].key,))
    v=invoke(core,c,p,x);assert v.complete
    for cap in range(v.work):
        r=invoke(core,c,p,x,cap=cap);assert not r.complete and r.work<=cap
    assert invoke(core,c,p,x,cap=v.work).complete
    bad=replace(p,nodes=p.nodes[:-1]);assert not invoke(core,c,bad,x).complete

def test_both_answers_and_stale_fit(core):
    c,p=plan(core);w=c[1];k,rs=keys(w,p)
    child=dict(p.nodes[0].answers)[rs[0].obj];k2=p.nodes[child].slot;rs2=w.lookup(S,*k2)
    x=w.revise(retract=(rs[1].key,rs2[1].key));v=invoke(core,c,p,x)
    assert v.complete and len(v.answered)==2 and not v.next_question and len(v.actual)==1 and v.actual==v.predicted
    h=PerspectiveHypothesis(c[2],choices=(Choice(*k,rs[0].obj),Choice(*k2,rs2[0].obj)))
    v=invoke(core,c,p,w,hypothesis=h);assert v.complete and len(v.answered)==2 and all(r[-1]=='explicit_current_hypothesis' for r in v.answered)
    fit=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) for l in c[4])
    c=prep(core,(w,c[3],fit));p=run(c,replace(QB,max_questions=2));v=invoke(core,c,p,x)
    assert not v.complete and not v.answered and 'stale' in v.reason

def test_conditioned_prior_requires_current_reassertion(core):
    from .repair_perspective import SourceRequirement,SlotRef,analyze_perspective
    from .benchmark_repair_questions import multiplexer
    c=prep(core,multiplexer(core,278123,'balanced'));b,w,p,q,laws,_=c
    h=PerspectiveHypothesis(p,sources=(SourceRequirement('gY',(SlotRef('a','g'),)),))
    a=analyze_perspective(b,w,p,q,laws,h,budget=FULL);c=b,w,p,q,laws,a
    plan=run(c,replace(QB,max_questions=2),hypothesis=h)
    assert plan.plan_complete and plan.nodes[0].slot==('a','p1')
    rs=w.lookup(S,'a','p1');x=w.revise(retract=tuple(r.key for r in rs if r.obj!=rs[0].obj))
    assert not invoke(core,c,plan,x).complete
    v=invoke(core,c,plan,x,hypothesis=h);assert v.complete and len(v.answered)==1
