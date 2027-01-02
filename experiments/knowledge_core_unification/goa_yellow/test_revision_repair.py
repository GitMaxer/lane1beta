import os
from pathlib import Path
from dataclasses import replace
import pytest
from .benchmark_proofs_hkb import load_core,OWNER
from .benchmark_recursive_reasoning import fixture,oracle,FULL,S
from .benchmark_recursive_revision import cases
from .benchmark_revision_repair import seq,oracle_scope,sem
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .left_regular import certified_left_regular_read,verify_left_regular
from .regular_recursive import certified_regular_read,verify_regular
from .recursive_revision import revised_recursive_read

@pytest.fixture(scope='module')
def core():
    p=os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not p or not Path(p).is_file():pytest.skip('external pinned actual HKB required')
    return load_core(p)

def prep(core,ori,w,q,laws,scope=S):
    b=bind_hkb_read(core.read);p,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=scope);fn=certified_left_regular_read if ori=='left' else certified_regular_read;kw={'global_suffix':True} if ori=='left' else {}
    r=fn(b,w,p,q,laws,total_work_units=FULL.max_work_units,budget=FULL,**kw);return b,p,r

@pytest.mark.parametrize('orientation',['left','right'])
def test_current_grounding_delete_alternate_add_conflict(core,orientation):
    for name,w,w2,q,laws in cases(core,orientation):
        b,p,old=prep(core,orientation,w,q,laws);p2,_=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S);expected=oracle(w2,q,laws)
        assert old.complete
        for mode in ('scope_gate','rebind_then_cold','repair'):
            r=revised_recursive_read(b,w2,p2,q,laws,old.result,orientation=orientation,total_work_units=FULL.max_work_units,budget=FULL,mode=mode)
            if expected[0]=='refused':assert r.status=='refused' and r.result is None and not r.complete
            else:assert r.complete and sem(r.result)==expected
            if name=='delete_last_grounding':assert r.status=='unknown' and not r.result.values
            if name=='delete_one_independent_grounding':assert sem(r.result)==sem(old.result)
            if name=='add_conflicting_guard' and mode=='rebind_then_cold':assert r.attempted_rebind and not r.accepted_rebind and r.read_work==0
            if name=='add_competing_head' and mode=='rebind_then_cold':assert r.attempted_rebind and not r.accepted_rebind and len(r.result.values)>len(old.result.values)

@pytest.mark.parametrize('orientation',['left','right'])
def test_scope_unchanged_rebind_and_actual_current_verifier(core,orientation):
    q,steps=seq(core,orientation,32,'cycle',123);_,w,scope,laws=steps[0];b,p,old=prep(core,orientation,w,q,laws,scope)
    _,w2,scope2,laws2=steps[1];p2,_=caller_catalog_pin(b,w2,laws2,owner=OWNER,context=scope2);assert p.scope_version==p2.scope_version and p.generation!=p2.generation
    r=revised_recursive_read(b,w2,p2,q,laws2,old.result,orientation=orientation,total_work_units=FULL.max_work_units,budget=FULL,mode='scope_gate')
    assert r.complete and r.accepted_rebind and r.read_work==0 and sem(r.result)==oracle_scope(w2,q,laws2,scope2)
    vf=verify_left_regular if orientation=='left' else verify_regular;assert vf(b,w2,laws2,r.result,pin=p2,query=q,budget=FULL).ok
    _,w3,scope3,laws3=steps[-1];p3,_=caller_catalog_pin(b,w3,laws3,owner=OWNER,context=scope3)
    for mode in ('scope_gate','rebind_then_cold','repair'):
        x=revised_recursive_read(b,w3,p3,q,laws3,r.result,orientation=orientation,total_work_units=FULL.max_work_units,budget=FULL,mode=mode)
        assert x.complete and not x.attempted_rebind and x.hint_accepted==0 and sem(x.result)==oracle_scope(w3,q,laws3,scope3)

def test_stale_fit_no_fallback(core):
    w,q,laws=fixture(core,6,[(0,1),(1,2)],direction='right');laws=tuple(replace(l,fit_versions=((S,w.scope_versions[S]),)) if l.key=='seed' else l for l in laws);b,p,old=prep(core,'right',w,q,laws)
    w2=w.revise(add=(core.Fact('new',S,'x4','edge','x5','ext'),));p2,_=caller_catalog_pin(b,w2,laws,owner=OWNER,context=S)
    r=revised_recursive_read(b,w2,p2,q,laws,old.result,orientation='right',total_work_units=FULL.max_work_units,budget=FULL,mode='rebind_then_cold')
    assert r.status=='refused' and r.reason=='stale_law' and r.result is None and r.read_work==0

def test_budget_exact_and_old_hint_not_authority(core):
    q,steps=seq(core,'left',8,'cycle',123);_,w,s,laws=steps[0];b,p,old=prep(core,'left',w,q,laws,s);_,w2,s2,laws2=steps[1];p2,_=caller_catalog_pin(b,w2,laws2,owner=OWNER,context=s2)
    for mode in ('scope_gate','repair'):
        r=revised_recursive_read(b,w2,p2,q,laws2,old.result,orientation='left',total_work_units=FULL.max_work_units,budget=FULL,mode=mode);assert r.complete
        for cap in range(r.work):
            x=revised_recursive_read(b,w2,p2,q,laws2,old.result,orientation='left',total_work_units=cap,budget=FULL,mode=mode);assert x.work<=cap and (not x.complete or sem(x.result)==sem(r.result))
            if not x.complete:assert x.result is None
    # Old certificate can be malformed; warm repair uses only validated
    # structural paths and current grounded seeds, never old truth.
    l=next(x for x in old.result.tree if x.parent is not None);bad=replace(l,state=replace(l.state,object='x7'));fake=replace(old.result,tree=tuple(bad if x==l else x for x in old.result.tree))
    r=revised_recursive_read(b,w2,p2,q,laws2,fake,orientation='left',total_work_units=FULL.max_work_units,budget=FULL,mode='repair');assert r.complete and sem(r.result)==oracle(w2,q,laws2)
    malformed=replace(old.result,tree=tuple(replace(x,parent=['bad']) if x==l else x for x in old.result.tree));r=revised_recursive_read(b,w2,p2,q,laws2,malformed,orientation='left',total_work_units=FULL.max_work_units,budget=FULL,mode='repair');assert r.complete and sem(r.result)==oracle(w2,q,laws2)
