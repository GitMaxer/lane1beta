"""Public opt-in current recursive prefix dispatcher; actual pinned HKB only."""
from dataclasses import replace
import os
import pytest
from .benchmark_pipeline import load_actual
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .cognitive_menu import RecursiveIntent,ResourceHint,dispatch
from .proofs import Query
from .regular_recursive import verify_regular,expand_regular_witness
from .regular_prefix_verify import verify_prefix_regular
from .benchmark_recursive_reasoning import FULL

OP='regular_right_shared_prefix'
OWNER='explicit-owner'
S='specific-requested-scope'
OTHER='other-scope'

@pytest.fixture(scope='module')
def hc():
    path=os.environ.get('GOA_HKB_CORE_PATH') or os.environ.get('GOA_HKB_ULTIMATE_CORE')
    if not path:pytest.skip('requires pinned actual HKB')
    h=load_actual(path);return h,bind_hkb_read(h.read)

def make(h,*,ground=True,conflict=False):
    entities={'a':'A','a2':'A','b':'B','b2':'B','z':'V','y':'V','other':'V','yes':'Flag','no':'Flag'}
    roles=tuple(h.Role(p,d,t,False) for p,d,t in (
        ('ab','A','B'),('bb','B','B'),('ba','B','A'),('aa','A','A'),
        ('h0','A','V'),('h1','A','V'),('j0','B','V'),('j1','B','V'),('tA','A','V'),('tB','B','V')))+(
        h.Role('gA','A','Flag',True),h.Role('gB','B','Flag',True))
    facts=[('ab','a','ab','b','src-a'),('bb','b','bb','b2','src-b'),
        ('bb2','b','bb','b2','src-b-independent'),('ba','b2','ba','a2','src-c'),('aa','a2','aa','a','src-d'),
        ('ga','a','gA','yes','guard-a'),('gb','b2','gB','yes','guard-b')]
    if ground:facts.extend([('terminal','b2','tB','y','term-source'),('direct','a','h0','z','root-source')])
    if conflict:facts.append(('bad-guard','a','gA','no','contradiction'))
    rows=tuple(h.Fact(fid,S,u,p,v,src) for fid,u,p,v,src in facts)
    rows+=(h.Fact('other-head',OTHER,'a','h0','other','other-src'),
           h.Fact('other-guard',OTHER,'a','gA','no','other-guard-source'))
    laws=(h.Law('left0',('ab','bb','j0'),'h0',guard=('gA','yes')),
          h.Law('left1',('ab','bb','j1'),'h0'),
          h.Law('left2',('ab','bb','j1'),'h1'),
          h.Law('right0',('ba','aa','h1'),'j0',guard=('gB','yes')),
          h.Law('right1',('ba','aa','h0'),'j1'),
          h.Law('seed0',('tB',),'j0'),h.Law('seed1',('tB',),'j1'))
    return h.Map(entities,roles,rows),Query('a','h0'),laws

def call(b,w,q,laws,cap=100000,pin=None,op=OP,resources=None):
    if pin is None:pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    return dispatch(w,RecursiveIntent(pin,laws,q,op),budget=cap,resources=resources,hkb_binding=b)

def test_explicit_context_status_order_current_witness(hc):
    h,b=hc;w,q,laws=make(h);pin,fee=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    opt=call(b,w,q,laws,pin=pin);cold=call(b,w,q,laws,pin=pin,op='regular_right')
    assert RecursiveIntent(pin,laws,q).operator=='delta'
    assert opt.status==cold.status=='conditional_derived'
    assert opt.owner==OWNER and opt.context==S and opt.generation==w.version
    assert opt.result.complete and cold.result.complete
    assert opt.charged==opt.result.work==opt.relation_work and opt.charged>0
    assert not opt.execution_permitted and not opt.result.execution_permitted and not opt.result.write_permitted
    r=opt.result.result;cr=cold.result.result
    assert r.pin==cr.pin==pin and r.productions==cr.productions and r.missing_guards==cr.missing_guards
    assert [(v.object,v.status) for v in r.values]==[(v.object,v.status) for v in cr.values]==[('y','conditional_law'),('z','observed')]
    assert verify_regular(b,w,laws,r,pin=pin,query=q,budget=FULL).ok
    assert verify_prefix_regular(b,w,laws,r,pin=pin,query=q,budget=FULL,query_wide=True,min_shared_prefix=2).ok
    for v in r.values:
        steps=expand_regular_witness(r,v.object)
        assert steps[-1].subject==q.subject and steps[-1].predicate==q.predicate and steps[-1].object==v.object
        for n in steps:
            if n.kind=='observed':
                actual=tuple(x for x in w.lookup(S,n.subject,n.predicate) if x.obj==n.object)
                assert [(x.key,x.source) for x in actual]==[(x.id,x.source) for x in n.receipts]
                assert all(x.version==w.version and x.scope_version==w.scope_versions[S] for x in n.receipts)
                assert all(x.id!='other-head' for x in n.receipts)
            else:
                law=next(l for l in laws if l.key==n.law)
                assert [steps[x].predicate for x in n.children]==list(law.path)
                if law.guard:assert n.guard is not None and (steps[n.guard].predicate,steps[n.guard].object)==law.guard
    # Another *explicitly requested* scope has its own different result, not merge.
    other_pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=OTHER)
    other=call(b,w,q,laws,pin=other_pin)
    assert other.status=='fact' and [v.object for v in other.result.result.values]==['other']
    # Mindpin fee belongs to the caller, independent issue/current proof
    # admission is internally metered and cap checked below.
    assert fee>0

def test_pin_scope_catalog_owner_and_binding_refusal(hc):
    h,b=hc;w,q,laws=make(h);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    wrong_context=replace(pin,context=OTHER)
    wrong_catalog=replace(pin,catalog_digest='0'*64)
    wrong_source=replace(pin,source_sha256='0'*64)
    for p,ls in ((wrong_context,laws),(wrong_catalog,laws),(wrong_source,laws),
                 (pin,laws[:-1]),(pin,laws+(laws[0],)),(pin,laws[:-1]+(object(),))):
        x=call(b,w,q,ls,pin=p)
        assert x.status in ('refused','ineligible','hypothesis') and (x.result is None or x.result.result is None)
    stale=w.revise(retract=('ab',))
    assert call(b,stale,q,laws,pin=pin).status=='refused'
    fitlaw=replace(laws[0],fit_versions=((S,'0'*64),))
    assert call(b,w,q,(fitlaw,)+laws[1:]).status=='refused'
    assert dispatch(w,RecursiveIntent(pin,laws,q,OP),budget=100000).status=='refused'
    # Actual public dispatcher binds external resource hint to explicit owner
    # and generation. HKB Map itself does not authenticate physical owner.
    for hint,p in ((ResourceHint('foreign-owner',w.version,255,0),pin),
                   (ResourceHint(OWNER,w.version,255,0),replace(pin,owner='foreign-owner'))):
        x=call(b,w,q,laws,pin=p,resources=hint)
        assert x.status=='refused' and x.reason=='invalid_resource_hint' and x.charged==0

def test_unknown_conflict_ineligible_and_cap(hc):
    h,b=hc;w,q,laws=make(h,ground=False)
    r=call(b,w,q,laws);assert r.status=='unknown' and r.result.complete and r.result.result.values==()
    bad,q,ls=make(h,ground=True,conflict=True)
    conflict=call(b,bad,q,ls);assert conflict.status=='refused' and conflict.result.result is None
    # A left-linear intensional body is not silently delegated to another
    # operator (this explicit right-linear optimization is not a router).
    from .benchmark_recursive_reasoning import fixture
    left,lq,ll=fixture(h,6,[(0,1),(1,2)],direction='left')
    p,_=caller_catalog_pin(b,left,ll,owner=OWNER,context='scope')
    x=call(b,left,lq,ll,pin=p);assert x.status=='ineligible' and x.result.result is None
    w,q,laws=make(h);pin,_=caller_catalog_pin(b,w,laws,owner=OWNER,context=S)
    full=call(b,w,q,laws,pin=pin);assert full.result.complete
    exact=call(b,w,q,laws,pin=pin,cap=full.charged);assert exact.result.complete and exact.charged==full.charged
    for cap in (0,1,16,full.charged//2,full.charged-1):
        x=call(b,w,q,laws,pin=pin,cap=cap)
        assert x.charged<=cap and not x.result.complete and x.result.result is None and not x.execution_permitted
    depleted=call(b,w,q,laws,pin=pin,resources=ResourceHint(OWNER,w.version,0,255))
    assert depleted.effective_budget==0 and depleted.charged==0 and not depleted.result.complete
