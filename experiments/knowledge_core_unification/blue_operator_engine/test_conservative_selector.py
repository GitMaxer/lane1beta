import dataclasses,unittest
import numpy as np
from .selector import Plan
from .conservative_selector import BaselineBackedSelector,wilson
raises=unittest.TestCase().assertRaises

def test_no_feedback_or_inference_change():
    p=BaselineBackedSelector([Plan('a',1),Plan('b',2)],input_dim=2,context_dim=2)
    h=np.array([1.,0.]);before=h.tobytes();s=p.summary()
    q=p.choose(h,context=[1,0],baseline='a',explore=False)
    assert q.name=='a' and q.token is None and p.summary()==s and h.tobytes()==before
    with raises(ValueError):p.observe(q,success=1)

def test_budget_authority_and_chart_isolation():
    p=BaselineBackedSelector([Plan('a',1),Plan('b',2)],input_dim=1,context_dim=2)
    with raises(ValueError):p.choose([1],context=[1,0],baseline='b',budget=1)
    assert p.summary()['charts']==0
    q=p.choose([1],context=[1,0],baseline='a',budget=1);p.observe(q,success=1)
    q=p.choose([1],context=[1,0],baseline='a',budget=2);p.observe(q,success=1)
    q=p.choose([1],context=[1,0],baseline='b',budget=2);p.observe(q,success=1)
    assert p.summary()['charts']==3
    assert p.summary()['supports']==[[1,0],[1,0],[0,1]]

def test_receipt_checks_and_sparse_feedback():
    p=BaselineBackedSelector([Plan('a',1),Plan('b',1)],input_dim=1,context_dim=1,max_pending=1)
    q=p.choose([1],context=[1],baseline='a')
    with raises(RuntimeError):p.choose([1],context=[1],baseline='a')
    with raises(ValueError):p.observe(dataclasses.replace(q,name='b'),success=1)
    with raises(ValueError):p.observe(q,success=np.nan)
    p.abandon(q)
    with raises(ValueError):p.observe(q,success=1)
    assert p.summary()['unobserved']['a']==1 and p.summary()['observation_counts']['a']==0

def test_static_optimal_decline():
    p=BaselineBackedSelector([Plan('a',1),Plan('b',1),Plan('c',1)],input_dim=1,context_dim=2)
    for t in range(120):
        q=p.choose([1],context=[1,0],baseline='a');p.observe(q,success=float(q.name=='a'))
    assert p.choose([1],context=[1,0],baseline='a',explore=False).name=='a'
    assert 20<=sum(p.summary()['probe_counts'])<=40

def test_supported_switch_and_other_context_preserved():
    p=BaselineBackedSelector([Plan('a',1),Plan('b',1)],input_dim=1,context_dim=2)
    for t in range(120):
        c=[1,0] if t%2 else [0,1]
        q=p.choose([1],context=c,baseline='a');p.observe(q,success=float(q.name==('b' if c[0] else 'a')))
    assert p.choose([1],context=[1,0],baseline='a',explore=False).name=='b'
    assert p.choose([1],context=[0,1],baseline='a',explore=False).name=='a'
    old=p.summary()
    assert p.choose([1],context=[-1,0],baseline='a',explore=False).name=='a'
    assert p.summary()==old

def test_regime_shift_recovery():
    p=BaselineBackedSelector([Plan('a',1),Plan('b',1),Plan('c',1)],input_dim=1,context_dim=1)
    for t in range(160):
        q=p.choose([1],context=[1],baseline='a');p.observe(q,success=float(q.name=='a'))
    assert p.choose([1],context=[1],baseline='a',explore=False).name=='a'
    for t in range(240):
        q=p.choose([1],context=[1],baseline='a');p.observe(q,success=float(q.name=='c'))
    assert p.choose([1],context=[1],baseline='a',explore=False).name=='c'

def test_confidence_and_capacity():
    assert wilson(0,0)==(0.,1.)
    lo,hi=wilson(0,10); assert lo<1e-12 and hi<.2
    p=BaselineBackedSelector([Plan('a',1)],input_dim=1,context_dim=1,capacity=1)
    q=p.choose([1],context=[1],baseline='a');p.observe(q,success=1)
    q=p.choose([1],context=[-1],baseline='a');assert q.chart==-1;p.observe(q,success=0)
    assert p.summary()['charts']==1 and p.summary()['supports']==[[1]]

def test_evidence_backed_probe_cadence():
    plans=[Plan('a',1),Plan('b',1),Plan('c',1)]
    a=BaselineBackedSelector(plans,input_dim=1,context_dim=1)
    b=BaselineBackedSelector(plans,input_dim=1,context_dim=1,adaptive_probes=True)
    for p in (a,b):
        for t in range(160):
            q=p.choose([1],context=[1],baseline='a');p.observe(q,success=float(q.name=='a'))
        assert p.choose([1],context=[1],baseline='a',explore=False).name=='a'
    assert sum(b.summary()['probe_counts'])<sum(a.summary()['probe_counts'])
    for p in (a,b):
        for t in range(240):
            q=p.choose([1],context=[1],baseline='a');p.observe(q,success=float(q.name=='c'))
        assert p.choose([1],context=[1],baseline='a',explore=False).name=='c'

if __name__=="__main__":
    suite=unittest.TestSuite(unittest.FunctionTestCase(value) for name,value in sorted(globals().copy().items()) if name.startswith("test_") and callable(value))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
