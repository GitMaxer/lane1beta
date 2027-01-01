import dataclasses, math
import numpy as np
from unittest import TestCase
raises=TestCase().assertRaises
from .selector import Plan, OperatorSelector, LocalOperatorSelector

def test_delayed_feedback_and_readonly():
    p=OperatorSelector([Plan('a',1),Plan('b',2)],input_dim=4)
    h=np.array([1.,0.,0.,1.]); before=h.tobytes()
    z=p.choose(h,atp=.8,ado=.2,history=.4,budget=1)
    assert z.name=='a' and z.eligible==('a',)
    expected=z.expected_success; assert expected==.5
    with raises(ValueError):p.observe(z,success=1.1)
    p.observe(z,success=1.,realized_cost=.9)
    with raises(ValueError):p.observe(z,success=1)
    n=p.summary()
    q=p.choose(h,atp=.8,ado=.2,history=.4,budget=1,explore=False)
    assert q.expected_success>expected and q.uncertainty<z.uncertainty
    assert q.token is None and p.summary()==n and h.tobytes()==before
    with raises(ValueError):p.observe(q,success=1.)

def test_foreign_and_forged_receipt():
    plans=[Plan('a',1),Plan('b',1)]
    a=OperatorSelector(plans,input_dim=4);b=OperatorSelector(plans,input_dim=4)
    x=np.arange(4)
    c=a.choose(x);d=b.choose(x)
    assert c.token==d.token
    with raises(ValueError):a.observe(d,success=1.)
    wrong='b' if c.name=='a' else 'a'
    with raises(ValueError):a.observe(dataclasses.replace(c,name=wrong),success=.6)
    a.abandon(c)
    assert a.summary()['pending']==0
    with raises(ValueError):a.observe(c,success=1.)

def test_batch_inverse_reference():
    p=OperatorSelector([Plan('a',1)],input_dim=8,context_dim=2,regularization=.7,sketch_dim=4)
    rng=np.random.default_rng(42);xx=[];yy=[]
    for i in range(100):
        h=rng.normal(size=8); c=rng.normal(size=2)
        kw=dict(context=c,atp=float(rng.random()),ado=float(rng.random()),history=float(rng.random()))
        x=p.features(h,**kw);q=p.choose(h,**kw)
        y=float(rng.random());p.observe(q,success=y)
        xx.append(x);yy.append(y-.5)
    X=np.stack(xx);W=np.linalg.solve(X.T@X+.7*np.eye(p.dimension),X.T@yy)
    np.testing.assert_allclose(p._mean_weights[0],W,atol=2e-14)
    np.testing.assert_allclose(p._inverse[0],np.linalg.inv(X.T@X+.7*np.eye(p.dimension)),atol=2e-14)

def test_budget_sham_and_fixed():
    p=OperatorSelector([Plan('cheap',1),Plan('mid',2),Plan('dear',3)],input_dim=1)
    for mode in ('fixed','adaptive','sham'):
        for budget in (1,2,3):
            c=p.choose([1],budget=budget,mode=mode,explore=False)
            assert c.cost<=budget and len(c.eligible)==budget
    assert p.choose([1],budget=3,mode='fixed',fixed='dear',explore=False).name=='dear'
    assert p.choose([1],budget=1,mode='fixed',fixed='dear',explore=False).name=='cheap'
    for b in (-1,0,math.nan):
        with raises(ValueError):p.choose([1],budget=b)
    assert p.summary()['pending']==0

def test_context_chemistry_and_history_are_causal_features():
    p=OperatorSelector([Plan('x',1),Plan('y',1)],input_dim=2,context_dim=1)
    a=np.array([1.,0.]); kw=dict(context=[0],atp=1.,ado=0.,history=0.)
    baseline=p.features(a,**kw)
    for name,val in [('context',[1]),('atp',.8),('ado',.7),('history',.1)]:
        other=p.features(a,**{**kw,name:val})
        assert not np.array_equal(other,baseline)
    for kw in ({'atp':-1},{'ado':-1},{'history':1.2},{'context':[2,4]}, {'atp':np.nan}):
        with raises(ValueError):p.features(a,**{'context':[0],**kw})

def test_separated_feedback_learns_both_contexts():
    p=OperatorSelector([Plan('left',1),Plan('right',1)],input_dim=1,context_dim=1,seed=10)
    for n in range(160):
        c=(-1.)**n
        q=p.choose([1],context=[c]);p.observe(q,success=float(q.name==('left' if c>0 else 'right')))
    assert p.choose([1],context=[1],explore=False).name=='left'
    assert p.choose([1],context=[-1],explore=False).name=='right'

def test_nonfinite_and_queue():
    p=OperatorSelector([Plan('a',1)],input_dim=1,max_pending=1)
    with raises(ValueError):p.choose([np.inf])
    q=p.choose([1])
    with raises(RuntimeError):p.choose([0])
    p.abandon(q)
    assert p.choose([1],explore=False).token is None

def test_diagonal_uncertainty_and_learning():
    p=OperatorSelector([Plan('a',1),Plan('b',1)],input_dim=4,context_dim=1,covariance='diagonal')
    prior=p.choose([1,0,0,0],context=[1],explore=False).uncertainty
    for i in range(200):
        c=(-1.)**i;q=p.choose([1,0,0,0],context=[c])
        p.observe(q,success=float(q.name==('a' if c>0 else 'b')))
    a=p.choose([1,0,0,0],context=[1],explore=False)
    b=p.choose([1,0,0,0],context=[-1],explore=False)
    assert a.name=='a' and b.name=='b'
    assert a.uncertainty<prior and b.uncertainty<prior
    assert p._inverse.ndim==2
    assert p.summary()['covariance']=='diagonal'

def test_local_chart_isolation_and_unknown():
    p=LocalOperatorSelector([Plan('a',1),Plan('b',1)],input_dim=2,context_dim=2,capacity=2)
    for i in range(120):
        c=np.array([1.,0.])*(-1.)**i
        q=p.choose([1,1],context=c)
        p.observe(q,success=float(q.name==('a' if c[0]>0 else 'b')))
    assert p.choose([1,1],context=[1,0],explore=False).name=='a'
    assert p.choose([1,1],context=[-1,0],explore=False).name=='b'
    old=p.summary()
    q=p.choose([1,1],context=[0,1],explore=False)
    assert p.summary()==old
    for _ in range(10):
        q=p.choose([1,1],context=[0,1]);p.observe(q,success=1.)
    assert p.summary()['charts']==2
    assert old['chart_counts']==p.summary()['chart_counts']

def test_local_invalid_and_pending():
    p=LocalOperatorSelector([Plan('a',1),Plan('b',2)],input_dim=1,context_dim=1)
    old=p.summary()
    for kw in ({'budget':0},{'atp':-1},{'mode':'bad'},{'fixed':'missing','mode':'fixed'}):
        with raises(ValueError):p.choose([1],context=[1],**kw)
    assert p.summary()==old
    z=p.choose([1],context=[1],budget=1)
    assert z.name=='a'
    with raises(ValueError):p.observe(z,success=-1)
    p.observe(z,success=1)
    with raises(ValueError):p.observe(z,success=1)

if __name__=="__main__":
    import unittest
    suite=unittest.TestSuite(unittest.FunctionTestCase(value) for name,value in sorted(globals().copy().items()) if name.startswith("test_") and callable(value))
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():raise SystemExit(1)
