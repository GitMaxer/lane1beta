"""Owner-specific actual native receipt contract on tiny real CPU fixture."""
import torch,pytest
import ziwago.cortex.spiking_language as sl
from test_nightlab_10_language_credit import owner,present,digest

def test_two_actual_owners_never_share_readout_or_credit():
    c1,l1=owner(population=True);c2,l2=owner(population=True)
    calls=[];versions={'A':0,'B':0}
    def add(owner,out,features,scores):
        calls.append(owner);return scores+.125
    b1=sl.bind_experimental_local_readout(l1,add,lambda x:('A',versions['A']))
    b2=sl.bind_experimental_local_readout(l2,lambda o,e,x,s:s-.25,lambda x:('B',versions['B']))
    try:
        o1=present(c1);s1=l1.predict(o1,l1.token_ids);o2=present(c2);s2=l2.predict(o2,l2.token_ids)
        assert calls==[l1] and torch.isfinite(s1).all() and torch.isfinite(s2).all()
        r1=sl._PREDICTIONS[l1];r2=sl._PREDICTIONS[l2];d1=digest(c1);d2=digest(c2)
        versions['A']=1
        with pytest.raises(ValueError,match='Changed weights'):l1.learn(o1,1,l1.token_ids)
        assert digest(c1)==d1 and sl._PREDICTIONS[l1] is r1
        # A stale A receipt does not perturb independently owned B.
        assert digest(c2)==d2 and sl._PREDICTIONS[l2] is r2 and l2.learn(o2,1,l2.token_ids)['updated']
        with pytest.raises(ValueError,match='Stale or foreign'):sl.unbind_experimental_local_readout(l2,b1)
        with pytest.raises(RuntimeError,match='outstanding SLL prediction credit'):sl.unbind_experimental_local_readout(l1,b1)
        versions['A']=0
        assert l1.learn(o1,1,l1.token_ids)['updated']
    finally:
        sl.unbind_experimental_local_readout(l1,b1);sl.unbind_experimental_local_readout(l2,b2)
    assert l1 not in sl._LOCAL_READOUTS and l2 not in sl._LOCAL_READOUTS

def test_binding_during_native_credit_and_duplicate_binding_rejected():
    c,l=owner(population=True);out=present(c);l.predict(out,l.token_ids);d=digest(c);r=sl._PREDICTIONS[l]
    callback=lambda o,e,x,s:s
    with pytest.raises(RuntimeError,match='outstanding SLL prediction credit'):sl.bind_experimental_local_readout(l,callback,lambda o:0)
    assert digest(c)==d and sl._PREDICTIONS[l] is r
    assert l.learn(out,1,l.token_ids)['updated']
    b=sl.bind_experimental_local_readout(l,callback,lambda o:0)
    with pytest.raises(RuntimeError,match='already bound'):sl.bind_experimental_local_readout(l,callback,lambda o:0)
    sl.unbind_experimental_local_readout(l,b)
    for wrong in (b,None):
        with pytest.raises(ValueError,match='Stale or foreign'):sl.unbind_experimental_local_readout(l,wrong)

@pytest.mark.parametrize('bad',['nan','shape','dtype'])
def test_bad_owner_callback_cannot_issue_credit(bad):
    c,l=owner(population=True)
    def invalid(o,e,x,s):
        if bad=='nan':return s*float('nan')
        if bad=='shape':return s[:-1]
        return s.double()
    b=sl.bind_experimental_local_readout(l,invalid,lambda o:0)
    try:
        out=present(c);w=l.w_projector.clone()
        with pytest.raises(ValueError,match='Invalid experimental receiver local projection'):l.predict(out,l.token_ids)
        assert l not in sl._PREDICTIONS and torch.equal(l.w_projector,w)
    finally:sl.unbind_experimental_local_readout(l,b)

def test_read_only_and_unbound_owner_have_no_cross_effect():
    c1,l1=owner(population=True);c2,l2=owner(population=True);calls=[]
    def hook(o,e,x,s):
        calls.append(o);return s+.125
    b=sl.bind_experimental_local_readout(l1,hook,lambda o:0)
    try:
        out1=present(c1);out2=present(c2)
        with sl.without_prediction_credit(l1):s1=l1.predict(out1,l1.token_ids)
        with sl.without_prediction_credit(l2):s2=l2.predict(out2,l2.token_ids)
        assert calls==[l1] and l1 not in sl._PREDICTIONS and l2 not in sl._PREDICTIONS
        assert torch.allclose(s1,s2+.125,atol=1e-6,rtol=0)
    finally:sl.unbind_experimental_local_readout(l1,b)
