"""Owner-bound update after consumed native receipt, actual tiny CPU owners."""
import torch,pytest
import ziwago.cortex.spiking_language as sl
from test_nightlab_10_language_credit import owner,present,digest

def test_local_update_only_after_own_native_credit_not_other_owner():
    ca,a=owner(population=True);cb,b=owner(population=True)
    A=torch.zeros_like(a.w_projector[0]);calls=[];version={'v':0}
    def update(loop,W,x,e,gain,**kw):
        assert loop is a and W is a.w_projector
        calls.append((loop,float(gain)));delta=e.to(A)*float(gain);A.add_(delta)
        n=float(delta.norm());return n,n
    k=sl.bind_experimental_local_readout(a,lambda o,e,x,s:s,lambda o:version['v'],update)
    try:
        # Owner-local update cannot be invoked through an unscored population lesson.
        first=present(ca);d=digest(ca);w=a.w_projector.clone()
        with pytest.raises(RuntimeError,match='matching native prediction credit'):a.learn(first,1,a.token_ids)
        assert digest(ca)==d and not calls and torch.equal(w,a.w_projector)
        with pytest.raises(RuntimeError,match='consumed native credit'):
            sl._apply_owner_readout_update(a,a.w_projector,torch.zeros_like(w[:,0]),torch.zeros_like(A),.1)
        assert not calls and not torch.count_nonzero(A)
        # Another owner's real credit still uses its native W.
        ob=present(cb);wb=b.w_projector.clone();b.predict(ob,b.token_ids)
        assert b.learn(ob,1,b.token_ids)['updated'] and not torch.equal(wb,b.w_projector) and not calls
        # A's real scored native receipt consumes one local update; global W exact.
        oa=present(ca);a.predict(oa,a.token_ids);r=sl._PREDICTIONS[a];d=digest(ca)
        version['v']=1
        with pytest.raises(ValueError,match='Changed weights'):a.learn(oa,1,a.token_ids)
        assert digest(ca)==d and sl._PREDICTIONS[a] is r and not calls
        version['v']=0
        assert a.learn(oa,1,a.token_ids)['updated'] and len(calls)==1 and torch.count_nonzero(A) and torch.equal(w,a.w_projector)
        assert sl._LOCAL_UPDATE_CREDIT.get() is None
        with pytest.raises((RuntimeError,ValueError)):a.learn(oa,1,a.token_ids)
        assert len(calls)==1
    finally:sl.unbind_experimental_local_readout(a,k)

def test_invalid_optional_update_binding_refuses_before_mutation():
    c,l=owner(population=True)
    with pytest.raises(TypeError,match='update must be callable'):
        sl.bind_experimental_local_readout(l,lambda o,e,x,s:s,lambda o:0,update=1)
    assert l not in sl._LOCAL_READOUTS
