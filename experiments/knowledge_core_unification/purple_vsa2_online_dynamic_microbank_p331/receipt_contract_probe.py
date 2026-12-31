"""Small actual physical owner; isolated experimental hook, never runtime activation."""
import torch,pytest
import ziwago.cortex.spiking_language as sl
from test_nightlab_10_language_credit import owner,present,digest

def test_local_version_or_feature_change_rejects_before_native_weight_write(monkeypatch):
    c,l=owner(population=True)
    state={'version':0,'physical':'first'}
    monkeypatch.setattr(sl,'_EXPERIMENTAL_RECEIVER_HOOK',lambda loop,out,features,scores:scores+torch.linspace(-.25,.25,len(scores),dtype=scores.dtype,device=scores.device))
    monkeypatch.setattr(sl,'_EXPERIMENTAL_RECEIVER_STAMP',lambda loop:(state['version'],state['physical']))
    out=present(c);scores=l.predict(out,l.token_ids);r=sl._PREDICTIONS[l];before=digest(c)
    assert l.last_spike_nonzero
    for field,value in [('version',1),('physical','other')]:
        old=state[field];state[field]=value
        with pytest.raises(ValueError,match='Changed weights'):
            l.learn(out,1,l.token_ids)
        assert digest(c)==before and sl._PREDICTIONS[l] is r
        state[field]=old
    assert l.learn(out,1,l.token_ids)['updated'] and l not in sl._PREDICTIONS

@pytest.mark.parametrize('bad',['nan','shape','dtype'])
def test_bad_local_projection_has_no_new_receipt(monkeypatch,bad):
    c,l=owner(population=True)
    def invalid(loop,out,features,scores):
        if bad=='nan':return scores*float('nan')
        if bad=='shape':return scores[:-1]
        return scores.double()
    monkeypatch.setattr(sl,'_EXPERIMENTAL_RECEIVER_HOOK',invalid)
    out=present(c)
    w=l.w_projector.clone()
    with pytest.raises(ValueError,match='Invalid experimental receiver local projection'):
        l.predict(out,l.token_ids)
    assert l not in sl._PREDICTIONS and torch.equal(l.w_projector,w)
    # This is not a transaction rollback test: feature extraction may already
    # have changed transient physiological state.

def test_read_only_local_hook_does_not_issue_credit(monkeypatch):
    c,l=owner(population=True)
    monkeypatch.setattr(sl,'_EXPERIMENTAL_RECEIVER_HOOK',lambda loop,out,features,scores:scores+.125)
    monkeypatch.setattr(sl,'_EXPERIMENTAL_RECEIVER_STAMP',lambda loop:(0,'fixed'))
    out=present(c)
    with sl.without_prediction_credit(l):s=l.predict(out,l.token_ids)
    assert torch.isfinite(s).all() and l not in sl._PREDICTIONS
