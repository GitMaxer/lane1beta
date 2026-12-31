"""Actual tiny native owning loops, staged local PA commit/abort."""
import pytest,torch
import ziwago.cortex.spiking_language as sl
from test_nightlab_10_language_credit import owner,present,digest as native_digest
from experiments.knowledge_core_unification.purple_vsa2_transactional_sparse_pa_p353.bank import Bank,digest

class Harness:
    def __init__(self,mode):
        self.core,self.loop=owner(population=True)
        self.bank=Bank(digest(["actual owner",native_digest(self.core)]))
        self.base=self.bank.snapshot()
        self.staged=None;self.calls=[];self.mode=mode
    def predict(self,o,out,features,scores):
        assert o is self.loop
        return scores
    def stamp(self,o):
        assert o is self.loop
        return self.bank.snapshot().sha
    def update(self,o,weights,features,error,gain,**kw):
        assert o is self.loop and weights is self.loop.w_projector
        target=int(error.argmax());rival=(target+1)%error.numel()
        c=self.bank.issue(owner=self.bank.owner,expected=self.bank.snapshot().sha,source=digest("actual native fixture source"),
                          phase=0,target=target,rival=rival,feature=[.5]*4+[0]*4,score_margin=0.,native_gain=float(gain))
        p=self.bank.prepare(c,expected=self.bank.snapshot().sha);self.staged=(c,p)
        assert self.bank.snapshot()==self.base
        self.calls.append("prepare")
        if self.mode=="raise":raise RuntimeError("injected failure after local staging")
        if self.mode=="nan":return float("nan"),0.
        return 1.,1.
    def settle(self,o,success):
        assert o is self.loop and sl._LOCAL_UPDATE_CREDIT.get()[0] is o
        self.calls.append(("settle",success));assert self.bank.snapshot()==self.base
        if self.staged is not None:
            c,p=self.staged
            if success:self.bank.commit(p,expected=self.base.sha)
            else:self.bank.abort(c)
            self.staged=None
    def bind(self):
        return sl.bind_experimental_local_readout(self.loop,self.predict,self.stamp,self.update,self.settle)
    def train(self):
        out=present(self.core);before=self.loop.w_projector.clone();self.loop.predict(out,self.loop.token_ids)
        try:return self.loop.learn(out,1,self.loop.token_ids),before,out
        finally:assert sl._LOCAL_UPDATE_CREDIT.get() is None

def test_success_publication_after_native_credit():
    h=Harness("success");binding=h.bind()
    try:
        r,w,out=h.train();assert r["updated"]
        assert h.calls==["prepare",("settle",True)] and h.bank.snapshot().generation==1
        assert h.bank.snapshot().cols and torch.equal(w,h.loop.w_projector)
        with pytest.raises((RuntimeError,ValueError)):h.loop.learn(out,1,h.loop.token_ids)
        assert h.bank.snapshot().generation==1
    finally:sl.unbind_experimental_local_readout(h.loop,binding)

@pytest.mark.parametrize("mode,match",[("raise","injected failure"),("nan","Invalid local update diagnostics")])
def test_abort_after_staging_native_failure(mode,match):
    h=Harness(mode);binding=h.bind()
    try:
        with pytest.raises((RuntimeError,ValueError),match=match):h.train()
        assert h.calls==["prepare",("settle",False)] and h.bank.snapshot()==h.base and h.staged is None
        # The consumed native receipt is not reset; whole physiology is not
        # promised rollback. Local bank alone stays unchanged.
        assert h.loop not in sl._PREDICTIONS
    finally:sl.unbind_experimental_local_readout(h.loop,binding)

def test_invalid_settler_rejected():
    h=Harness("success")
    with pytest.raises(TypeError):sl.bind_experimental_local_readout(h.loop,h.predict,h.stamp,None,h.settle)
    with pytest.raises(TypeError):sl.bind_experimental_local_readout(h.loop,h.predict,h.stamp,h.update,1)
    assert h.loop not in sl._LOCAL_READOUTS

def test_other_owner_native_credit_unaffected():
    h=Harness("success");binding=h.bind()
    try:
        c,l=owner(population=True);o=present(c);w=l.w_projector.clone();l.predict(o,l.token_ids);r=l.learn(o,1,l.token_ids)
        assert r["updated"] and not torch.equal(w,l.w_projector) and not h.calls and h.bank.snapshot()==h.base
    finally:sl.unbind_experimental_local_readout(h.loop,binding)
