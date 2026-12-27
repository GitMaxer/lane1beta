"""Signed batch means do not establish quiet physical eligibility."""
import json
import random

import numpy as np
import pytest
import torch

from ziwago.core.synapse import GenesisSynapse, USSynapseCfg
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree


def owner(external=False):
    s=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=7)
    s.externally_clocked=external
    return s


def digest(s):
    return data_sha256(export_runtime_tree(s))


@pytest.mark.parametrize('external',[False,True])
@pytest.mark.parametrize('gated',[False,True])
def test_matched_signed_batch_retains_actual_contact_eligibility(external,gated):
    s=owner(external)
    x=torch.tensor([[1.,-.5,.2],[-1.,.5,-.2]])
    err=torch.tensor([[1.,-.5],[-1.,.5]])
    post=torch.ones(2,2)
    assert x.mean(0).count_nonzero()==err.mean(0).count_nonzero()==0
    trace=.6*x
    credit_err=err
    gate=None
    if gated:
        s.enable_block_sparse=True
        _,gate=s.drive_pdsr(x,apical_subspace_hint=torch.tensor([[0.,0.],[-1.,-1.]]),
                          return_transmission_gate=True)
        assert gate[1].tolist()==[[True,True],[False,False]]
        trace=trace*gate[0];credit_err=err*gate[1]
    expected=(credit_err.T@trace)/2*.75
    assert expected.count_nonzero()>0
    result=s.learn(err,x,post,f_mod=.4,transmission_gate=gate)
    torch.testing.assert_close(s.eligibility,expected,rtol=0.,atol=0.)
    assert s._tag_ref_ready
    assert result.dw_mean>0


def test_true_quiet_batch_still_uses_silent_path():
    s=owner();x=torch.zeros(3,3);e=torch.zeros(3,2)
    out=s.learn(e,x,e,f_mod=.4)
    assert s.eligibility.count_nonzero()==0 and not s._tag_ref_ready
    assert out.dw_mean==0.


def parity_receipt():
    random.seed(19);np.random.seed(19);torch.manual_seed(19)
    gen=torch.Generator().manual_seed(7);rows=[]
    for external in (False,True):
        for batch in (1,3):
            s=owner(external)
            for i in range(6):
                x=torch.rand(batch,3,generator=gen)*.7
                err=torch.randn(batch,2,generator=gen)*.2
                post=torch.ones(batch,2)
                if i==0:x.zero_();err.zero_();post.zero_()
                gate=None
                if i%2:
                    s.enable_block_sparse=True
                    _,gate=s.drive_pdsr(x,apical_subspace_hint=torch.rand(batch,2,generator=gen),
                                      return_transmission_gate=True)
                result=s.learn(err,x,post,f_mod=.4,transmission_gate=gate,da_phasic=.3)
                rows.append(dict(external=external,batch=batch,step=i,state=digest(s),
                                 receipt=data_sha256(export_runtime_tree(result))))
    return rows


if __name__=='__main__':
    print(json.dumps(parity_receipt(),sort_keys=True))
