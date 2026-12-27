"""Finite Fisher reserve conservation and transactional anchor refresh."""
import json
import math
from decimal import Decimal
import random

import numpy as np
import pytest
import torch

from ziwago.learning.local_fisher import SparseFisherAnchor
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def ledger(gain=1e308, anchor=4.0):
    a=SparseFisherAnchor(max_entries=8)
    a.load_state_dict(dict(max_entries=8,decay=.9,
        fisher=[[0,0,gain]],anchor=[[0,0,anchor]],observations=1,evicted_entries=0))
    return a


def digest(a):
    return data_sha256(a.export_state_dict())


@pytest.mark.parametrize('contiguous',[True,False])
@pytest.mark.parametrize('dtype,old,anchor,gain',[
    (torch.float32,1.,4.,1e308),
    (torch.float64,1e308,1e308,1.),
    (torch.float64,1e308,-5e307,4.),
    (torch.float64,1.5e308,-1.5e308,1.3),
])
def test_finite_convex_reserve_survives_numerator_overflow(contiguous,dtype,old,anchor,gain):
    a=ledger(gain,anchor); before=digest(a)
    w=torch.full((2,2),old,dtype=dtype)
    if not contiguous:w=w.T
    exact=float((Decimal(str(old))+Decimal(str(gain))*Decimal(str(anchor)))/
                (Decimal(1)+Decimal(str(gain))))
    r=a.proximal_pull(w,1.,1.)
    assert r['applied']==1 and math.isfinite(r['max_displacement'])
    assert float(w[0,0])==pytest.approx(exact,rel=1e-14)
    assert w[1,0]==w[0,1]==w[1,1]
    assert digest(a)==before


@pytest.mark.parametrize('contiguous',[True,False])
def test_nonrepresentable_displacement_and_gain_still_fail_atomically(contiguous):
    for gain,old,base,eta in [(10.,1e308,-1e308,1.),(1e308,1.,4.,10.)]:
        a=ledger(gain,base);w=torch.full((2,2),old,dtype=torch.float64)
        if not contiguous:w=w.T
        before=data_sha256(w)
        with pytest.raises(ValueError,match='overflow'):
            a.proximal_pull(w,eta,1.)
        assert data_sha256(w)==before


def readout():
    r=DendriticPlateauMatrixReadout(d_vec=8,d_dend=16,max_pos=4,seed=3)
    for t in range(8):r._ensure_token_col(t)
    return r


def test_native_local_readout_finite_restored_fisher_completes():
    r=readout(); a=ledger();r._fisher_anchor=a;r.fisher_eta=1.;r.fisher_lambda=1.
    d=torch.zeros(16);d[0]=1;q=torch.ones(8)/8**.5
    stats=r._learn_readout_token(d,q,0,f_mod=1.)
    assert stats['readout_token_updates']==1 and stats['fisher_proximal_applied']>0
    assert math.isfinite(stats['fisher_proximal_max_displacement'])
    assert float(r.w_dend_out[0,0])==pytest.approx(4.)
    assert a.fisher[(0,0)]==pytest.approx(9e307)
    assert torch.isfinite(r.w_dend_out).all()


@pytest.mark.parametrize('bad', ['nan','inf','small'])
def test_refresh_validates_whole_contact_set_before_mutation(bad):
    a=SparseFisherAnchor()
    a.load_state_dict(dict(max_entries=8,decay=.9,
        fisher=[[0,0,1.],[1,1,1.]],anchor=[[0,0,2.],[1,1,3.]],observations=1,evicted_entries=0))
    w=torch.ones(2,2)
    if bad=='nan':w[1,1]=float('nan')
    if bad=='inf':w[1,1]=float('inf')
    if bad=='small':w=w[:1]
    before=digest(a)
    with pytest.raises(ValueError):
        a.refresh_anchor(w)
    assert digest(a)==before


@pytest.mark.parametrize('contiguous',[True,False])
def test_refresh_raw_values_and_order_unchanged(contiguous):
    a=ledger(1.,4.);a.fisher[(1,0)]=2.;a.anchor[(1,0)]=3.
    w=torch.tensor([[-0.,2.],[3.,-4.]])
    if not contiguous:w=w.T
    n=a.refresh_anchor(w)
    assert n==2 and list(a.anchor)==[(0,0),(1,0)]
    assert math.copysign(1.,a.anchor[(0,0)])==-1.
    assert a.anchor[(1,0)]==float(w[1,0])


def parity_receipt():
    random.seed(19);np.random.seed(19);torch.manual_seed(19)
    r=readout();g=torch.Generator().manual_seed(7)
    r.w_dend_out[:,:8]=torch.randn(16,8,generator=g)
    q=torch.nn.functional.normalize(torch.randn(8,generator=g),dim=0)
    rows=[]
    for target in (0,3,5,1,6):
        d=torch.zeros(16);d[[0,1,2,7]]=torch.rand(4,generator=g)+.3
        stats=r._learn_readout_token(d,q,target,f_mod=1.)
        rows.append(dict(runtime=data_sha256(export_runtime_tree(r)),stats=data_sha256(stats),
                         ledger=digest(r._fisher_anchor),weights=data_sha256(r.w_dend_out)))
    # Separate direct refresh receipt on actual ledger and bank, no new inputs.
    n=r._fisher_anchor.refresh_anchor(r.w_dend_out)
    return dict(native=rows,refreshed=n,refresh_sha=digest(r._fisher_anchor))


if __name__=='__main__':
    print(json.dumps(parity_receipt(),sort_keys=True))
