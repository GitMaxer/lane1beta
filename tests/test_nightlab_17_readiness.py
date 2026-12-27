"""Independent native fixed-read audit and free-prefix scope checks."""
import numpy as np
import pytest
import torch

from tools.probes.nightlab_round17_readiness import (
    pair_enumeration,physical_capture,switch,verify_r15_physical_evidence)
from tools.probes.nightlab_round13_teacher_alignment import owner,cases
from ziwago.organism.trainer_handoff import data_sha256


def test_independent_pair_enumeration_exact_conflict_and_orthogonal_control():
    x=np.array([[1.,0.],[1.,0.]])
    r=pair_enumeration(x,np.array([1,2]),1,2)
    assert r['upper']<1e-8 and r['exclude_margin']
    x=np.eye(2)
    r=pair_enumeration(x,np.array([1,2]),1,2)
    assert r['raw_upper']==pytest.approx(2*1.0002201/np.sqrt(2))


def test_independent_pair_bound_dominates_actual_capped_columns():
    gen=np.random.default_rng(16)
    for _ in range(25):
        x=gen.normal(size=(4,9));ids=np.array([1,2,1,2]);r=pair_enumeration(x,ids,1,2)
        w=gen.normal(size=(9,2));w/=np.linalg.norm(w,axis=0)
        actual=np.min((x@ (w[:,0]-w[:,1]))*np.where(ids==1,1,-1))
        assert actual<=r['upper']+1e-10
    with pytest.raises(ValueError):pair_enumeration(x,ids.astype(float),1,2)


def test_archived_physical_bound_and_materialized_payload_independent_recheck():
    r=verify_r15_physical_evidence()
    assert r['raw_anchor_exact'] and r['raw_anchor']==r['restored']
    assert r['independently_recomputed_read_hashes']==16 and len(r['conditions'])==4
    for c in r['conditions']:
        assert c['replayed_rows']==16 and max(c['upper_raw_recheck_differences'])<1e-12
        assert c['final_radius']<=c['radius']


def test_actual_native_free_and_teacher_prefix_receipts_exact_rollback():
    c=owner(73);anchor=data_sha256(c.export_runtime_state())
    case=next(x for x in cases() if x.split=='dev')
    tf,_,sha,tff,_=physical_capture(c,case,True)
    free,_,sha2,ff,_=physical_capture(c,case,True,free=True)
    assert sha==sha2==anchor and data_sha256(c.export_runtime_state())==anchor
    assert len(tf)==len(tff)==2 and len(free)==len(ff) and len(free)>=1
    r=switch(tf,tff,0,free,ff,0)
    assert r['prefix_equal']
    for rows,frames in ((tf,tff),(free,ff)):
        for row,fs in zip(rows,frames):
            assert list(row['tick_ids'])==[f['tick'] for f in fs]
