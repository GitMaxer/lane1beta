import numpy as np
from dataclasses import replace
from .partial_constraint_geometry import _pair_proposal,_pair_proposals,partial_membership
from .test_partial_constraint_geometry import region
from .test_observed_constraint_atlas import setup
from .observed_constraint_atlas import observed_intersection

def comparable(r):
    return replace(r,pair_evals=0,pair_scratch_bytes=0,pair_engine='')
def test_batched_proposals_exact_scalar_order():
    rng=np.random.default_rng(21709)
    for d in (1,3,9,24,64):
        a=rng.normal(size=(28,d,3));b=rng.normal(size=(28,d,3));oa=rng.normal(size=28);ob=rng.normal(size=28)
        x=_pair_proposals(a,b,oa,ob)
        z=np.array([_pair_proposal(*v)for v in zip(a,b,oa,ob,strict=True)])
        np.testing.assert_array_equal(x,z)
def test_exact_proof_parity_and_work_cap():
    r=region([[1,0],[0,1]],[.6,-1.],[1.,0.]);p=[[np.nan]*3]
    a=partial_membership(r,p,mode='pair');b=partial_membership(r,p,mode='pair_batched')
    assert comparable(a)==comparable(b)and b.pair_evals>=b.pair_checks and b.pair_scratch_bytes>0
    c=partial_membership(r,p,mode='pair_batched',max_pair_scratch=0)
    assert comparable(a)==comparable(c)and c.pair_engine=='scalar_cap_fallback'
    d=partial_membership(r,p,mode='pair_batched',max_pairs=0)
    assert d.state==0 and d.pair_evals==0
def test_actual_hkb_batched_current_identical_proofs_and_actual_cap():
    b,z,r,g=setup();ns=b._owner.namespace
    a=observed_intersection(b,namespace=ns,spec=z,positive=g,candidates=r[4:],mode='pair')
    c=observed_intersection(b,namespace=ns,spec=z,positive=g,candidates=r[4:],mode='pair_batched')
    assert a.source_calls==c.source_calls and a.anchors==c.anchors and a.recipe_sha==c.recipe_sha
    for x,y in zip(a.rows,c.rows,strict=True):
        assert replace(x,decisions=tuple(map(comparable,x.decisions)))==replace(y,decisions=tuple(map(comparable,y.decisions)))
    cap=observed_intersection(b,namespace=ns,spec=z,positive=g,candidates=r[4:],mode='pair_batched',max_pair_checks=1)
    assert cap.pair_evals<=1 and cap.source_calls==6
