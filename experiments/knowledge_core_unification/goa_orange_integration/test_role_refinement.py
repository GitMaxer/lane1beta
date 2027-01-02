import numpy as np
import pytest
from dataclasses import replace
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .role_refinement import RoleBlock,refine_roles

def world(seed=11,n=12,mode='easy',blocks=3):
    rng=np.random.default_rng(seed);labels=LABELS[:3];ids=('q',*(f'c{i}'for i in range(n)))
    contexts=tuple(f'role{j}'for j in range(blocks));all_ids=(*ids,*(f'{c}:{i}'for c in contexts for i in ids))
    body=KnowledgeBody(f'g51-{seed}-{mode}',all_ids,{'loc':('observer','object')});out=[]
    for j,c in enumerate(contexts):
        req=[]
        for i,k in enumerate(ids):
            # All coordinates well inside the simplex. q near +x vertex.
            x=np.zeros((3,2));x[:,0]=.31
            if i>0:
                if mode=='easy':
                    delta=rng.uniform(-.01,.01)if i==1 else (-.60+rng.uniform(-.01,.01))if j==0 else rng.uniform(-.23,-.025)
                elif mode=='hard':
                    # All base distances nearly indistinguishable; later
                    # blocks carry the separation, not a preselected base win.
                    delta=-.02 if j==0 else -.01 if i==1 else rng.uniform(-.23,-.10)
                elif mode=='misleading':
                    # Decoy is best in base but worst in both suffix roles.
                    # Candidate two is the deliberately distinct full winner.
                    if i==1:delta=0. if j==0 else -.60
                    elif i==2:delta=-.12 if j==0 else -.01
                    else:delta=rng.uniform(-.18,-.08)if j==0 else rng.uniform(-.45,-.20)
                else:raise ValueError('unknown fixture regime')
                x[:,0]+=delta
            for g in range(2):
                body.write(witness(c,f'{c}:{k}',k,x.ravel(),f'{c}:{k}:{g}',labels=labels,source=f'{c}:{k}:{g}'))
            p=packet(c,f'{c}:{k}');f=body.read(p);req.append(FacetRequest(f.anchor,f.identity,p))
        spec=RegionSpec(c,'scope',c,1,labels,tuple(r.packet for r in req));out.append(RoleBlock(spec,req[0],tuple(req[1:]),(1.,)*len(labels)))
    return body,tuple(out)

def test_best_first_strict_separation_with_unread_not_complete_source():
    b,z=world();before=b.dumps();total=3*13
    lazy=refine_roles(b,namespace=b._owner.namespace,blocks=z,budget=total)
    direct=refine_roles(b,namespace=b._owner.namespace,blocks=z,budget=total,policy='fixed')
    assert lazy.status=='separated_with_unread_roles'and direct.status=='separated_all_roles_read'
    assert lazy.separated_candidate==direct.separated_candidate==z[0].candidates[0].anchor
    assert lazy.hkb_calls<direct.hkb_calls and direct.hkb_calls==total
    winner=next(r for r in lazy.rows if r.anchor==lazy.separated_candidate)
    assert not winner.unread and len(winner.evidence)==3
    assert any(r.unread for r in lazy.rows)and not lazy.execution_permitted and b.dumps()==before
    assert [r.lower for r in lazy.rows if not r.unread]==[r.lower for r in direct.rows if r.anchor==winner.anchor]

def test_budget_wrong_identity_revocation_and_preflight():
    b,z=world();ns=b._owner.namespace
    low=refine_roles(b,namespace=ns,blocks=z,budget=15)
    assert low.hkb_calls==15 and low.separated_candidate is None
    with pytest.raises(ValueError):refine_roles(b,namespace=ns,blocks=z,budget=14)
    wrong=replace(z[1],candidates=(replace(z[1].candidates[0],packet=z[1].candidates[1].packet),*z[1].candidates[1:]))
    with pytest.raises(ValueError):refine_roles(b,namespace=ns,blocks=(z[0],wrong,z[2]),budget=39)
    f=b.read(z[1].candidates[0].packet);b.revoke(f.pins[0])
    fixed=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed')
    assert fixed.status=='partial_scope' and fixed.separated_candidate is None and fixed.refusals
    assert refine_roles(b,namespace='foreign',blocks=z,budget=39).hkb_calls==0

def test_adverse_base_and_exact_complete_baseline():
    for m in ('hard','misleading'):
        b,z=world(mode=m);ns=b._owner.namespace
        full=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed')
        lazy=refine_roles(b,namespace=ns,blocks=z,budget=39)
        assert lazy.separated_candidate==full.separated_candidate
        assert lazy.hkb_calls>15+2
        if m=='misleading':assert full.separated_candidate==z[0].candidates[1].anchor
        if lazy.separated_candidate:
            assert lazy.possible==(full.separated_candidate,)
