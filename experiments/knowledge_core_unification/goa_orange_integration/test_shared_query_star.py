import numpy as np
from .shared_query_star import upper_star
from .shared_query_bounds import difference_upper
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .role_refinement import RoleBlock,refine_roles

def test_star_matches_full_pairwise_rows():
    r=np.random.default_rng(21667)
    q=r.dirichlet([1,1,1],size=8);x=r.dirichlet([1,1,1],size=(32,8));w=r.uniform(.01,2,8)
    q[r.random(8)<.4]=np.nan;x[r.random((32,8))<.4]=np.nan
    full=difference_upper(q,x,weights=w)
    for i in range(len(x)):
        np.testing.assert_allclose(upper_star(q,x[i],x,weights=w,self_index=i),full[i],rtol=0,atol=2e-14)

def world_partial_query(seed=21671,n=12):
    r=np.random.default_rng(seed);labels=LABELS[:2];names=('q',*(f'c{i}'for i in range(n)));ctx=('x','y','z')
    b=KnowledgeBody(f'g54-{seed}',(*names,*(f'{c}:{k}'for c in ctx for k in names)),{'loc':('observer','object')});blocks=[]
    for c in ctx:
        req=[]
        for i,k in enumerate(names):
            # Unknown query facet is shared; all candidate values there
            # are identical, so it cannot change their geometric order.
            point=np.array([[0.,0.],[.25,0.]])
            if i>=2:point[1,0]=-.28+r.uniform(-.005,.005)
            if i==1:point[1,0]=.249
            keep=np.array([1])if i==0 else np.arange(2)
            for g in range(2):
                b.write(witness(c,f'{c}:{k}',k,point[keep].ravel(),f'{c}:{k}:{g}',labels=tuple(labels[j]for j in keep),source=f'{c}:{k}:{g}'))
            p=packet(c,f'{c}:{k}');f=b.read(p);req.append(FacetRequest(f.anchor,f.identity,p))
        blocks.append(RoleBlock(RegionSpec(c,'scope',c,1,labels,tuple(x.packet for x in req)),req[0],tuple(req[1:]),(1.,1.)))
    return b,tuple(blocks)

def test_live_shared_query_condition_and_refusal():
    b,z=world_partial_query();ns=b._owner.namespace;before=b.dumps()
    a=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed')
    p=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed',shared_query=True)
    assert a.separated_candidate is None and p.separated_candidate==z[0].candidates[0].anchor
    assert a.hkb_calls==p.hkb_calls and a.rows==p.rows and p.pairwise_method=='shared_query_star'
    assert len(p.pairwise_proofs)==11 and all(u<0 for _,_,u in p.pairwise_proofs)
    assert not p.execution_permitted and b.dumps()==before
    lazy=refine_roles(b,namespace=ns,blocks=z,budget=39,shared_query=True,engine='prepared')
    assert lazy.separated_candidate==p.separated_candidate and lazy.hkb_calls<=p.hkb_calls
    f=b.read(z[1].candidates[0].packet);b.revoke(f.pins[0])
    x=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed',shared_query=True)
    assert x.status=='partial_scope' and x.separated_candidate is None

def test_star_caps_are_safe_explicit_fallbacks():
    b,z=world_partial_query();ns=b._owner.namespace
    a=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed')
    for kwargs,label in [(dict(star_comparison_cap=0),'shared_query_work_cap'),(dict(star_byte_cap=0),'shared_query_value_cap')]:
        p=refine_roles(b,namespace=ns,blocks=z,budget=39,policy='fixed',shared_query=True,**kwargs)
        assert p.separated_candidate==a.separated_candidate and p.rows==a.rows and p.hkb_calls==a.hkb_calls
        assert p.pairwise_method==label and p.pairwise_comparisons==0
