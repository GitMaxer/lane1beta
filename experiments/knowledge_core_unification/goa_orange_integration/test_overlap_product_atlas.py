import numpy as np
from .test_overlap_fusion import fusion_world
from .overlap_product_atlas import OverlapFactor,rank_overlap_product

def test_conditional_overlap_product_exact_parts_and_local_revocation():
    b,s,a,m,h,y=fusion_world();f=tuple(OverlapFactor(f'f{i}',a,v,1.)for i,v in enumerate(m))
    q=m[0].validation_anchors[:3];shares=np.array([[1.,0.],[0.,1.],[.3,.7]])
    before=b.dumps();r=rank_overlap_product(b,f,h,q,shares)
    assert all(v.status=='conditional_overlap_product'for v in r.results)
    for row in r.results:
        for x in row.candidates:
            assert all(v.unknown_rank==2 and not hasattr(v,'full_coordinate')for v in x.factors)
            expected=sum(v.share*np.sum((np.asarray(v.projected_overlap)-np.asarray(v.observed_query_overlap))**2)for v in x.factors)
            np.testing.assert_allclose(x.overlap_score,expected,rtol=0,atol=1e-14)
            assert not x.execution_permitted
    assert b.dumps()==before
    assert rank_overlap_product(b,f,h,q[:1],shares[:1]).factor_calls[1][1]==0
    b.revoke(a.region('a').point(h[0]).pins[0])
    after=rank_overlap_product(b,f,h,q,shares)
    assert after.results[1]==r.results[1]
    assert all(h[0]not in {x.anchor for x in after.results[i].candidates}for i in (0,2))
    assert all(x in r.results[2].candidates for x in after.results[2].candidates)

def test_overlap_product_scopes_match_serial():
    b,s,a,m,h,y=fusion_world();f=tuple(OverlapFactor(f'f{i}',a,v,1.)for i,v in enumerate(m));q=m[0].validation_anchors[:3]
    shares=np.array([[1.,0.],[0.,1.],[.3,.7]]);scopes=(h[:5],h[3:9],h[7:]);union=tuple(dict.fromkeys(k for p in scopes for k in p))
    r=rank_overlap_product(b,f,union,q,shares,candidate_sets=scopes)
    for i,p in enumerate(scopes):assert r.results[i]==rank_overlap_product(b,f,p,q[i:i+1],shares[i:i+1]).results[0]

def test_shared_current_reads_exact_no_factor_authority_or_scope_widening():
    from ..goa_orange.cross_space_ranked import align_ranked
    b,s,a,m,h,y=fusion_world(mode='parallel')
    m2=align_ranked(a,'b','target',fit_anchors=m[0].fit_anchors,validation_anchors=m[0].validation_anchors,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
    f=(OverlapFactor('a',a,m[0],1.),OverlapFactor('b',a,m2,1.));q=m[0].validation_anchors[:3]
    shares=np.array([[1.,0.],[0.,1.],[.3,.7]]);scopes=(h[:5],h[3:9],h[7:]);union=tuple(dict.fromkeys(k for p in scopes for k in p))
    cfg=dict(candidate_sets=scopes)
    slow=rank_overlap_product(b,f,union,q,shares,**cfg);fast=rank_overlap_product(b,f,union,q,shares,share_current_reads=True,**cfg)
    assert fast.results==slow.results and fast.hkb_calls<slow.hkb_calls
    assert fast.hkb_calls==sum(v[1]for v in fast.factor_calls)+sum(v[2]for v in fast.shared_calls)
    assert fast.hkb_inspected==sum(v[2]for v in fast.factor_calls)+sum(v[3]for v in fast.shared_calls)
    b.revoke(a.region('a').point(h[0]).pins[0])
    after=rank_overlap_product(b,f,union,q,shares,share_current_reads=True,**cfg)
    assert after.results==rank_overlap_product(b,f,union,q,shares,**cfg).results and after.results[1]==fast.results[1]
    b.revoke(a.region('target').point(m[0].fit_anchors[0]).pins[0])
    assert rank_overlap_product(b,f,union,q,shares,share_current_reads=True,**cfg).results==rank_overlap_product(b,f,union,q,shares,**cfg).results
