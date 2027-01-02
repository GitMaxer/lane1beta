import numpy as np
from ..goa_orange.test_cross_space_ranked import rectangular_world
from ..goa_orange.cross_space_ranked import align_ranked
from .partial_relation_path import relation_paths

def test_local_path_composition_reverse_qualification_and_no_target_fill():
    b,s,a,f,c,h,*_=rectangular_world(nfit=24,ncal=6);m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
    p=((h[0],h[1],h[2]),(h[2],h[1],h[0]),(h[0],h[1],h[2],h[0]),(h[3],h[4]))
    before=b.dumps();r=relation_paths(b,a,m,p);assert r.status=='candidate_only'
    assert r.paths[0].edges[0].delta==tuple(-v for v in r.paths[1].edges[-1].delta)
    assert r.paths[2].displacement==(0.,0.) and r.paths[2].overlap_length>0
    np.testing.assert_allclose(np.sum([x.delta for x in r.paths[0].edges],axis=0),r.paths[0].displacement,atol=1e-14)
    assert r.paths[0].unknown_target_rank==2 and not hasattr(r.paths[0],'target_coordinate') and not r.execution_permitted
    assert b.dumps()==before
    b.revoke(a.region('source').point(h[0]).pins[0])
    after=relation_paths(b,a,m,p)
    assert all(v.status=='unqualified_path_endpoint'for v in after.paths[:3]) and after.paths[3]==r.paths[3]
    b.revoke(a.region('target').point(f[0]).pins[0])
    stale=relation_paths(b,a,m,p)
    assert stale.status=='stale_support_hkb' and not stale.paths

def test_compact_paths_exact_and_no_authority():
    import pytest
    from .compact_relation_path import compact_paths,restore_paths,naive_paths
    b,s,a,f,c,h,*_=rectangular_world(nfit=24,ncal=6);m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
    p=((h[0],h[1],h[2]),(h[0],h[1],h[3]),(h[2],h[1],h[0]),(h[4],h[5]))
    r=relation_paths(b,a,m,p);w=compact_paths(r)
    assert restore_paths(w)==r and len(w)<len(naive_paths(r)) and not restore_paths(w).execution_permitted
    with pytest.raises(ValueError):restore_paths(w.replace(b'candidate_only',b'candidate_bogus',1))
    b.revoke(a.region('source').point(h[0]).pins[0]);r=relation_paths(b,a,m,p)
    assert restore_paths(compact_paths(r))==r and not restore_paths(compact_paths(r)).paths[0].edges
