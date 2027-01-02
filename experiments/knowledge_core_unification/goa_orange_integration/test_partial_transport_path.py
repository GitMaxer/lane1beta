from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,extract
from ..goa_orange.cross_space_ranked import align_ranked
from ..goa_orange.test_cross_space import packet,witness
from .partial_transport_path import transport_partial

def transport_world(seed=6503,mode='aligned',held_shift=0.):
    rng=np.random.default_rng(seed);nf=24;nc=6;ns=nf+nc;nh=12;n=2*ns+nh
    parts=[]
    for count in (nf,nc,nf,nc,nh):
        x=rng.normal(size=(count,4));x-=x.mean(0);parts.append(np.linalg.qr(x)[0]*.15)
    latent=np.vstack(parts);rb=np.linalg.qr(rng.normal(size=(4,4)))[0];rc=np.linalg.qr(rng.normal(size=(2,2)))[0]
    xa=latent[:,:2].copy();xa[2*ns:]+=held_shift;xb=latent@rb
    if mode=='near_mixed':
        theta=5e-8;yc=np.c_[np.sqrt(1-theta*theta)*latent[:,0]+theta*latent[:,3],latent[:,2]]@rc
    else:yc=latent[:,{'aligned':(0,1),'orthogonal':(2,3),'mixed':(0,2)}[mode]]@rc
    ids=tuple(f'ent{i:03}'for i in range(n));ctx=('a','b','c');body=KnowledgeBody(f'transport{seed}',(*ids,*(f'{k}:{i}'for k in ctx for i in range(n))),{'loc':('observer','object')});spec=[]
    for key,arr,labels in zip(ctx,(xa,xb,yc),((LABELS[0],),tuple(LABELS[:2]),(LABELS[2],)),strict=True):
        ps=[]
        for i,k in enumerate(ids):
            left=f'{key}:{i}'
            for g in range(2):body.write(witness(key,left,k,arr[i],f'{key}:{i}:{g}',labels=labels))
            ps.append(packet(key,left))
        spec.append(RegionSpec(key,'scope',key,1,labels,tuple(ps)))
    atlas=extract(body,(spec[0],replace(spec[1],packets=spec[1].packets[:2*ns]),replace(spec[2],packets=spec[2].packets[:2*ns])))
    a={v.identity:v.anchor for v in atlas.region('a').points};k=tuple(a[i]for i in ids);maps=[]
    for j,(aa,bb)in enumerate((('a','b'),('b','c'))):
        x=align_ranked(atlas,aa,bb,fit_anchors=k[j*ns:j*ns+nf],validation_anchors=k[j*ns+nf:(j+1)*ns],ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
        assert x is not None;maps.append(x)
    return body,tuple(spec),atlas,tuple(maps),k[2*ns:],yc[2*ns:]

def test_partial_transport_aligned_mixed_and_orthogonal():
    for mode,rank in (('aligned',2),('mixed',1),('orthogonal',0)):
        b,s,a,m,h,y=transport_world(mode=mode);before=b.dumps();r=transport_partial(b,a,m,h)
        if rank:
            assert r.status=='conditional_only'and all(v.unknown_rank==2-rank for v in r.points)
            for x,z in zip(r.points,y,strict=True):
                np.testing.assert_allclose(x.coordinates,np.asarray(x.basis)@(z-np.asarray(x.origin)),rtol=0,atol=1e-12)
                assert not x.execution_permitted and max(x.leakage)<1e-10
        else:assert all(v.status=='no_known_transport_direction'for v in r.points)
        assert b.dumps()==before

def test_transport_source_revocation_local_and_hop_support_stale():
    b,s,a,m,h,y=transport_world();r=transport_partial(b,a,m,h)
    b.revoke(a.region('a').point(h[0]).pins[0]);after=transport_partial(b,a,m,h)
    assert after.points[0].status=='unqualified_source_endpoint'and after.points[1:]==r.points[1:]
    b.revoke(a.region('c').point(m[1].fit_anchors[0]).pins[0])
    assert transport_partial(b,a,m,h).status=='unqualified_path_support'

def test_explicit_bounds_and_near_null_direction_not_unconditional():
    import pytest
    b,s,a,m,h,y=transport_world(mode='near_mixed')
    strict=transport_partial(b,a,m,h)
    assert all(v.status=='no_known_transport_direction'for v in strict.points)
    r=transport_partial(b,a,m,h,max_leak=1e-7,overlap_errors=(.005,.005),intermediate_radii=(1.2,))
    assert r.status=='conditional_only' and all(v.unknown_rank==1 and len(v.conditional_error_bounds)==2 for v in r.points)
    for x,z in zip(r.points,y,strict=True):
        assert np.linalg.norm(np.asarray(x.coordinates)-np.asarray(x.basis)@(z-np.asarray(x.origin)))<=x.conditional_error_bounds[-1]
    with pytest.raises(ValueError):transport_partial(b,a,m,h,overlap_errors=(.005,.005))
    b,s,a,m,h,y=transport_world(mode='aligned',held_shift=.05)
    r=transport_partial(b,a,m,h,overlap_errors=(.005,.005),intermediate_radii=(1.2,))
    assert all(np.linalg.norm(np.asarray(x.coordinates)-np.asarray(x.basis)@(z-np.asarray(x.origin)))>x.conditional_error_bounds[-1]and not x.execution_permitted for x,z in zip(r.points,y,strict=True))

def test_shared_path_reads_never_read_hidden_intermediate():
    b,s,a,m,h,y=transport_world(mode='mixed')
    # Refit second map on same explicit observed support anchors. Shared
    # source packets are read once, not treated as independent evidence.
    m2=align_ranked(a,'b','c',fit_anchors=m[0].fit_anchors,validation_anchors=m[0].validation_anchors,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
    assert m2 and not any(k in {v.anchor for v in a.region('b').points}for k in h)
    path=(m[0],m2);cfg=dict(overlap_errors=(.005,.005),intermediate_radii=(1.2,))
    old=transport_partial(b,a,path,h,**cfg);new=transport_partial(b,a,path,h,share_current_reads=True,**cfg)
    assert old.status==new.status and old.points==new.points and new.hkb_calls<old.hkb_calls
    b.revoke(a.region('a').point(h[0]).pins[0])
    after=transport_partial(b,a,path,h,share_current_reads=True,**cfg)
    assert after.points==transport_partial(b,a,path,h,**cfg).points and after.points[1:]==new.points[1:]
    b.revoke(a.region('c').point(m2.fit_anchors[0]).pins[0])
    assert transport_partial(b,a,path,h,share_current_reads=True,**cfg).status=='unqualified_path_support'
