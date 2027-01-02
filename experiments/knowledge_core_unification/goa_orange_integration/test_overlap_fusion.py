from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,extract
from ..goa_orange.cross_space_ranked import align_ranked
from ..goa_orange.test_cross_space import packet,witness
from .overlap_fusion import fuse_overlap

def fusion_world(seed=5153,mode='complementary',held_shift=0.):
    rng=np.random.default_rng(seed);nfit=24;ncal=6;ns=nfit+ncal;nh=12;n=2*ns+nh
    parts=[]
    for count in (nfit,ncal,nfit,ncal,nh):
        x=rng.normal(size=(count,4));x-=x.mean(0)
        q=np.linalg.qr(x)[0]*.15;parts.append(q)
    latent=np.vstack(parts);rotation=np.linalg.qr(rng.normal(size=(4,4)))[0];y=latent@rotation
    xa=latent[:,:2].copy()
    if mode=='complementary':xb=latent[:,2:].copy()
    elif mode=='parallel':xb=xa.copy()
    elif mode=='near_parallel':xb=xa+0.001*latent[:,2:]
    else:raise ValueError(mode)
    xb[2*ns:]+=held_shift
    ids=tuple(f'ent{i:03}'for i in range(n));ctx=('a','b','target');body=KnowledgeBody(f'fusion{seed}',(*ids,*(f'{c}:{i}'for c in ctx for i in range(n))),{'loc':('observer','object')})
    specs=[]
    for key,arr,labels in zip(ctx,(xa,xb,y),((LABELS[0],),(LABELS[1],),tuple(LABELS[:2])),strict=True):
        packets=[]
        for i,k in enumerate(ids):
            left=f'{key}:{i}'
            for g in range(2):body.write(witness(key,left,k,arr[i],f'{key}:{i}:{g}',labels=labels))
            packets.append(packet(key,left))
        specs.append(RegionSpec(key,'scope',key,1,labels,tuple(packets)))
    atlas=extract(body,(specs[0],specs[1],replace(specs[2],packets=specs[2].packets[:2*ns])))
    a={p.identity:p.anchor for p in atlas.region('a').points};k=tuple(a[i]for i in ids);maps=[]
    for j,key in enumerate(('a','b')):
        m=align_ranked(atlas,key,'target',fit_anchors=k[j*ns:j*ns+nfit],validation_anchors=k[j*ns+nfit:(j+1)*ns],ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
        assert m is not None
        maps.append(m)
    return body,tuple(specs),atlas,tuple(maps),k[2*ns:],y[2*ns:]

def test_complementary_overlap_full_rank_remains_conditional_and_revoke_local():
    b,s,a,m,h,y=fusion_world();before=b.dumps()
    r=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.)
    assert r.status=='conditional_only' and all(v.unknown_rank==0 and not v.execution_permitted for v in r.points)
    for x,z in zip(r.points,y,strict=True):np.testing.assert_allclose(np.asarray(x.basis).T@x.coordinates,z,atol=.015)
    assert b.dumps()==before
    b.revoke(a.region('a').point(h[0]).pins[0])
    after=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.)
    assert after.points[0].status=='unqualified_endpoint' and after.points[1:]==r.points[1:]

def test_parallel_complement_unknown_conflict_refused():
    b,s,a,m,h,y=fusion_world(mode='parallel',held_shift=.05)
    r=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.)
    assert all(v.status in ('ill_conditioned_overlap','inconsistent_overlap')for v in r.points)
    b,s,a,m,h,y=fusion_world(mode='parallel')
    r=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.)
    assert all(v.unknown_rank==2 or v.status=='ill_conditioned_overlap'for v in r.points)
    # Both maps use same target FIT/CAL groups: no independent fusion.
    same=align_ranked(a,'b','target',fit_anchors=m[0].fit_anchors,validation_anchors=m[0].validation_anchors,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
    assert same and fuse_overlap(b,a,(m[0],same),h,max_residual=.02,max_condition=100.).status=='shared_support_groups'

def test_complementary_wrong_source_is_not_detectable_by_residual():
    b,s,a,m,h,y=fusion_world(mode='complementary',held_shift=.05)
    r=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.)
    assert all(v.status=='conditional_fused_overlap' and v.unknown_rank==0 and v.residual<1e-10 for v in r.points)
    assert all(np.linalg.norm(np.asarray(x.basis).T@x.coordinates-z)>.04 for x,z in zip(r.points,y,strict=True))
    assert not r.execution_permitted

def test_stable_truncation_and_declared_conditional_error_not_guarantee():
    b,s,a,m,h,y=fusion_world(mode='near_parallel')
    stable=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.,rank_policy='truncate',overlap_errors=(.005,.005))
    assert all(v.status=='conditional_fused_overlap' and v.unknown_rank==2 and v.condition<=100. for v in stable.points)
    for x,z in zip(stable.points,y,strict=True):
        assert np.linalg.norm(np.asarray(x.coordinates)-np.asarray(x.basis)@z)<=x.conditional_error_bound
    b,s,a,m,h,y=fusion_world(mode='complementary',held_shift=.05)
    wrong=fuse_overlap(b,a,m,h,max_residual=.02,max_condition=100.,rank_policy='truncate',overlap_errors=(.005,.005))
    assert all(np.linalg.norm(np.asarray(x.coordinates)-np.asarray(x.basis)@z)>x.conditional_error_bound for x,z in zip(wrong.points,y,strict=True))
    assert all(not x.execution_permitted for x in wrong.points)

def test_prepared_fusion_same_owner_exact_current_sources():
    import pickle,pytest
    from .overlap_fusion import prepare_fusion,fuse_prepared_overlap
    b,s,a,m,h,y=fusion_world(mode='near_parallel')
    cfg=dict(max_residual=.02,max_condition=100.,rank_policy='truncate',overlap_errors=(.005,.005))
    p=prepare_fusion(b,a,m);assert p.status=='prepared_numerical_only'
    with pytest.raises(TypeError):pickle.dumps(p.prepared)
    with pytest.raises(AttributeError):p.prepared._digests=()
    assert fuse_prepared_overlap(KnowledgeBody.loads(b.dumps()),a,p.prepared,h,**cfg).status=='foreign_prepared_owner'
    baseline=fuse_overlap(b,a,m,h,**cfg);assert fuse_prepared_overlap(b,a,p.prepared,h,**cfg)==baseline
    b.revoke(a.region('a').point(h[0]).pins[0])
    strict=fuse_overlap(b,a,m,h,**cfg);assert fuse_prepared_overlap(b,a,p.prepared,h,**cfg)==strict and strict.points[1:]==baseline.points[1:]
    b.revoke(a.region('target').point(m[0].fit_anchors[0]).pins[0])
    strict=fuse_overlap(b,a,m,h,**cfg);assert fuse_prepared_overlap(b,a,p.prepared,h,**cfg)==strict and strict.status=='unqualified_support'
