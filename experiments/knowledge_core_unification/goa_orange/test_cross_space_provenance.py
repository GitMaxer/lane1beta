"""Public dataclass replacement cannot forge source frame provenance."""
from dataclasses import replace
from .test_cross_space import world
from .cross_space import requalify,project_batch_current,align
from ..goa_orange_integration.atlas_query import rank_atlas_batch

def test_forged_point_frame_same_query_no_longer_preserves_digest():
    b,s,a,f,c,h,*_=world(width=2,nfit=12,ncal=6,nhold=8)
    m=align(a,'left','right',fit_anchors=f,validation_anchors=c,tolerance=.01).candidate
    assert m
    region=a.region('left');old=region.point(h[0]);receipt=old.evidence[0];fake=('forged-source',999,'forged-group','a'*64,'b'*64)
    point=replace(old,evidence=(replace(receipt,frame=replace(receipt.frame,pins=tuple(sorted((*receipt.frame.pins,fake))))),*old.evidence[1:]))
    forged_region=replace(region,points=tuple(point if v.anchor==h[0]else v for v in region.points))
    forged=replace(a,regions=tuple(forged_region if v.spec.key=='left'else v for v in a.regions))
    assert region.digest!=forged_region.digest and a.digest!=forged.digest
    assert not requalify(b,forged).current
    raw=project_batch_current(b,forged,m,h)
    assert not raw.points
    remap=align(forged,'left','right',fit_anchors=f,validation_anchors=c,tolerance=.01)
    assert remap.status=='inconsistent_region_evidence'and remap.candidate is None
    result=rank_atlas_batch(b,forged,m,h,c[:1])
    assert not result.results[0].candidates

def test_forged_target_query_frame_and_own_receipt_both_rejected():
    b,s,a,f,c,h,*_=world(width=2,nfit=12,ncal=6,nhold=8)
    m=align(a,'left','right',fit_anchors=f,validation_anchors=c,tolerance=.01).candidate
    region=a.region('right');old=region.point(c[0]);receipt=old.evidence[0];fake=('forged-source',999,'forged-group','a'*64,'b'*64)
    bad=replace(receipt,frame=replace(receipt.frame,pins=tuple(sorted((*receipt.frame.pins,fake)))))
    point=replace(old,evidence=(bad,*old.evidence[1:]))
    forged_region=replace(region,points=tuple(point if v.anchor==c[0]else v for v in region.points),receipts=tuple(bad if v.key==receipt.key else v for v in region.receipts))
    forged=replace(a,regions=tuple(forged_region if v.spec.key=='right'else v for v in a.regions))
    assert not requalify(b,forged).current
    assert not rank_atlas_batch(b,forged,m,h,c[:1]).results[0].candidates

def test_ranked_foreign_atlas_namespace_never_mislabeled_as_current():
    from .test_cross_space_ranked import rectangular_world
    from .cross_space_ranked import align_ranked,prepare_ranked,project_ranked_current,project_ranked_many_current
    b,s,a,f,c,h,*_=rectangular_world(nfit=24,ncal=6)
    m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
    foreign=replace(a,namespace='foreign-namespace')
    p=prepare_ranked(b,foreign,m);assert p.status=='foreign_atlas_namespace'and p.hkb_calls==0
    q=project_ranked_current(b,foreign,m,h);assert q.status=='foreign_atlas_namespace'and q.hkb_calls==0
    z=project_ranked_many_current(b,foreign,((m,h),));assert z.results[0].status=='foreign_atlas_namespace'and z.hkb_calls==0

def test_forged_point_groups_cannot_create_current_independent_cal():
    b,s,a,f,c,h,*_=world(width=2,nfit=12,ncal=6,repeated_groups=True)
    assert align(a,'left','right',fit_anchors=f,validation_anchors=c,tolerance=.01).status=='nonindependent_validation_groups'
    def forge(region):
        points=[]
        for p in region.points:
            if p.anchor in c:
                evidence=tuple(replace(r,frame=replace(r.frame,pins=tuple((pin[0],pin[1],f'fictional-{p.anchor}-{j}',pin[3],pin[4])for j,pin in enumerate(r.frame.pins))))for r in p.evidence)
                points.append(replace(p,evidence=evidence))
            else:points.append(p)
        return replace(region,points=tuple(points))
    forged=replace(a,regions=tuple(forge(r)if r.spec.key in ('left','right')else r for r in a.regions))
    # Pure numerical align has no body authority; a forged declaration must
    # not pass subsequent current qualification or contaminate provenance.
    m=align(forged,'left','right',fit_anchors=f,validation_anchors=c,tolerance=.01)
    assert a.digest!=forged.digest and not requalify(b,forged).current
    assert m.status=='inconsistent_region_evidence'and m.candidate is None

def test_ranked_scoped_fit_declared_evidence_consistency_without_widening():
    from .test_cross_space_ranked import rectangular_world
    from .cross_space_ranked import align_ranked
    b,s,a,f,c,h,*_=rectangular_world(nfit=24,ncal=6)
    region=a.region('source');p=region.point(c[0]);r=p.evidence[0];bad=replace(r,frame=replace(r.frame,pins=tuple(sorted((*r.frame.pins,('forged',999,'fake','a'*64,'b'*64))))))
    altered=replace(p,evidence=(bad,*p.evidence[1:]))
    forged=replace(a,regions=tuple(replace(x,points=tuple(altered if v.anchor==p.anchor else v for v in x.points))if x.spec.key=='source'else x for x in a.regions))
    result=align_ranked(forged,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05)
    assert result.status=='inconsistent_region_evidence'and result.candidate is None
